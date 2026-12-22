"""
model.py — VGE-2 Encoder / Decoder architecture.

SOURCE: Copied from agri_embed_finetune/agri_embed/model.py
        Parameter names are identical to the original checkpoint so
        best_weights_epoch_508.pt loads without key remapping.

Key classes:
    Encoder   — the per-pixel temporal transformer that produces 128-d embeddings
    Decoder   — reconstruction head used during pretraining (not needed for KD)
    Backbone  — Encoder + Decoder combined, with checkpoint loading logic

Encoder input signature:
    x          (B, T, 17)  float32  z-scored band values, NaN where missing
    dw         (B, T)      int64    Dynamic World class per timestep (9 = missing)
    latlons    (B, 2)      float32  (lat, lon) in degrees
    months     (B, T)      float32  fractional month-of-year in [0, 12)
    band_mask  (B, T, 17)  float32  1 = hide this value (optional, default = 0)

Encoder output:
    pooled     (B, 128)    float32  masked-mean-pooled embedding (NOT L2-normalised here)

Set env var AGRI_EMBED_MANUAL_ATTN=1 if your backend rejects boolean masks in SDPA.
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .constants import BAND_GROUPS, DW_MISSING, NUM_BANDS, NUM_DW_CLASSES

# ---------------------------------------------------------------------------
# Environment flag: manual attention (for backends that reject boolean masks)
# ---------------------------------------------------------------------------
MANUAL_ATTENTION = os.environ.get("AGRI_EMBED_MANUAL_ATTN", "0") == "1"


# ===========================================================================
# Positional / temporal encoding tables
# ===========================================================================

def sinusoid_table(n_pos: int, d: int, T: float = 1000.0) -> torch.Tensor:
    """Fixed sinusoid positional encoding table. Shape: (n_pos, d)."""
    pos  = np.arange(n_pos, dtype=np.float64)[:, None]
    hid  = np.arange(d)[None, :]
    ang  = pos / np.power(T, 2 * (hid // 2) / d)
    ang[:, 0::2] = np.sin(ang[:, 0::2])
    ang[:, 1::2] = np.cos(ang[:, 1::2])
    return torch.tensor(ang, dtype=torch.float32)


def month_table(d: int) -> torch.Tensor:
    """Integer-month table (12, d) — matches the checkpoint's buffer."""
    return month_encoding(torch.arange(12, dtype=torch.float32), d)


def month_encoding(months: torch.Tensor, d: int) -> torch.Tensor:
    """
    Continuous sinusoidal month encoding.

    Args:
        months: any shape, float month-of-year in [0, 12)
        d:      encoding dimension (must be even)

    Returns:
        (..., d) tensor
    """
    assert d % 2 == 0
    theta = months.float() * (2 * math.pi / 12.0)
    s = torch.sin(theta).unsqueeze(-1).expand(*theta.shape, d // 2)
    c = torch.cos(theta).unsqueeze(-1).expand(*theta.shape, d // 2)
    return torch.cat([s, c], dim=-1)


def legacy_months(start_month0: int, batch: int, T: int, device=None) -> torch.Tensor:
    """Original integer-step convention: month advances by 1 per timestep."""
    m = torch.fmod(torch.arange(start_month0, start_month0 + T, dtype=torch.float32), 12)
    return m.expand(batch, T).to(device)


# ===========================================================================
# Transformer building blocks
# ===========================================================================

class Attention(nn.Module):
    """Multi-head self-attention with optional key masking."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.qkv       = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm    = nn.Identity()
        self.k_norm    = nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj      = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, key_keep: Optional[torch.Tensor] = None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_mask = None
        if key_keep is not None:
            attn_mask = key_keep[:, None, None, :]      # bool: True = may attend
        if MANUAL_ATTENTION:
            a = (q * self.head_dim ** -0.5) @ k.transpose(-2, -1)
            if attn_mask is not None:
                a = a.masked_fill(~attn_mask, float("-inf"))
            x = self.attn_drop(a.softmax(-1)) @ v
        else:
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class Mlp(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, in_features, hidden_features, drop=0.0):
        super().__init__()
        self.fc1   = nn.Linear(in_features, hidden_features)
        self.act   = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2   = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Block(nn.Module):
    """Transformer block: LayerNorm → Attention → residual → LayerNorm → MLP → residual."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = Attention(dim, num_heads, qkv_bias=True, attn_drop=attn_drop, proj_drop=drop)
        self.ls1   = nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.ls2   = nn.Identity()

    def forward(self, x, key_keep=None):
        x = x + self.ls1(self.attn(self.norm1(x), key_keep))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


# ===========================================================================
# Encoder (the core embedding model)
# ===========================================================================

class Encoder(nn.Module):
    """
    Per-pixel temporal transformer encoder.

    Token layout (identical to the original VGE checkpoint):
        [latlon token]
        + for each band group in BAND_GROUPS order: T tokens (SRTM: 1 token)
        + T Dynamic World tokens

    Forward returns a 128-d pooled embedding per pixel.
    Hidden / missing tokens are masked from attention and pooling.
    """

    def __init__(self, embedding_size=128, channel_embed_ratio=0.25, month_embed_ratio=0.25,
                 depth=2, mlp_ratio=4, num_heads=8, max_sequence_length=36, drop=0.0):
        super().__init__()
        self.band_groups        = BAND_GROUPS
        self.embedding_size     = embedding_size
        self.band_group_to_idx  = {g: i for i, g in enumerate(BAND_GROUPS)}
        self.band_group_to_idx["dynamic_world"] = len(BAND_GROUPS)

        # Per-band-group linear projections → embedding space
        self.eo_patch_embed = nn.ModuleDict(
            {g: nn.Linear(len(idx), embedding_size) for g, idx in BAND_GROUPS.items()}
        )
        self.dw_embed     = nn.Embedding(NUM_DW_CLASSES + 1, embedding_size)
        self.latlon_embed = nn.Linear(3, embedding_size)
        self.blocks       = nn.ModuleList(
            [Block(embedding_size, num_heads, mlp_ratio, drop=drop) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embedding_size)

        # Positional / temporal / channel embedding dimensions
        self.max_sequence_length = max_sequence_length
        self.pos_dim   = int(embedding_size * (1 - (channel_embed_ratio + month_embed_ratio)))
        self.ch_dim    = int(embedding_size * channel_embed_ratio)
        self.month_dim = int(embedding_size * month_embed_ratio)

        # Fixed sinusoid table (non-learnable)
        self.pos_embed = nn.Parameter(
            sinusoid_table(max_sequence_length, self.pos_dim)[None], requires_grad=False
        )
        # Month encoding table (frozen, integer offsets for state-dict compatibility)
        self.month_embed   = nn.Embedding.from_pretrained(month_table(self.month_dim), freeze=True)
        # Channel embedding (learnable, one vector per band group + DW)
        self.channel_embed = nn.Embedding(len(BAND_GROUPS) + 1, self.ch_dim)

        self.apply(_init_weights)

    @staticmethod
    def cartesian(latlons: torch.Tensor) -> torch.Tensor:
        """Convert (lat, lon) degrees to 3-D Cartesian unit vector."""
        r   = latlons * math.pi / 180
        lat, lon = r[:, 0], r[:, 1]
        return torch.stack(
            [torch.cos(lat) * torch.cos(lon),
             torch.cos(lat) * torch.sin(lon),
             torch.sin(lat)],
            dim=-1,
        )

    def tokenize(self, x, dw, latlons, months, band_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert raw inputs to token sequence + keep mask.

        Returns:
            tokens  (B, N, D)  float32
            keep    (B, N)     bool  — True = token is valid and attends
        """
        B, T, _ = x.shape
        dev = x.device
        if T > self.max_sequence_length:
            raise ValueError(
                f"T={T} exceeds max_sequence_length={self.max_sequence_length}. "
                f"Re-create the Encoder with a larger max_sequence_length."
            )
        # Zero out hidden values so masked keys cannot leak NaN through 0 × NaN
        hidden = band_mask.bool() | ~torch.isfinite(x)
        x = torch.where(hidden, torch.zeros_like(x), x)

        m_emb = month_encoding(months, self.month_dim)       # (B, T, dm)
        p_emb = self.pos_embed[:, :T, :].expand(B, T, -1)   # (B, T, dp)

        toks, keeps = [], []
        for g, idx in self.band_groups.items():
            t  = self.eo_patch_embed[g](x[:, :, idx])
            ch = self.channel_embed.weight[self.band_group_to_idx[g]].expand(B, T, -1)
            g_hidden = hidden[:, :, idx].any(-1)
            if g == "SRTM":
                # SRTM is static (one token per pixel, not per timestep)
                enc = torch.cat(
                    [torch.zeros_like(m_emb[:, :1]),
                     ch[:, :1],
                     torch.zeros_like(p_emb[:, :1])], -1
                )
                t, g_hidden = t[:, :1], g_hidden[:, :1]
            else:
                enc = torch.cat([m_emb, ch, p_emb], -1)
            toks.append(t + enc)
            keeps.append(~g_hidden)

        # Dynamic World tokens
        t  = self.dw_embed(dw)
        ch = self.channel_embed.weight[self.band_group_to_idx["dynamic_world"]].expand(B, T, -1)
        toks.append(t + torch.cat([m_emb, ch, p_emb], -1))
        keeps.append(dw != DW_MISSING)

        # Lat/lon token (always valid)
        ll     = self.latlon_embed(self.cartesian(latlons)).unsqueeze(1)
        tokens = torch.cat([ll] + toks, 1)
        keep   = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev)] + keeps, 1)
        return tokens, keep

    def encode(self, x, dw, latlons, months, band_mask=None):
        """
        Full forward pass returning (pooled, normed_tokens, keep).
        Used during training when we also need the token-level output for the decoder.
        """
        if band_mask is None:
            band_mask = torch.zeros_like(x)
        tokens, keep = self.tokenize(x, dw, latlons, months, band_mask)
        for blk in self.blocks:
            tokens = blk(tokens, keep)
        k      = keep.unsqueeze(-1).to(tokens.dtype)
        pooled = self.norm((tokens * k).sum(1) / k.sum(1).clamp_min(1.0))
        return pooled, self.norm(tokens), keep

    def forward(self, x, dw, latlons, months, band_mask=None, return_tokens=False):
        """
        Standard forward pass.

        Args:
            x          (B, T, 17)  normalized float32, NaN where missing
            dw         (B, T)      int64 Dynamic World class (9 = missing)
            latlons    (B, 2)      float32 (lat, lon) degrees
            months     (B, T)      float32 fractional month in [0, 12)
            band_mask  (B, T, 17)  float32 1 = mask this value (optional)
            return_tokens          if True, return (tokens, keep) instead of pooled

        Returns:
            pooled  (B, 128)  float32  masked-mean-pooled embedding
        """
        if band_mask is None:
            band_mask = torch.zeros_like(x)
        tokens, keep = self.tokenize(x, dw, latlons, months, band_mask)
        for blk in self.blocks:
            tokens = blk(tokens, keep)
        if return_tokens:
            return self.norm(tokens), keep
        k      = keep.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * k).sum(1) / k.sum(1).clamp_min(1.0)
        return self.norm(pooled)


# ===========================================================================
# Decoder (reconstruction head — used during MAE pretraining, not KD)
# ===========================================================================

class Decoder(nn.Module):
    """
    Reconstruction decoder that mirrors the encoder.
    Used for the MAE / reconstruction objective during pretraining.
    Not required for the KD pipeline, but included so the full checkpoint loads.
    """

    def __init__(self, channel_embeddings: nn.Embedding, encoder_embed_dim=128,
                 decoder_embed_dim=128, decoder_depth=2, decoder_num_heads=8,
                 mlp_ratio=4, max_sequence_length=36):
        super().__init__()
        self.band_groups       = BAND_GROUPS
        self.band_group_to_idx = {g: i for i, g in enumerate(BAND_GROUPS)}
        self.band_group_to_idx["dynamic_world"] = len(BAND_GROUPS)

        self.decoder_embed  = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        self.mask_token     = nn.Parameter(torch.zeros(decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)]
        )
        self.decoder_norm  = nn.LayerNorm(decoder_embed_dim)
        self.eo_decoder_pred = nn.ModuleDict(
            {g: nn.Linear(decoder_embed_dim, len(idx)) for g, idx in BAND_GROUPS.items()}
        )
        self.dw_decoder_pred = nn.Linear(decoder_embed_dim, NUM_DW_CLASSES)
        self.channel_embeddings = channel_embeddings   # shared with encoder

        rem        = decoder_embed_dim - channel_embeddings.weight.shape[-1]
        self.half  = rem // 2
        self.pos_embed   = nn.Parameter(
            sinusoid_table(max_sequence_length, self.half)[None], requires_grad=False
        )
        self.month_embed = nn.Embedding.from_pretrained(month_table(self.half), freeze=True)
        self.apply(_init_weights)

    def _embeddings(self, months: torch.Tensor, T: int) -> torch.Tensor:
        B = months.shape[0]
        m = month_encoding(months, self.half)
        p = self.pos_embed[:, :T].expand(B, T, -1)
        parts = [
            torch.zeros(B, 1, self.half * 2 + self.channel_embeddings.weight.shape[-1],
                        device=months.device)
        ]
        for g, i in self.band_group_to_idx.items():
            ch = self.channel_embeddings.weight[i].expand(B, T, -1)
            if g == "SRTM":
                parts.append(torch.cat([torch.zeros_like(m[:, :1]), ch[:, :1],
                                        torch.zeros_like(p[:, :1])], -1))
            else:
                parts.append(torch.cat([m, ch, p], -1))
        return torch.cat(parts, 1)

    def forward(self, tokens, keep, months) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = months.shape
        x = self.decoder_embed(tokens)
        x = torch.where(keep.unsqueeze(-1), x, self.mask_token.to(x.dtype))
        x = x + self._embeddings(months, T)
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)[:, 1:]   # drop latlon token
        out, pos = torch.zeros(B, T, NUM_BANDS, device=x.device, dtype=x.dtype), 0
        for g, idx in self.band_groups.items():
            n    = 1 if g == "SRTM" else T
            pred = self.eo_decoder_pred[g](x[:, pos:pos + n])
            out[:, :, idx] = pred.expand(B, T, -1) if g == "SRTM" else pred
            pos += n
        dw_logits = self.dw_decoder_pred(x[:, pos:pos + T])
        return out, dw_logits


def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


# ===========================================================================
# Backbone — Encoder + Decoder with checkpoint loading
# ===========================================================================

class Backbone(nn.Module):
    """
    Full VGE-2 model: Encoder + Decoder.
    Checkpoint keys are 'encoder.*' and 'decoder.*'.

    Typical usage:
        backbone = Backbone()
        backbone.load_base("weights/base_weights.pt")
        encoder  = backbone.encoder   # the part we care about for KD
    """

    def __init__(self, max_sequence_length: int = 36, drop: float = 0.0):
        super().__init__()
        self.encoder = Encoder(max_sequence_length=max_sequence_length, drop=drop)
        self.decoder = Decoder(self.encoder.channel_embed,
                               max_sequence_length=max_sequence_length)

    def load_base(self, path: str, strict: bool = True) -> Dict[str, str]:
        """
        Load a checkpoint produced by train_ssl.py or the original training.

        Accepts checkpoint layouts:
            {"backbone": state_dict, ...}   — from train_ssl.py
            {"model": state_dict}
            {"state_dict": state_dict}
            flat state_dict

        Returns a dict of verification messages (sinusoid / month encoding checks).

        Raises:
            ValueError  if the positional tables in the checkpoint are not the
                        expected fixed sinusoids.
            RuntimeError if strict=True and there are missing or unexpected keys.
        """
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if "backbone" in sd:
            sd = sd["backbone"]
        sd = sd.get("model", sd.get("state_dict", sd))
        report = {}

        # Verify positional tables are the fixed sinusoid (not learned)
        for key in ["encoder.pos_embed", "decoder.pos_embed"]:
            if key in sd:
                ck   = sd.pop(key)[0]
                ours = dict(self.named_parameters())[key][0, : ck.shape[0]]
                err  = (ck - ours).abs().max().item()
                report[key] = f"rows={ck.shape[0]}, max|diff|={err:.2e}"
                if err > 1e-4:
                    raise ValueError(
                        f"{key} in checkpoint is not the fixed sinusoid table (err={err:.2e}). "
                        f"This checkpoint was trained with learned positional embeddings, "
                        f"which is incompatible with this architecture."
                    )

        # Verify month encoding tables
        for key in ["encoder.month_embed.weight", "decoder.month_embed.weight"]:
            if key in sd:
                ck  = sd[key]
                err = (ck - dict(self.named_parameters())[key]).abs().max().item()
                report[key] = f"max|diff|={err:.2e}"

        missing, unexpected = self.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith("pos_embed")]
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Checkpoint load failed.\n"
                f"  Missing keys  : {missing}\n"
                f"  Unexpected keys: {unexpected}"
            )
        return report

    def compatible_state_dict(self, seq_len: int = 24) -> Dict[str, torch.Tensor]:
        """State dict compatible with the original 24-step architecture."""
        sd = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        for key in ["encoder.pos_embed", "decoder.pos_embed"]:
            sd[key] = sd[key][:, :seq_len]
        return sd


# ===========================================================================
# AgriHeads — auxiliary fine-tuning heads (not needed for KD, included for completeness)
# ===========================================================================

class AgriHeads(nn.Module):
    """Auxiliary prediction heads used only during supervised fine-tuning."""

    def __init__(self, dim: int, tasks: Dict[str, int], ctx_dim: int = 4, pheno_bins: int = 12):
        super().__init__()
        self.predictor  = nn.Sequential(
            nn.Linear(dim + ctx_dim, 256), nn.GELU(), nn.Linear(256, dim)
        )
        self.pheno      = nn.Sequential(
            nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, pheno_bins)
        )
        self.task_heads = nn.ModuleDict({k: nn.Linear(dim, n) for k, n in tasks.items()})
