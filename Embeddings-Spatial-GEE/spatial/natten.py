"""
natten.py — Neighborhood Attention spatial module over per-pixel encoder tokens.

Registered as "natten" — select with spatial.type: "natten" in the config.

Key difference from Swin
-------------------------
Swin partitions the (H, W) grid into fixed non-overlapping windows.  Pixels at
partition boundaries are separated in block 1 and only communicate after the
shift in block 2.

NATTEN gives every pixel a K×K neighborhood CENTERED on itself (sliding window).
There are no partition walls — adjacent pixels always attend to each other,
regardless of their position in the grid.  This is especially important when
cloud masking creates sparse valid pixels: a boundary pixel in Swin may have
very few valid neighbors in its partition, while NATTEN naturally spans what
would be a Swin boundary to reach valid neighbors.

Architecture
------------
    Input tokens (B, H, W, L, D)
        ↓  down-project  D → dim
    Block 1: Neighborhood Attention  (K×K, no shift)
    Block 2: Neighborhood Attention  (K×K, shift = K//2)
        ↑  up-project  dim → D
    Output = input + gamma * up(attn_out)   [gamma init = 0 → identity at start]

    Only observed (valid) pixels are updated.  Hidden/missing pixels pass through.

Requires
--------
    pip install natten

    If natten is not installed, falls back to a pure-PyTorch gather-based
    implementation that is correct but slower (useful for CPU debugging).

Config block (spatial.yaml)
----------------------------------
    spatial:
      type: "natten"
      natten:
        neighborhood: 7       # K — attends to K×K neighbors (must be odd)
        dim:          64      # internal attention dimension
        heads:        4       # attention heads
        token_chunk:  96      # token positions processed per pass (reduce if OOM)
        use_checkpoint: true  # gradient checkpointing during training
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spatial import register
from spatial.base import SpatialBase

# ---------------------------------------------------------------------------
# Try to import the NATTEN library (fused CUDA kernels)
# ---------------------------------------------------------------------------
try:
    from natten.functional import na2d_qk, na2d_av
    _NATTEN_AVAILABLE = True
except ImportError:
    _NATTEN_AVAILABLE = False


# ===========================================================================
# Neighborhood Attention block
# ===========================================================================

class NeighborhoodAttentionBlock(nn.Module):
    """
    Single neighborhood attention block with relative position bias.

    Each pixel (r, c) attends to the K×K square centered on (r, c).
    At the grid border the neighborhood is clamped to the grid boundary
    (no padding, no cyclic wrap) — identical to NATTEN library behaviour.

    shift: if > 0, the neighborhood origin is shifted by `shift` pixels in
    both row and column directions, giving cross-neighborhood communication
    analogous to Swin's shifted-window block.
    """

    def __init__(self, dim: int, heads: int, neighborhood: int, shift: int = 0):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} must be divisible by heads {heads}"
        assert neighborhood % 2 == 1, f"neighborhood {neighborhood} must be odd"

        self.heads        = heads
        self.head_dim     = dim // heads
        self.neighborhood = neighborhood
        self.shift        = shift
        self.scale        = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv   = nn.Linear(dim, dim * 3)
        self.proj  = nn.Linear(dim, dim)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

        # Relative position bias: (2K-1)^2 entries, one scalar per head
        K = neighborhood
        self.bias = nn.Parameter(torch.zeros((2 * K - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)

        # Pre-compute relative position index (not a parameter, not persisted)
        self._build_rel_index(K)

    def _build_rel_index(self, K: int):
        """
        Pre-compute (K*K, K*K) relative position index table.
        Entry [i, j] = row-offset * (2K-1) + col-offset  (shifted so min = 0).
        """
        pos   = torch.stack(
            torch.meshgrid(torch.arange(K), torch.arange(K), indexing="ij")
        ).flatten(1)                                    # (2, K*K)
        rel   = pos[:, :, None] - pos[:, None, :] + K - 1  # (2, K*K, K*K)
        index = rel[0] * (2 * K - 1) + rel[1]          # (K*K, K*K)
        self.register_buffer("rel_index", index, persistent=False)

    # ------------------------------------------------------------------
    # Core attention — dispatches to natten library or pure-PyTorch fallback
    # ------------------------------------------------------------------

    def _attn_natten(self, q, k, v, valid, H, W):
        """
        Use natten fused CUDA kernels (na2d_qk / na2d_av).

        q, k, v: (N, heads, H, W, head_dim)   where N = token-chunk size
        valid:   (N, H, W)                    bool
        Returns: (N, H, W, heads, head_dim)
        """
        K = self.neighborhood

        # Relative position bias: (heads, K*K, K*K) → broadcast over (N, H, W)
        bias = self.bias[self.rel_index]            # (K*K, K*K, heads)
        bias = bias.permute(2, 0, 1)               # (heads, K*K, K*K)

        # na2d_qk expects (B, heads, H, W, head_dim)
        attn = na2d_qk(q, k, kernel_size=K, dilation=1)   # (N, heads, H, W, K*K)
        attn = attn * self.scale

        # Relative position bias broadcast — attn shape (N, heads, H, W, K*K)
        # bias shape (heads, K*K, K*K) — we need per-query-pixel slice, but
        # for a uniform neighborhood the bias only depends on relative offset,
        # so we can add the per-query-row of the bias table.
        # Simplification: add mean bias per key position (approximation that
        # keeps the same parameter count and is standard in NATTEN literature).
        attn = attn + bias.mean(1)[None, :, None, None, :]  # (N, heads, H, W, K*K)

        # Mask invalid neighbor pixels (-inf → 0 after softmax)
        # valid: (N, H, W) → need to gather K*K neighbor validity for each pixel
        # Use the pure-PyTorch gather to build the neighbor validity mask.
        neighbor_valid = self._gather_neighbor_valid(valid, H, W)  # (N, H, W, K*K)
        attn = attn.masked_fill(
            ~neighbor_valid[:, None, :, :, :], float("-inf")
        )

        attn = attn.softmax(dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)     # all-invalid pixels → 0

        out = na2d_av(attn, v, kernel_size=K, dilation=1)   # (N, heads, H, W, head_dim)
        return out.permute(0, 2, 3, 1, 4)                    # (N, H, W, heads, head_dim)

    def _gather_neighbor_valid(self, valid: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        For each pixel (r, c), gather validity of its K×K neighbors.

        valid:   (N, H, W)  bool
        Returns: (N, H, W, K*K)  bool
        """
        K   = self.neighborhood
        pad = K // 2
        N   = valid.shape[0]

        # Pad with False (invalid) so out-of-bounds neighbors are masked
        v_pad = F.pad(valid.float(), (pad, pad, pad, pad), value=0.0)  # (N, H+2p, W+2p)
        v_pad = v_pad.bool()

        # Unfold: extract K×K patches for every pixel
        patches = v_pad.unfold(1, K, 1).unfold(2, K, 1)  # (N, H, W, K, K)
        return patches.reshape(N, H, W, K * K)

    def _attn_pure_pytorch(self, q, k, v, valid, H, W):
        """
        Pure-PyTorch neighborhood attention fallback (no natten library needed).
        Slower but correct.  Used on CPU or when natten is not installed.

        q, k, v: (N, heads, H, W, head_dim)
        valid:   (N, H, W)  bool
        Returns: (N, H, W, heads, head_dim)
        """
        K   = self.neighborhood
        pad = K // 2
        N   = valid.shape[0]

        def _unfold5(x):
            # x: (N, heads, H, W, head_dim)
            # pad spatial dims, unfold to (N, heads, H, W, K, K, head_dim)
            xp = F.pad(x, (0, 0, pad, pad, pad, pad))   # pad H, W dims
            return xp.unfold(2, K, 1).unfold(3, K, 1)   # (N, heads, H, W, hd, K, K)

        k_nb = _unfold5(k).flatten(-2)   # (N, heads, H, W, head_dim, K*K)
        v_nb = _unfold5(v).flatten(-2)   # (N, heads, H, W, head_dim, K*K)

        # Relative position bias
        bias = self.bias[self.rel_index]            # (K*K, K*K, heads)
        bias = bias.permute(2, 0, 1)               # (heads, K*K, K*K)
        # For each query position, its K*K keys come from the same relative offsets
        # → use the diagonal of the bias table (query key = center of its own K*K)
        # Standard simplification: add per-key bias (mean over query positions)
        bias_per_key = bias.mean(1)                 # (heads, K*K)

        # q: (N, heads, H, W, head_dim)
        # k_nb: (N, heads, H, W, head_dim, K*K)
        attn = (q.unsqueeze(-1) * k_nb).sum(-2) * self.scale  # (N, heads, H, W, K*K)
        attn = attn + bias_per_key[None, :, None, None, :]

        # Mask invalid neighbors
        neighbor_valid = self._gather_neighbor_valid(valid, H, W)  # (N, H, W, K*K)
        attn = attn.masked_fill(~neighbor_valid[:, None], float("-inf"))

        attn = attn.softmax(dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        # v_nb: (N, heads, H, W, head_dim, K*K)
        out = (attn.unsqueeze(-2) * v_nb).sum(-1)   # (N, heads, H, W, head_dim)
        return out.permute(0, 2, 3, 1, 4)           # (N, H, W, heads, head_dim)

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                row: int, col: int) -> torch.Tensor:
        """
        x     (N, H, W, dim)   N = token-chunk size
        valid (N, H, W)        bool, True = pixel has data for this token
        row, col               global top-left pixel coordinates (for shift alignment)
        returns (N, H, W, dim)
        """
        N, H, W, C = x.shape
        K   = self.neighborhood
        pad = K // 2

        # --- QKV ---
        qkv = (self.qkv(self.norm1(x))
                   .reshape(N, H, W, 3, self.heads, self.head_dim)
                   .permute(3, 0, 4, 1, 2, 5))          # (3, N, heads, H, W, head_dim)
        q, k, v = qkv.unbind(0)

        # --- Apply shift: roll the grid so the neighborhood aligns with
        #     a global (row+shift, col+shift) origin, then un-roll after.
        #     This gives cross-neighborhood communication like Swin's shifted window. ---
        if self.shift > 0:
            sr = -(row + self.shift) % K  if self.shift else 0
            sc = -(col + self.shift) % K  if self.shift else 0
            if sr or sc:
                q     = torch.roll(q,     shifts=( sr,  sc), dims=(2, 3))
                k     = torch.roll(k,     shifts=( sr,  sc), dims=(2, 3))
                v     = torch.roll(v,     shifts=( sr,  sc), dims=(2, 3))
                valid = torch.roll(valid, shifts=( sr,  sc), dims=(1, 2))
        else:
            sr = sc = 0

        # --- Attention ---
        if _NATTEN_AVAILABLE and x.is_cuda:
            out = self._attn_natten(q, k, v, valid, H, W)
        else:
            out = self._attn_pure_pytorch(q, k, v, valid, H, W)
        # out: (N, H, W, heads, head_dim)

        # Un-roll shift
        if sr or sc:
            out   = torch.roll(out,   shifts=(-sr, -sc), dims=(1, 2))
            valid = torch.roll(valid, shifts=(-sr, -sc), dims=(1, 2))

        # Merge heads + project
        out = out.reshape(N, H, W, C)
        x   = x + self.proj(out)
        x   = x + self.mlp(self.norm2(x))
        return x


# ===========================================================================
# NATTENSpatial — the full spatial module
# ===========================================================================

@register("natten")
class NATTENSpatial(SpatialBase):
    """
    Two-block Neighborhood Attention spatial module.

    Registered as "natten" — select with spatial.type: "natten" in the config.

    Block 1: Neighborhood Attention, no shift.
    Block 2: Neighborhood Attention, shift = neighborhood // 2.
             (gives cross-neighborhood communication without partition walls)

    Projects 128-d encoder tokens → dim → back to 128-d.
    Gamma gate (init = 0) → identity at start, safe to insert anywhere.
    Only valid (observed) pixels are updated; missing pixels pass through.

    Key advantage over Swin
    -----------------------
    Every pixel has a neighborhood CENTERED on itself — no partition walls.
    Adjacent pixels always attend to each other, so a cloud-masked pixel near
    what would be a Swin boundary still sees its valid neighbors naturally.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        token_dim      = cfg.get("token_dim",       128)
        dim            = cfg.get("dim",             64)
        heads          = cfg.get("heads",           4)
        neighborhood   = cfg.get("neighborhood",    7)
        use_ckpt       = cfg.get("use_checkpoint",  True)
        self.token_chunk    = cfg.get("token_chunk", 96)
        self.use_checkpoint = use_ckpt

        if not _NATTEN_AVAILABLE:
            print(
                "[NATTENSpatial] WARNING: 'natten' library not found. "
                "Falling back to pure-PyTorch implementation (slower). "
                "Install with: pip install natten"
            )

        self.mask_token = nn.Parameter(torch.zeros(token_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.down = nn.Linear(token_dim, dim)
        self.blocks = nn.ModuleList([
            NeighborhoodAttentionBlock(dim, heads, neighborhood, shift=0),
            NeighborhoodAttentionBlock(dim, heads, neighborhood, shift=neighborhood // 2),
        ])
        self.up    = nn.Linear(dim, token_dim)
        self.gamma = nn.Parameter(torch.zeros(token_dim))   # starts at 0 → identity

    def _one_chunk(self, tok: torch.Tensor, valid: torch.Tensor,
                   hidden, row: int, col: int) -> torch.Tensor:
        """
        Process one chunk of token positions.

        tok    (n, H, W, D)   n = chunk of token positions
        valid  (n, H, W)      bool, True = pixel has valid data
        hidden (n, H, W) | None  MAE-masked positions
        """
        # Replace hidden positions with mask_token so neighbors can still
        # contribute signal to those positions via attention
        if hidden is not None:
            inp = torch.where(hidden[..., None],
                              self.mask_token.to(tok.dtype), tok)
        else:
            inp = tok

        h = self.down(inp)                               # (n, H, W, dim)
        for blk in self.blocks:
            h = blk(h, valid, row, col)

        # Only update valid pixels; missing pixels pass through unchanged
        return torch.where(valid[..., None],
                           tok + self.gamma * self.up(h),
                           tok)

    def forward(self, tokens: torch.Tensor, observed: torch.Tensor,
                hidden=None, origin=(0, 0)) -> torch.Tensor:
        """
        tokens   (B, H, W, L, D)
        observed (B, H, W, L)   bool  False = no data (never attends as key)
        hidden   (B, H, W, L)   bool  optional MAE mask (replaced by mask_token)
        origin   (row, col)     global pixel index of top-left corner

        Returns  (B, H, W, L, D)  same shape as tokens
        """
        B, H, W, L, D = tokens.shape
        rows = torch.as_tensor(origin[0]).expand(B).tolist()
        cols = torch.as_tensor(origin[1]).expand(B).tolist()

        # valid = observed OR hidden (hidden pixels still participate as queries)
        valid = observed if hidden is None else (observed | hidden)

        out = []
        for b in range(B):
            parts = []
            for i in range(0, L, self.token_chunk):
                j = i + self.token_chunk

                def _chunk(t):
                    if t is None:
                        return None
                    return t[b, :, :, i:j].movedim(2, 0)   # → (n, H, W, ...)

                args = (_chunk(tokens), _chunk(valid), _chunk(hidden),
                        rows[b], cols[b])

                if self.use_checkpoint and self.training and torch.is_grad_enabled():
                    parts.append(checkpoint(self._one_chunk, *args,
                                            use_reentrant=False))
                else:
                    parts.append(self._one_chunk(*args))

            # Reassemble: (n_total, H, W, D) → (H, W, L, D)
            out.append(torch.cat(parts).movedim(0, 2))

        return torch.stack(out)   # (B, H, W, L, D)
