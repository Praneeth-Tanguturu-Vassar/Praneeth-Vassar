"""
swin.py — Swin-inspired spatial attention over per-pixel encoder tokens.

Registered as "swin" in the spatial method registry.

    tokens   (B, H, W, L, D)  encoder tokens; L = token positions, D = 128
    observed (B, H, W, L)     bool, False = no data: never used as a key
    hidden   (B, H, W, L)     bool, optional: MAE-masked positions
    origin   (row, col)       global pixel index of top-left pixel (int or tensor of shape (B,))
    returns  (B, H, W, L, D)

Attention runs across space only, separately for each token position.
Block 1 uses windows on the global grid; Block 2 uses windows shifted by half
a window size. A pixel sees at most 2*(window-1) = 14 px away, so a halo of
16 px makes tiled inference seam-free across tile borders.

Output is  tokens + gamma * Swin(tokens),  where gamma is a learnable vector
initialised at zero (the gate from ViT-Adapter, Chen et al., ICLR 2023).
An untrained module therefore returns its input exactly — safe identity init.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spatial import register
from spatial.base import SpatialBase


class WindowBlock(nn.Module):
    """Single Swin window-attention block with relative position bias."""

    def __init__(self, dim: int = 64, heads: int = 4, window: int = 8,
                 shift: int = 0, mlp_ratio: int = 2):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.window = window
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv  = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.mlp  = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        # Relative position bias table: (2W-1)^2 entries, one per head
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)

        # Pre-compute relative position index (not a parameter)
        yx  = torch.stack(
            torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        ).flatten(1)                               # (2, W*W)
        rel = yx[:, :, None] - yx[:, None, :] + window - 1   # (2, W*W, W*W)
        self.register_buffer("rel_index", rel[0] * (2 * window - 1) + rel[1],
                             persistent=False)     # (W*W, W*W)

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                row: int, col: int) -> torch.Tensor:
        """
        x     (N, H, W, C)  N = token positions (one tile's worth)
        valid (N, H, W)     bool, True = pixel has data for this token
        row, col            global top-left pixel coordinates (for shift alignment)
        returns (N, H, W, C)
        """
        N, H, W, C = x.shape
        M = self.window
        head_dim = C // self.heads

        # Pad so H and W are multiples of M (cyclic shift handled via offset)
        top   = (row  - self.shift) % M
        left  = (col  - self.shift) % M
        bot   = -(H + top)  % M
        right = -(W + left) % M

        xp = F.pad(x,     (0, 0, left, right, top, bot))   # pad W then H
        vp = F.pad(valid, (left, right, top, bot), value=False)
        _, Hp, Wp = vp.shape

        nh, nw = Hp // M, Wp // M
        n_win  = N * nh * nw

        # Partition into windows
        win = (xp.reshape(N, nh, M, nw, M, C)
                 .permute(0, 1, 3, 2, 4, 5)
                 .reshape(n_win, M * M, C))
        key_ok = (vp.reshape(N, nh, M, nw, M)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(n_win, M * M))

        # QKV attention
        q, k, v = (self.qkv(self.norm1(win))
                       .reshape(n_win, M * M, 3, self.heads, head_dim)
                       .permute(2, 0, 3, 1, 4))             # each: (n_win, heads, M*M, hd)

        # Attention mask: each pixel can always attend to itself
        eye     = torch.eye(M * M, dtype=torch.bool, device=x.device)
        allowed = key_ok[:, None, :] | eye                  # (n_win, 1, M*M)

        # Relative position bias (heads, M*M, M*M) broadcast over windows
        bias = self.bias[self.rel_index].permute(2, 0, 1)   # (heads, M*M, M*M)
        attn_mask = (bias[None]
                     + torch.zeros_like(allowed, dtype=bias.dtype)
                       .masked_fill(~allowed, float("-inf"))[:, None])

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask.to(q.dtype)
        )                                                    # (n_win, heads, M*M, hd)

        win = win + self.proj(attn_out.transpose(1, 2).reshape(n_win, M * M, C))
        win = win + self.mlp(self.norm2(win))

        # Un-partition
        out = (win.reshape(N, nh, nw, M, M, C)
                  .permute(0, 1, 3, 2, 4, 5)
                  .reshape(N, Hp, Wp, C))
        return out[:, top:top + H, left:left + W]


@register("swin")
class SwinSpatial(SpatialBase):
    """
    Two-block Swin spatial attention: regular windows then shifted windows.

    Projects 128-d encoder tokens down to `dim`, runs both WindowBlocks,
    projects back up. A gamma gate (init=0) means an untrained module is
    an exact identity — safe to insert into any pretrained pipeline.

    Only valid (observed) pixels are updated; missing pixels pass through
    unchanged regardless of training.

    Registered as "swin" — select with spatial.type: "swin" in the config.
    """

    def __init__(self, cfg: dict):
        token_dim       = cfg.get("token_dim",       128)
        dim             = cfg.get("dim",             64)
        heads           = cfg.get("heads",           4)
        window          = cfg.get("window",          8)
        use_checkpoint  = cfg.get("use_checkpoint",  True)
        token_chunk     = cfg.get("token_chunk",     96)
        super().__init__()
        self.token_chunk    = token_chunk
        self.use_checkpoint = use_checkpoint

        self.mask_token = nn.Parameter(torch.zeros(token_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.down = nn.Linear(token_dim, dim)
        self.blocks = nn.ModuleList([
            WindowBlock(dim, heads, window, shift=0),          # regular window
            WindowBlock(dim, heads, window, shift=window // 2), # shifted window
        ])
        self.up    = nn.Linear(dim, token_dim)
        self.gamma = nn.Parameter(torch.zeros(token_dim))     # starts at 0 → identity

    def _one_chunk(self, tok: torch.Tensor, valid: torch.Tensor,
                   hidden, row: int, col: int) -> torch.Tensor:
        """
        Process one chunk of token positions.

        tok    (n, H, W, D)   n = chunk of token positions
        valid  (n, H, W)      bool
        hidden (n, H, W) | None  MAE-masked positions
        """
        # Replace hidden positions with mask_token before Swin sees them
        if hidden is not None:
            inp = torch.where(hidden[..., None],
                              self.mask_token.to(tok.dtype), tok)
        else:
            inp = tok

        h = self.down(inp)
        for blk in self.blocks:
            h = blk(h, valid, row, col)

        # Only update valid pixels; hidden/missing pixels pass through unchanged
        return torch.where(valid[..., None],
                           tok + self.gamma * self.up(h),
                           tok)

    def forward(self, tokens: torch.Tensor, observed: torch.Tensor,
                hidden=None,
                origin=(0, 0)) -> torch.Tensor:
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

                # (n, H, W, D) where n = min(token_chunk, L-i)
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
