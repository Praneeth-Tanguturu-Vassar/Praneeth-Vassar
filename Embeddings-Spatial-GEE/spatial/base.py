"""
base.py — Abstract interface that every spatial attention method must implement.

All spatial modules receive encoder tokens over a (B, H, W) pixel grid and
return refined tokens of the same shape.  The contract is identical to the
original SwinSpatial signature so existing code is unaffected.

Forward signature
-----------------
    tokens   (B, H, W, L, D)   encoder tokens; L = token positions, D = 128
    observed (B, H, W, L)      bool — True = pixel has valid data for this token
    hidden   (B, H, W, L)      bool — optional MAE-masked positions
    origin   (row, col)        global pixel index of top-left corner (for tiled inference)

Returns
-------
    (B, H, W, L, D)   same shape as tokens
"""
from __future__ import annotations

import torch.nn as nn


class SpatialBase(nn.Module):
    """
    Base class for all spatial attention methods.

    Subclasses must override forward().  Everything else (checkpointing,
    parameter counting, device movement) is handled by nn.Module as usual.
    """

    def forward(self, tokens, observed, hidden=None, origin=(0, 0)):
        """
        Args:
            tokens   (B, H, W, L, D)  encoder token grid
            observed (B, H, W, L)     bool, True = valid data at this token position
            hidden   (B, H, W, L)     bool, optional MAE mask (replaced by mask_token)
            origin   (row, col)       global top-left pixel index — used to align
                                      shifted windows / neighborhood grids for seam-free
                                      tiled inference

        Returns:
            (B, H, W, L, D)  spatially-refined tokens, same shape as input
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement forward()"
        )
