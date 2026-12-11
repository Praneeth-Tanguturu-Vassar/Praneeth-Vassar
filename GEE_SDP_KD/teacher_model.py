"""
teacher_model.py — Frozen GEE-trained Teacher Model.

The teacher is the original VGE-2 encoder, trained on Google Earth Engine
satellite data. It is loaded from a checkpoint, completely frozen, and set
to evaluation mode. Its weights never change during KD training.

Architecture:
    Backbone.encoder  →  128-d embedding per pixel
    (Backbone.decoder is loaded but discarded — only the encoder is used)

Usage:
    teacher = TeacherModel("weights/base_weights.pt", device="cuda")
    with torch.no_grad():
        emb = teacher(x, dw, latlon, months, band_mask)   # (B, 128)

Frozen guarantee:
    - All parameters have requires_grad = False
    - Model is in eval() mode (BatchNorm / Dropout behave deterministically)
    - Forward pass is wrapped in torch.no_grad() for safety
    - Calling teacher.train() raises RuntimeError to prevent accidental unfreezing
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from vge.model import Backbone


class TeacherModel(nn.Module):
    """
    Frozen GEE-trained VGE-2 teacher encoder.

    Args:
        checkpoint_path     Path to the .pt checkpoint file.
        device              'cuda', 'cpu', 'mps', or 'auto'.
        max_sequence_length Model max timesteps (must be >= T in training data).
    """

    def __init__(self, checkpoint_path: str, device: str = "cpu",
                 max_sequence_length: int = 36):
        super().__init__()

        print(f"\n{'='*60}")
        print(f"[TeacherModel] LOADING GEE-TRAINED TEACHER")
        print(f"{'='*60}")
        print(f"  Checkpoint : {checkpoint_path}")
        print(f"  Device     : {device}")

        # -------------------------------------------------------------------
        # STEP 1: Resolve device
        # -------------------------------------------------------------------
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self._device = torch.device(device)
        print(f"  Resolved device: {self._device}")

        # -------------------------------------------------------------------
        # STEP 2: Verify checkpoint exists
        # -------------------------------------------------------------------
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"\n[TeacherModel] ERROR: Checkpoint not found at '{checkpoint_path}'.\n"
                f"  Please provide the GEE-trained VGE-2 checkpoint.\n"
                f"  Expected filename: best_weights_epoch_508.pt  (or base_weights.pt)\n"
                f"  Place it in the 'weights/' folder and update configs/kd_sdp.yaml."
            )
        print(f"  Checkpoint exists ✓")

        # -------------------------------------------------------------------
        # STEP 3: Build Backbone and load checkpoint
        # -------------------------------------------------------------------
        print(f"  Building Backbone (max_sequence_length={max_sequence_length}) ...")
        backbone = Backbone(max_sequence_length=max_sequence_length)

        print(f"  Loading checkpoint weights ...")
        try:
            report = backbone.load_base(str(ckpt_path), strict=True)
            print(f"  Checkpoint verification report:")
            for k, v in report.items():
                print(f"    {k}: {v}")
        except Exception as e:
            raise RuntimeError(
                f"\n[TeacherModel] ERROR loading checkpoint:\n  {e}\n"
                f"  Possible causes:\n"
                f"    1. Checkpoint has unexpected key names (check with torch.load).\n"
                f"    2. Checkpoint positional tables are not fixed sinusoids.\n"
                f"    3. Checkpoint was saved with a different architecture.\n"
            ) from e

        # -------------------------------------------------------------------
        # STEP 4: Extract encoder and freeze it
        # -------------------------------------------------------------------
        self.encoder = backbone.encoder   # Decoder is discarded

        # Freeze ALL parameters
        frozen_count = 0
        for name, param in self.encoder.named_parameters():
            param.requires_grad_(False)
            frozen_count += 1
        print(f"  Frozen {frozen_count} parameter tensors (all requires_grad=False)")

        # Verify freeze
        trainable = [n for n, p in self.encoder.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(
                f"[TeacherModel] BUG: These parameters are still trainable: {trainable}"
            )
        print(f"  Freeze verification: 0 trainable parameters ✓")

        # -------------------------------------------------------------------
        # STEP 5: Move to device and set eval mode
        # -------------------------------------------------------------------
        self.encoder.to(self._device)
        self.encoder.eval()
        print(f"  Model moved to {self._device} and set to eval() mode ✓")

        # -------------------------------------------------------------------
        # STEP 6: Print parameter count
        # -------------------------------------------------------------------
        total_params = sum(p.numel() for p in self.encoder.parameters())
        print(f"  Total parameters: {total_params:,} (all frozen)")
        print(f"[TeacherModel] ✓ Teacher ready — FROZEN, EVAL MODE")
        print(f"{'='*60}\n")

    # -----------------------------------------------------------------------
    # Safety: prevent accidental unfreezing
    # -----------------------------------------------------------------------
    def train(self, mode: bool = True):
        """Override: teacher always stays in eval mode."""
        if mode:
            raise RuntimeError(
                "[TeacherModel] Cannot set teacher to train mode — "
                "it must remain frozen and in eval() during the entire KD training. "
                "If you need a trainable model, use StudentModel instead."
            )
        return super().train(False)

    # -----------------------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, x: torch.Tensor, dw: torch.Tensor,
                latlons: torch.Tensor, months: torch.Tensor,
                band_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Generate 128-d embeddings for a batch of pixels.

        Args:
            x          (B, T, 17)  float32  normalized band values (NaN → 0 + masked)
            dw         (B, T)      int64    Dynamic World class (9 = missing)
            latlons    (B, 2)      float32  (lat, lon) in degrees
            months     (B, T)      float32  fractional month-of-year in [0, 12)
            band_mask  (B, T, 17)  float32  1 = this value is missing (optional)

        Returns:
            (B, 128)  float32  teacher embeddings (detached from graph)
        """
        if band_mask is None:
            band_mask = torch.zeros_like(x)
        return self.encoder(x, dw, latlons, months, band_mask)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters())
