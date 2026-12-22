"""
student_model.py — Trainable SDP Student Model.

The student has the same architecture as the teacher (VGE-2 Encoder, 128-d output).
It is initialized with the teacher's pretrained weights (warm start), then fine-tuned
on SDP satellite data using the teacher's embeddings as targets.

Warm-start rationale:
    Initializing the student with teacher weights means it already produces
    good embeddings. The KD loss then guides it to maintain that quality while
    adapting to the slight domain gap between GEE-preprocessed and SDP-preprocessed
    satellite data (different cloud masking, compositing strategies).

    If the student received identical inputs to the teacher, the initial loss
    would be zero (identical weights + identical input = identical output).
    However, since SDP and GEE preprocessing differ (SCL vs Cloud Score+,
    different boxcar smoothing), the same geographic area produces different
    pixel values → non-zero loss from step 1.

Usage:
    student = StudentModel(
        teacher_checkpoint="weights/base_weights.pt",   # warm start
        device="cuda"
    )
    emb = student(x, dw, latlon, months, band_mask)   # (B, 128)
    # emb has gradients → backpropagate normally
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from vge.model import Backbone


class StudentModel(nn.Module):
    """
    Trainable VGE-2 student encoder.

    Args:
        teacher_checkpoint  Path to .pt file. If provided, student is initialized
                            with teacher weights (warm start). If None, the student
                            uses Xavier initialization (random start).
        device              'cuda', 'cpu', 'mps', or 'auto'.
        max_sequence_length Model max timesteps (must match teacher).
        drop                Dropout rate (0.0 for the standard VGE-2 encoder).
    """

    def __init__(self, teacher_checkpoint: Optional[str] = None,
                 device: str = "cpu", max_sequence_length: int = 36,
                 drop: float = 0.0):
        super().__init__()

        print(f"\n{'='*60}")
        print(f"[StudentModel] SETTING UP STUDENT MODEL")
        print(f"{'='*60}")
        print(f"  Init strategy : {'warm start (teacher weights)' if teacher_checkpoint else 'random (Xavier)'}")
        print(f"  Device        : {device}")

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
        # STEP 2: Build Backbone
        # -------------------------------------------------------------------
        print(f"  Building Backbone (max_sequence_length={max_sequence_length}, drop={drop}) ...")
        backbone = Backbone(max_sequence_length=max_sequence_length, drop=drop)

        # -------------------------------------------------------------------
        # STEP 3: Initialize weights
        # -------------------------------------------------------------------
        if teacher_checkpoint is not None:
            ckpt_path = Path(teacher_checkpoint)
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"\n[StudentModel] ERROR: Teacher checkpoint not found at '{teacher_checkpoint}'.\n"
                    f"  To use random initialization instead, pass teacher_checkpoint=None\n"
                    f"  and set student.init='random' in configs/kd_sdp.yaml."
                )
            print(f"  Loading teacher weights into student from: {teacher_checkpoint}")
            report = backbone.load_base(str(ckpt_path), strict=True)
            print(f"  Checkpoint verification report:")
            for k, v in report.items():
                print(f"    {k}: {v}")
            print(f"  Student initialized with teacher weights (warm start) ✓")
        else:
            print(f"  Student initialized with Xavier random weights ✓")

        # -------------------------------------------------------------------
        # STEP 4: Keep full backbone (encoder + decoder).
        # Decoder is needed for the MAE reconstruction loss.
        # -------------------------------------------------------------------
        self.backbone = backbone
        self.encoder  = backbone.encoder   # shortcut used throughout training
        self.decoder  = backbone.decoder   # used in MAE loss forward pass

        # -------------------------------------------------------------------
        # STEP 5: Ensure ALL parameters are trainable
        # -------------------------------------------------------------------
        trainable_count = 0
        frozen_count = 0
        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                # pos_embed and month_embed are non-learnable by design (sinusoid / frozen table)
                # This is correct — only the learned parameters should be trainable
                frozen_count += 1
            else:
                trainable_count += 1

        print(f"  Trainable parameters : {trainable_count} tensors")
        print(f"  Frozen (by design)   : {frozen_count} tensors "
              f"(pos_embed sinusoid + month_embed table — correct)")

        # -------------------------------------------------------------------
        # STEP 6: Move to device and set train mode
        # -------------------------------------------------------------------
        self.backbone.to(self._device)
        self.backbone.train()
        print(f"  Model moved to {self._device} and set to train() mode ✓")

        # -------------------------------------------------------------------
        # STEP 7: Print parameter counts
        # -------------------------------------------------------------------
        total_params     = sum(p.numel() for p in self.backbone.parameters())
        learnable_params = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        print(f"  Total parameters     : {total_params:,}")
        print(f"  Learnable parameters : {learnable_params:,}")
        print(f"[StudentModel] ✓ Student ready — TRAINABLE")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor, dw: torch.Tensor,
                latlons: torch.Tensor, months: torch.Tensor,
                band_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Generate 128-d embeddings for a batch of pixels (with gradients).

        Args:
            x          (B, T, 17)  float32  normalized band values
            dw         (B, T)      int64    Dynamic World class (9 = missing)
            latlons    (B, 2)      float32  (lat, lon) in degrees
            months     (B, T)      float32  fractional month-of-year in [0, 12)
            band_mask  (B, T, 17)  float32  1 = missing (optional)

        Returns:
            (B, 128)  float32  student embeddings (gradient-attached)
        """
        if band_mask is None:
            band_mask = torch.zeros_like(x)
        return self.encoder(x, dw, latlons, months, band_mask)

    def perturb_weights(self, noise_scale: float = 0.02):
        """
        Apply scale-proportional Gaussian noise to all trainable encoder weights.

        For each parameter p:
            p += noise_scale * std(p) * N(0, 1)

        This is Gaussian noise (bell-curve shaped, most values near 0, rare
        large values).  It is scale-aware: a weight with std=0.5 gets noise
        of magnitude ~0.01, while a weight with std=0.001 gets noise ~0.00002.
        This prevents small weights from being destroyed by large perturbations.

        Called automatically by kd_train.py if eff_rank stagnates after
        noise_trigger.check_epoch epochs.

        Args:
            noise_scale  float   fraction of each weight's std to use as noise
                                 (default 0.02 = 2% of std)
        """
        n_perturbed = 0
        with torch.no_grad():
            for name, param in self.encoder.named_parameters():
                if param.requires_grad and param.numel() > 1:
                    sigma = param.std().item()
                    if sigma > 0:
                        param.add_(noise_scale * sigma * torch.randn_like(param))
                        n_perturbed += 1
        print(f"  [perturb_weights] Applied Gaussian noise to {n_perturbed} "
              f"parameter tensors  (noise_scale={noise_scale})")

    def save_checkpoint(self, path: str, epoch: int, optimizer_state: dict = None,
                        loss: float = None, extra: dict = None):
        """
        Save student encoder weights + training metadata to a .pt file.

        Args:
            path            Output file path (e.g. 'runs/kd_run1/epoch_010.pt')
            epoch           Current epoch number (0-based)
            optimizer_state Adam/AdamW state dict (optional, for resuming)
            loss            Current epoch loss (optional, for reference)
            extra           Additional metadata dict (optional)
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "student": self.encoder.state_dict(),
            "student_decoder": self.decoder.state_dict(),
            "epoch": epoch,
            "max_sequence_length": self.encoder.max_sequence_length,
        }
        if optimizer_state is not None:
            ckpt["optimizer"] = optimizer_state
        if loss is not None:
            ckpt["loss"] = loss
        if extra is not None:
            ckpt.update(extra)
        torch.save(ckpt, path)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device: str = "cpu") -> "StudentModel":
        """
        Load a previously saved student checkpoint (produced by save_checkpoint).

        Args:
            checkpoint_path  Path to saved student .pt file
            device           Device to load onto

        Returns:
            StudentModel with loaded weights (requires_grad=True)
        """
        print(f"\n[StudentModel.from_checkpoint] Loading from {checkpoint_path} ...")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if "student" not in ckpt:
            raise KeyError(
                f"[StudentModel.from_checkpoint] ERROR: '{checkpoint_path}' "
                f"has no 'student' key. Keys found: {list(ckpt.keys())}"
            )
        msl     = int(ckpt.get("max_sequence_length", 36))
        student = cls(teacher_checkpoint=None, device=device, max_sequence_length=msl)
        student.encoder.load_state_dict(ckpt["student"])
        print(f"[StudentModel.from_checkpoint] ✓ Loaded epoch={ckpt.get('epoch', '?')} "
              f"loss={ckpt.get('loss', 'N/A')}")
        return student

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters())

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
