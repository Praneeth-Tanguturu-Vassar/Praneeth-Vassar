"""
kd_loss.py — Knowledge Distillation Loss Functions.

Three distillation losses are provided:
    cosine  — minimises cosine distance (PRIMARY, recommended)
    mse     — minimises L2 distance in embedding space
    combined— weighted sum of both

All losses:
    - Detach teacher embeddings (gradients only flow through student)
    - Return a scalar tensor suitable for loss.backward()

Usage:
    kd = KDLoss(loss_type="cosine")
    loss = kd(student_emb, teacher_emb)
    loss.backward()
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class KDLoss:
    """
    Knowledge Distillation Loss wrapper.

    Supports three modes:
        "cosine"    — 1 - cosine_similarity (range [0, 2], perfect = 0)
        "mse"       — mean squared error in embedding space
        "combined"  — cosine_weight * cosine + mse_weight * mse

    Args:
        loss_type       "cosine" | "mse" | "combined"
        cosine_weight   Weight for cosine loss (used when loss_type="combined")
        mse_weight      Weight for MSE loss (used when loss_type="combined")
    """

    def __init__(self, loss_type: str = "cosine",
                 cosine_weight: float = 1.0,
                 mse_weight: float = 0.5):
        valid = ("cosine", "mse", "combined")
        if loss_type not in valid:
            raise ValueError(f"[KDLoss] loss_type must be one of {valid}, got '{loss_type}'")
        self.loss_type      = loss_type
        self.cosine_weight  = cosine_weight
        self.mse_weight     = mse_weight

        print(f"[KDLoss] Initialized — type={loss_type}", end="")
        if loss_type == "combined":
            print(f"  cosine_weight={cosine_weight}  mse_weight={mse_weight}", end="")
        print()

    def __call__(self, student_emb: torch.Tensor,
                 teacher_emb: torch.Tensor) -> torch.Tensor:
        """
        Compute distillation loss.

        Args:
            student_emb  (B, D)  student embeddings (gradient-attached)
            teacher_emb  (B, D)  teacher embeddings (will be detached internally)

        Returns:
            scalar loss tensor
        """
        # Detach teacher to prevent any gradient flowing into it
        t = teacher_emb.detach()

        if self.loss_type == "cosine":
            return cosine_distillation_loss(student_emb, t)
        elif self.loss_type == "mse":
            return mse_distillation_loss(student_emb, t)
        else:   # combined
            return combined_distillation_loss(
                student_emb, t,
                cosine_weight=self.cosine_weight,
                mse_weight=self.mse_weight,
            )

    def name(self) -> str:
        return self.loss_type


# ---------------------------------------------------------------------------
# Standalone loss functions (can also be imported directly)
# ---------------------------------------------------------------------------

def cosine_distillation_loss(student_emb: torch.Tensor,
                              teacher_emb: torch.Tensor) -> torch.Tensor:
    """
    Cosine distillation loss: mean(1 - cosine_similarity).

    - Range: [0, 2]
    - 0 = perfect alignment
    - 2 = perfectly anti-aligned (worst case)
    - Gradients flow through student_emb only (teacher_emb.detach() is assumed)
    - Scale-invariant: direction matters, magnitude does not

    Why cosine over MSE for this task:
        Both teacher and student embeddings may have different magnitudes
        (the student adapts its scale during training). Cosine loss only
        cares about directional alignment, which is what matters for
        downstream similarity search and crop mapping.
    """
    return (1.0 - F.cosine_similarity(student_emb, teacher_emb, dim=-1)).mean()


def mse_distillation_loss(student_emb: torch.Tensor,
                           teacher_emb: torch.Tensor) -> torch.Tensor:
    """
    MSE distillation loss: mean((student - teacher)²).

    If student and teacher have identical weights AND identical inputs,
    this will be exactly 0 at step 0 (no gradient). This is the
    'cold start problem'. Cosine loss also has this issue but is more
    robust in practice because SDP ≠ GEE preprocessing.
    """
    return F.mse_loss(student_emb, teacher_emb)


def combined_distillation_loss(student_emb: torch.Tensor,
                                teacher_emb: torch.Tensor,
                                cosine_weight: float = 1.0,
                                mse_weight: float = 0.5) -> torch.Tensor:
    """Weighted combination of cosine and MSE distillation losses."""
    l_cos = cosine_distillation_loss(student_emb, teacher_emb)
    l_mse = mse_distillation_loss(student_emb, teacher_emb)
    return cosine_weight * l_cos + mse_weight * l_mse


def embedding_stats(student_emb: torch.Tensor,
                    teacher_emb: torch.Tensor) -> dict:
    """
    Compute diagnostic statistics for a batch of teacher/student embeddings.
    Useful for monitoring training health.

    Returns dict with:
        cosine_sim_mean   mean cosine similarity (target: → 1.0 over training)
        cosine_sim_std    std across batch
        mse               MSE between embeddings
        student_norm_mean mean L2 norm of student embeddings
        teacher_norm_mean mean L2 norm of teacher embeddings
    """
    with torch.no_grad():
        cos_sim = F.cosine_similarity(student_emb, teacher_emb.detach(), dim=-1)
        mse     = F.mse_loss(student_emb, teacher_emb.detach())
        s_norm  = torch.linalg.norm(student_emb, dim=-1).mean()
        t_norm  = torch.linalg.norm(teacher_emb.detach(), dim=-1).mean()
    return {
        "cosine_sim_mean":   float(cos_sim.mean()),
        "cosine_sim_std":    float(cos_sim.std()),
        "mse":               float(mse),
        "student_norm_mean": float(s_norm),
        "teacher_norm_mean": float(t_norm),
    }
