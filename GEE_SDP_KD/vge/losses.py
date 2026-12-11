"""
losses.py — Training and distillation loss functions for VGE-2.

SOURCE: Copied from agri_embed_finetune/agri_embed/losses.py

For the KD pipeline the most important function is:
    cosine_distillation_loss  — the primary KD objective (also called anchor_loss)

All other losses are included for completeness / future use.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .constants import NUM_BANDS


# ===========================================================================
# KD / distillation losses
# ===========================================================================

def cosine_distillation_loss(student_emb: torch.Tensor,
                              teacher_emb: torch.Tensor) -> torch.Tensor:
    """
    Primary Knowledge Distillation loss.

    Minimises the cosine distance between student and teacher embeddings.
    Range: [0, 2]. Perfect alignment = 0.

    The teacher embedding is detached so gradients flow only through the student.

    Args:
        student_emb  (B, D)  student model output (trainable)
        teacher_emb  (B, D)  teacher model output (must be detached / no_grad)

    Returns:
        scalar loss
    """
    return (1 - F.cosine_similarity(student_emb, teacher_emb.detach(), dim=-1)).mean()


def mse_distillation_loss(student_emb: torch.Tensor,
                           teacher_emb: torch.Tensor) -> torch.Tensor:
    """
    MSE-based Knowledge Distillation loss.

    Directly minimises L2 distance between student and teacher embeddings.
    If both models are initialized identically and receive identical inputs,
    this loss will be 0 at step 0.  Prefer cosine_distillation_loss unless
    you have a reason to use MSE.

    Args:
        student_emb  (B, D)  student model output (trainable)
        teacher_emb  (B, D)  teacher model output (detached)

    Returns:
        scalar loss
    """
    return F.mse_loss(student_emb, teacher_emb.detach())


def combined_distillation_loss(student_emb: torch.Tensor,
                                teacher_emb: torch.Tensor,
                                cosine_weight: float = 1.0,
                                mse_weight: float = 0.5) -> torch.Tensor:
    """
    Combined cosine + MSE distillation loss.

    Args:
        student_emb    (B, D)
        teacher_emb    (B, D)
        cosine_weight  weight for cosine similarity loss
        mse_weight     weight for MSE loss

    Returns:
        weighted sum of cosine and MSE losses
    """
    l_cos = cosine_distillation_loss(student_emb, teacher_emb)
    l_mse = mse_distillation_loss(student_emb, teacher_emb)
    return cosine_weight * l_cos + mse_weight * l_mse


# Alias used in the original codebase (train_ssl.py calls this 'anchor_loss')
anchor_loss = cosine_distillation_loss


# ===========================================================================
# Pretraining losses (included for reference — not used in the KD pipeline)
# ===========================================================================

def reconstruction_loss(pred, target, mae_mask, dw_logits, target_dw, dw_mae, dw_weight=0.5):
    """MAE reconstruction loss: MSE on bands + cross-entropy on Dynamic World."""
    m    = mae_mask.float()
    diff = (pred - torch.nan_to_num(target)) ** 2
    eo   = (diff * m).sum() / m.sum().clamp_min(1.0)
    if dw_mae.any():
        dw = F.cross_entropy(dw_logits[dw_mae], target_dw[dw_mae])
    else:
        dw = pred.sum() * 0
    return eo + dw_weight * dw, {"rec_eo": eo.detach(), "rec_dw": dw.detach()}


def context_loss(pred, target):
    """Temporal context prediction: cosine distance between window and full-year embeddings."""
    return (2 - 2 * F.cosine_similarity(pred, target.detach(), dim=-1)).mean()


def pheno_loss(pred, target):
    """Monthly NDVI curve prediction loss (Smooth L1, observed months only)."""
    ok = torch.isfinite(target)
    if not ok.any():
        return pred.sum() * 0
    return F.smooth_l1_loss(pred[ok], target[ok])


def supervised_loss(logits: Dict[str, torch.Tensor],
                    labels: Dict[str, torch.Tensor],
                    weights: Optional[Dict[str, torch.Tensor]] = None,
                    smoothing: float = 0.05):
    """Per-task cross-entropy with label smoothing. Ignores label = -1."""
    total, parts = 0.0, {}
    for k, lg in logits.items():
        y = labels[k]
        if (y >= 0).sum() == 0:
            continue
        w = weights.get(k) if weights else None
        l = F.cross_entropy(lg, y, weight=w, ignore_index=-1, label_smoothing=smoothing)
        total = total + l
        parts["sup_" + k] = l.detach()
    return total, parts
