"""Compute candidate BCE and protect correct visual decisions during weather training.

The additional terms penalize increases in loss for fog and background pixels
that the visual stage already classified correctly inside the candidate mask.
"""
from torch.nn import functional as F


def retention_loss(detail, labels, stage="weather"):
    """labels 为 [B,H,W]，0 背景、1 雾、255 忽略。返回 None 表示跳过更新。"""
    if stage not in ("visual", "weather"):
        raise ValueError("Unknown stage")
    mask = detail["candidate"][:, 0] & (labels != 255)
    if not mask.any():
        return None
    k = detail["retention_logit"][:, 0][mask]
    y = labels[mask]
    if ((y != 0) & (y != 1)).any():
        raise ValueError("Expected binary labels or 255")
    bce = F.binary_cross_entropy_with_logits(k, y.float())
    if stage == "visual":
        return bce
    active = mask.flatten(1).any(1) & (detail["effective_score"][:, 0] != 0)
    if not active.any():
        return None

    # 各自按保护集合内的像素数平均，只惩罚相对冻结视觉分支增加的损失。
    v = detail["visual_logit"][:, 0].detach()[mask]
    tp = (v > 0) & (y == 1)
    tn = (v <= 0) & (y == 0)
    protect_tp = protect_tn = k.sum() * 0.0
    if tp.any():
        protect_tp = F.relu(F.softplus(-k[tp]) - F.softplus(-v[tp])).mean()
    if tn.any():
        protect_tn = F.relu(F.softplus(k[tn]) - F.softplus(v[tn])).mean()
    return bce + 0.1 * protect_tp + 0.1 * protect_tn
