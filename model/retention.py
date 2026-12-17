"""在冻结 RGB 原判雾区域内计算视觉保留分数和有符号气象响应。"""
import torch
from torch import nn
from torch.nn import functional as F

from .haar import HaarWaveletDepthwise


class CandidateFogRetentionHead(nn.Module):
    """视觉阶段学习 v，气象阶段仅学习 h，最终保留分数为 v + s * h。"""

    def __init__(self):
        super().__init__()
        self.visual_channels = 3
        self.visual_projection = nn.Conv2d(4, 32, 1)
        self.context = HaarWaveletDepthwise(32, levels=2)
        self.visual_head = nn.Conv2d(32, 1, 1)
        self.response_head = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.visual_head.weight)
        nn.init.zeros_(self.visual_head.bias)
        nn.init.normal_(self.response_head.weight, std=1e-3)
        nn.init.zeros_(self.response_head.bias)
        self.set_stage("weather")

    def set_stage(self, stage):
        """切换阶段时保留已经学习的参数，清空旧梯度。"""
        if stage not in ("visual", "weather"):
            raise ValueError("stage must be visual or weather")
        self.stage = stage
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("response_head.") == (stage == "weather"))
            parameter.grad = None
        return self

    def forward(self, rgb_logits, visual_features, global_score=None, *,
                global_score_observed=None, output_size=None, return_details=False):
        """输入为二类 logits、缩小后的 RGB、可选的每图标量分数和有效标志。"""
        batch = rgb_logits.shape[0]
        if rgb_logits.ndim != 4 or rgb_logits.shape[1] != 2:
            raise ValueError("RGB logits须为[B,2,H,W]。")
        if (visual_features.ndim != 4
                or visual_features.shape[:2] != (batch, self.visual_channels)):
            raise ValueError("视觉特征须为[B,visual_channels,H,W]。")
        size = rgb_logits.shape[-2:] if output_size is None else output_size
        base = F.interpolate(rgb_logits, size=size, mode="bilinear", align_corners=False)
        margin = base[:, 1:2] - base[:, :1]
        candidate = margin > 0
        score = margin.new_zeros((batch, 1))
        observed = torch.zeros((batch, 1), dtype=torch.bool, device=margin.device)
        if global_score is not None:
            if global_score.shape != (batch, 1):
                raise ValueError("整图score须为[B,1]。")
            score = global_score.detach().to(device=margin.device, dtype=margin.dtype)
            observed = torch.isfinite(score)
            if global_score_observed is not None:
                if global_score_observed.shape != (batch, 1):
                    raise ValueError("整图score观测标志须为[B,1]。")
                observed = observed & global_score_observed.to(device=margin.device, dtype=torch.bool)
            score = torch.where(observed, score, torch.zeros_like(score))
        local_margin = F.interpolate(
            rgb_logits[:, 1:2] - rgb_logits[:, :1], size=visual_features.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        hidden = F.gelu(self.visual_projection(torch.cat((visual_features, local_margin), dim=1)))
        hidden = F.gelu(self.context(hidden))
        visual_residual = F.interpolate(self.visual_head(hidden), size=size,
                                        mode="bilinear", align_corners=False)
        visual_logit = margin + visual_residual
        response_raw = torch.zeros_like(margin)
        response = torch.zeros_like(margin)
        if self.stage == "weather":
            response_raw = F.interpolate(self.response_head(hidden), size=size,
                                         mode="bilinear", align_corners=False)
            response = response_raw.tanh()
        retention = visual_logit + score[:, :, None, None] * response
        delta = retention - margin
        half = (delta / 2.0).to(base.dtype)
        corrected = torch.cat((base[:, :1] - half, base[:, 1:2] + half), dim=1)
        output = torch.where(candidate, corrected, base)
        if not return_details:
            return output
        return output, {
            "candidate": candidate,
            "retention_logit": torch.where(candidate, retention, margin.detach()),
            "visual_logit": visual_logit, "visual_residual": visual_residual,
            "response_raw": response_raw, "local_response": response,
            "effective_score": score, "global_score_observed": observed,
            "actual_delta": torch.where(candidate, delta, torch.zeros_like(delta)),
        }
