"""Combine a frozen SegFormer-B0 with the two-level Haar candidate retention head.

The backbone produces fog logits and stays in evaluation mode during both
training stages. The head adjusts logits inside the original fog candidates.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .retention import CandidateFogRetentionHead


def segformer_b0():
    """构造随机初始化的二分类 B0，仅用于搭建网络，无下载操作。"""
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config = SegformerConfig(
        num_labels=2, num_channels=3, hidden_sizes=[32, 64, 160, 256],
        depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1], mlp_ratios=[4, 4, 4, 4],
        decoder_hidden_size=256,
    )
    return SegformerForSemanticSegmentation(config)


class WeatherGuidedFogRetention(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = CandidateFogRetentionHead()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, pixel_values, score=None, *, observed=None, return_details=False):
        """输入已归一化的 RGB，返回与输入同尺寸的背景、雾两通道 logits。"""
        with torch.no_grad():
            logits = self.backbone(pixel_values=pixel_values).logits.float()
            rgb = F.interpolate(pixel_values.float(), size=logits.shape[-2:],
                                mode="bilinear", align_corners=False)
        return self.head(logits, rgb, score, global_score_observed=observed,
                         output_size=pixel_values.shape[-2:], return_details=return_details)
