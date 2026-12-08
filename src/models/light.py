"""Lighter clip classifiers for the webcam branch, behind one interface.

Every model takes (B, T, 3, H, W) normalised frames and returns
(logits, None), like the CNN-LSTM models, so src.infer runs them unchanged.

  r2plus1d_18       torchvision, Kinetics-400 weights. Pre-trained at 112 px;
                    at 112 instead of the deployed 224 a window costs ~4x less.
  x3d_m             PyTorchVideo X3D-M (16 frames, 224 px; the head's pooling
                    is fixed to that size).
  movinet_a0        MoViNet-A0 (Atze00/MoViNet-pytorch), 172 px, any length.
  tsm_mobilenet_v2  ImageNet MobileNetV2 with a temporal shift in every
                    residual block (the TSM paper's online model), 8 frames.

The r2plus1d_18 and x3d_m wrappers keep the layout of the checkpoints already
in checkpoints/ (backbone.fc.1, backbone.blocks.5.proj.1), so those load too.
"""

from __future__ import annotations

import torch
from torch import nn

# arch -> (frames, size) used when a run does not say otherwise.
DEFAULTS = {
    "r2plus1d_18": (16, 112),
    "x3d_m": (16, 224),
    "movinet_a0": (16, 172),
    "tsm_mobilenet_v2": (8, 224),
}
# PyTorchVideo X3D model cards normalise with 0.45/0.225; the rest use ImageNet.
X3D_NORM = ((0.45, 0.45, 0.45), (0.225, 0.225, 0.225))


class R2Plus1D(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.5):
        super().__init__()
        from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

        self.backbone = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 2))

    def forward(self, frames):
        return self.backbone(frames.permute(0, 2, 1, 3, 4).contiguous()), None


class X3DM(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.5):
        super().__init__()
        from pytorchvideo.models.hub import x3d_m

        self.backbone = x3d_m(pretrained=pretrained)
        self.backbone.blocks[5].proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(2048, 2))

    def forward(self, frames):
        head = self.backbone.blocks[5]
        # The stock head ends in softmax. Train on logits; inference keeps the
        # softmax, which src.infer._as_probs recognises.
        saved = head.activation
        if self.training:
            head.activation = None
        try:
            return self.backbone(frames.permute(0, 2, 1, 3, 4).contiguous()), None
        finally:
            head.activation = saved


class MoViNetA0(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.2):
        super().__init__()
        from movinets import MoViNet
        from movinets.config import _C

        self.backbone = MoViNet(_C.MODEL.MoViNetA0, causal=False, pretrained=pretrained)
        self.backbone.classifier[2] = nn.Dropout(dropout)
        self.backbone.classifier[3] = nn.Identity()
        self.fc = nn.Linear(2048, 2)

    def forward(self, frames):
        feats = self.backbone(frames.permute(0, 2, 1, 3, 4).contiguous())
        return self.fc(feats.flatten(1)), None


class _Shift(nn.Module):
    """Shift 1/8 of the channels one frame back and 1/8 one frame forward."""

    def __init__(self, net: nn.Module, segments: int, division: int = 8):
        super().__init__()
        self.net, self.segments, self.division = net, segments, division

    def forward(self, x):
        nt, c, h, w = x.shape
        x = x.view(nt // self.segments, self.segments, c, h, w)
        fold = c // self.division
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]
        out[:, 1:, fold:2 * fold] = x[:, :-1, fold:2 * fold]
        out[:, :, 2 * fold:] = x[:, :, 2 * fold:]
        return self.net(out.view(nt, c, h, w))


class TSMMobileNetV2(nn.Module):
    def __init__(self, pretrained: bool = False, dropout: float = 0.5, segments: int = 8):
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
        from torchvision.models.mobilenetv2 import InvertedResidual

        self.segments = segments
        net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        for block in net.features:
            if isinstance(block, InvertedResidual) and block.use_res_connect:
                block.conv[0] = _Shift(block.conv[0], segments)  # residual shift, as in TSM
        net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280, 2))
        self.net = net

    def forward(self, frames):
        b, t = frames.shape[:2]
        if t != self.segments:
            raise ValueError(f"TSM expects {self.segments} frames per clip, got {t}")
        logits = self.net(frames.flatten(0, 1))
        return logits.view(b, t, 2).mean(dim=1), None


def build(arch: str, pretrained: bool = False, frames: int | None = None, dropout: float | None = None) -> nn.Module:
    kw = {} if dropout is None else {"dropout": dropout}
    if arch == "r2plus1d_18":
        return R2Plus1D(pretrained, **kw)
    if arch == "x3d_m":
        return X3DM(pretrained, **kw)
    if arch == "movinet_a0":
        return MoViNetA0(pretrained, **kw)
    if arch == "tsm_mobilenet_v2":
        return TSMMobileNetV2(pretrained, segments=frames or DEFAULTS[arch][0], **kw)
    raise ValueError(f"unknown arch {arch!r}; choose from {sorted(DEFAULTS)}")
