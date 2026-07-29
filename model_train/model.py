"""WeSpeaker-aligned ECAPA-TDNN_GLOB encoder (channels=400) + AAM-Softmax head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pooling_layers import ASTP

# WeSpeaker MFA output width is fixed at 512*3 regardless of channel width.
MFA_OUT_CHANNELS = 1536


class Conv1dReluBn(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int = 0, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.relu(self.conv(x)))


class Res2Conv1dReluBn(nn.Module):
    """WeSpeaker Res2Conv1dReluBn: last scale split is passed through without conv."""

    def __init__(self, channels: int, kernel_size: int, padding: int, dilation: int, scale: int = 8):
        super().__init__()
        if channels % scale != 0:
            raise ValueError(f"channels ({channels}) must be divisible by scale ({scale}).")
        self.scale = scale
        self.nums = scale if scale == 1 else scale - 1
        width = channels // scale
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size, padding=padding, dilation=dilation) for _ in range(self.nums)
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(self.nums))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        splits = torch.split(x, x.size(1) // self.scale, dim=1)
        outputs = []
        previous = splits[0]
        for index, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            if index >= 1:
                previous = previous + splits[index]
            previous = bn(F.relu(conv(previous)))
            outputs.append(previous)
        if self.scale != 1:
            outputs.append(splits[self.nums])
        return torch.cat(outputs, dim=1)


class SEConnect(nn.Module):
    """WeSpeaker SE_Connect (Linear squeeze-excitation)."""

    def __init__(self, channels: int, se_bottleneck_dim: int = 128):
        super().__init__()
        self.linear1 = nn.Linear(channels, se_bottleneck_dim)
        self.linear2 = nn.Linear(se_bottleneck_dim, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=2)
        scale = F.relu(self.linear1(scale))
        scale = torch.sigmoid(self.linear2(scale))
        return x * scale.unsqueeze(2)


class SERes2Block(nn.Module):
    def __init__(self, channels: int, kernel_size: int, padding: int, dilation: int, scale: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            Conv1dReluBn(channels, channels, kernel_size=1),
            Res2Conv1dReluBn(channels, kernel_size, padding, dilation, scale=scale),
            Conv1dReluBn(channels, channels, kernel_size=1),
            SEConnect(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ECAPA_TDNN(nn.Module):
    """ECAPA_TDNN_GLOB layout with configurable channel width (default 400)."""

    def __init__(
        self,
        channels: int = 400,
        embedding_dim: int = 192,
        feat_dim: int = 80,
        attention_channels: int = 128,
        res2net_scale: int = 8,
        global_context_att: bool = True,
        mfa_out_channels: int = MFA_OUT_CHANNELS,
    ):
        super().__init__()
        self.channels = channels
        self.embedding_dim = embedding_dim
        self.layer1 = Conv1dReluBn(feat_dim, channels, kernel_size=5, padding=2)
        self.layer2 = SERes2Block(channels, kernel_size=3, padding=2, dilation=2, scale=res2net_scale)
        self.layer3 = SERes2Block(channels, kernel_size=3, padding=3, dilation=3, scale=res2net_scale)
        self.layer4 = SERes2Block(channels, kernel_size=3, padding=4, dilation=4, scale=res2net_scale)
        self.mfa = nn.Conv1d(channels * 3, mfa_out_channels, kernel_size=1)
        self.pool = ASTP(
            in_dim=mfa_out_channels,
            bottleneck_dim=attention_channels,
            global_context_att=global_context_att,
        )
        self.pool_out_dim = self.pool.get_out_dim()
        self.bn = nn.BatchNorm1d(self.pool_out_dim)
        self.linear = nn.Linear(self.pool_out_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(1) != 80:
            raise ValueError(f"Expected [batch, 80, time] fbank input, received {tuple(x.shape)}.")
        x = self.layer1(x)
        out2 = self.layer2(x)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        x = F.relu(self.mfa(torch.cat((out2, out3, out4), dim=1)))
        x = self.bn(self.pool(x))
        return self.linear(x)


class AAMSoftmax(nn.Module):
    """Additive Angular Margin (ArcFace) classification head."""

    def __init__(self, embedding_dim: int = 192, num_classes: int = 1, scale: float = 32.0, margin: float = 0.2):
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_normal_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

    def set_margin(self, margin: float) -> None:
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings, dim=1), F.normalize(self.weight, dim=1))
        eps = torch.finfo(cosine.dtype).eps
        clamped = cosine.clamp(min=-1.0 + eps, max=1.0 - eps)
        sine = torch.sqrt((1.0 - clamped.square()).clamp_min(eps))
        phi = clamped * self.cos_m - sine * self.sin_m
        one_hot = F.one_hot(labels.long(), num_classes=self.weight.size(0)).to(dtype=cosine.dtype)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale


class SpeakerVerificationModel(nn.Module):
    def __init__(self, num_classes: int, **backbone_kwargs):
        super().__init__()
        self.backbone = ECAPA_TDNN(**backbone_kwargs)
        self.aam_softmax = AAMSoftmax(
            embedding_dim=self.backbone.embedding_dim,
            num_classes=num_classes,
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None):
        embedding = self.backbone(x)
        if labels is None:
            return embedding
        return embedding, self.aam_softmax(embedding, labels)
