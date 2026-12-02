"""
Edge-friendly Raw-IMU 1D-CNN (HARNet-1D) with GroupNorm for non-IID Federated Learning,
plus exact programmatic parameter & serialization size accounting.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class HARNet1D(nn.Module):
    """
    Lightweight 1D-CNN operating directly on raw 9-channel, 128-sample (2.56s @ 50Hz)
    smartphone IMU windows.

    Uses GroupNorm instead of BatchNorm to prevent running-statistic drift across
    heterogeneous non-IID federated clients.

    Layer breakdown (in_channels=9, num_classes=6):
      - conv1: Conv1d(9 -> 32, k=5, pad=2, bias=False) + GroupNorm(8, 32)
      - conv2: Conv1d(32 -> 64, k=5, pad=2, bias=False) + GroupNorm(8, 64)
      - conv3: Conv1d(64 -> 96, k=3, pad=1, bias=False) + GroupNorm(8, 96)
      - head:  Linear(96 -> 64) + ReLU + Dropout + Linear(64 -> 6)
    """

    def __init__(
        self,
        in_channels: int = 9,
        num_classes: int = 6,
        dropout: float = 0.3,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.body = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(num_groups, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 128 -> 64

            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(num_groups, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # 64 -> 32

            nn.Conv1d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, 96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),               # 32 -> 1
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return 96-dimensional pooled representation for temporal similarity / analysis."""
        return self.body(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input shape: [B, C=9, T=128]. Output logits: [B, num_classes]."""
        feats = self.body(x)
        return self.head(feats)

    def body_state_keys(self) -> List[str]:
        """Keys belonging to the shared feature extractor (used by FedPer)."""
        return [k for k in self.state_dict().keys() if k.startswith("body.")]

    def head_state_keys(self) -> List[str]:
        """Keys belonging to the personalized classifier head (used by FedPer)."""
        return [k for k in self.state_dict().keys() if k.startswith("head.")]


@dataclass
class LayerSummary:
    name: str
    layer_type: str
    shape: List[int]
    trainable_params: int
    non_trainable_params: int
    fp32_bytes: int


@dataclass
class ModelSummary:
    model_name: str
    input_shape: List[int]
    total_params: int
    trainable_params: int
    non_trainable_params: int
    fp32_bytes: int
    fp32_kb: float
    torch_state_dict_bytes: int
    torchscript_bytes: int
    layers: List[Dict]

    def to_dict(self) -> Dict:
        return asdict(self)


def summarize_model(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 9, 128),
) -> ModelSummary:
    """
    Compute exact, programmatically verified layer-by-layer parameter counts,
    raw FP32 tensor size, state_dict serialized bytes, and TorchScript file size.
    """
    layers_info: List[Dict] = []
    total_trainable = 0
    total_non_trainable = 0

    for name, param in model.named_parameters():
        n = param.numel()
        if param.requires_grad:
            total_trainable += n
            tr, ntr = n, 0
        else:
            total_non_trainable += n
            tr, ntr = 0, n
        layers_info.append(
            asdict(
                LayerSummary(
                    name=name,
                    layer_type="Parameter",
                    shape=list(param.shape),
                    trainable_params=tr,
                    non_trainable_params=ntr,
                    fp32_bytes=n * 4,
                )
            )
        )

    for name, buf in model.named_buffers():
        n = buf.numel()
        total_non_trainable += n
        layers_info.append(
            asdict(
                LayerSummary(
                    name=name,
                    layer_type="Buffer",
                    shape=list(buf.shape),
                    trainable_params=0,
                    non_trainable_params=n,
                    fp32_bytes=n * buf.element_size(),
                )
            )
        )

    total_params = total_trainable + total_non_trainable
    fp32_bytes = total_trainable * 4

    # Measure exact torch.save(state_dict) size
    buf_sd = io.BytesIO()
    torch.save(model.state_dict(), buf_sd)
    sd_bytes = buf_sd.tell()

    # Measure exact TorchScript serialized size (suppress PyTorch 2.6+ deprecation chatter;
    # TorchScript remains required by PyTorch Mobile Lite on Android)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(*input_shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scripted = torch.jit.trace(model_cpu, dummy)
        buf_ts = io.BytesIO()
        torch.jit.save(scripted, buf_ts)
    ts_bytes = buf_ts.tell()

    return ModelSummary(
        model_name=model.__class__.__name__,
        input_shape=list(input_shape),
        total_params=total_params,
        trainable_params=total_trainable,
        non_trainable_params=total_non_trainable,
        fp32_bytes=fp32_bytes,
        fp32_kb=round(fp32_bytes / 1024.0, 2),
        torch_state_dict_bytes=sd_bytes,
        torchscript_bytes=ts_bytes,
        layers=layers_info,
    )
