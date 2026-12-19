"""Frozen tile encoders. Both return one 1024-dimensional vector per 224 px tile."""
from __future__ import annotations

from typing import Protocol

import torch

from .config import PHIKON_REPO, PHIKON_REVISION

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(Protocol):
    name: str
    dim: int

    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor: ...


def pick_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def imagenet_normalise(x_uint8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=dtype, device=x_uint8.device).view(1, 3, 1, 1)
    return (x_uint8.to(dtype) / 255 - mean) / std


class PhikonV2:
    """Owkin Phikon-v2 (ViT-L/16, DINOv2), CLS token. Pinned revision; non-commercial licence."""
    name = "phikon"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype = torch.float16,
                 revision: str = PHIKON_REVISION):
        from transformers import AutoModel

        self.device = device or pick_device()
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(PHIKON_REPO, revision=revision).eval().to(self.device, dtype)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision   # the commit actually loaded

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        x = imagenet_normalise(x_uint8.to(self.device), self.dtype)
        return self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu()


class ResNet50Trunc:
    """ImageNet ResNet-50 cut after layer3 and average-pooled: the CLAM baseline encoder."""
    name = "resnet50"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype = torch.float16):
        from torchvision.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.device = device or pick_device()
        self.dtype = dtype
        self.net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3,
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.net = self.net.eval().to(self.device, dtype)

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return self.net(imagenet_normalise(x_uint8.to(self.device), self.dtype)).float().cpu()
