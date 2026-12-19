"""Frozen tile encoders. Both take uint8 tiles of shape (B, 3, 224, 224) and return one 1024-dimensional
float32 vector per tile. The models run in fp16 on MPS and in fp32 on CPU unless a dtype is given."""
from __future__ import annotations

from typing import Protocol

import torch

from .config import PHIKON_REPO, PHIKON_REVISION, TILE_PX

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(Protocol):
    name: str
    dim: int

    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor: ...


def pick_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """fp16 on MPS, where it is the point of the GPU; fp32 on CPU, where fp16 is slow and partly unsupported."""
    return torch.float16 if device.type == "mps" else torch.float32


def check_input(x: torch.Tensor) -> None:
    if x.dtype != torch.uint8 or x.ndim != 4 or tuple(x.shape[1:]) != (3, TILE_PX, TILE_PX):
        raise ValueError(f"the encoders take uint8 tiles of shape (B, 3, {TILE_PX}, {TILE_PX}), "
                         f"got {x.dtype} {tuple(x.shape)}")


def imagenet_normalise(x_uint8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(x / 255 - mean) / std, computed in fp32 and cast to dtype once at the end."""
    if x_uint8.dtype != torch.uint8:
        raise ValueError(f"imagenet_normalise takes uint8, got {x_uint8.dtype}")
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=x_uint8.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=x_uint8.device).view(1, 3, 1, 1)
    return ((x_uint8.float() / 255 - mean) / std).to(dtype)


class PhikonV2:
    """Owkin Phikon-v2 (ViT-L/16, DINOv2), CLS token. Pinned revision; non-commercial licence."""
    name = "phikon"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype | None = None,
                 revision: str = PHIKON_REVISION):
        from transformers import AutoModel

        self.device = device or pick_device()
        self.dtype = dtype if dtype is not None else default_dtype(self.device)
        self.model = AutoModel.from_pretrained(PHIKON_REPO, revision=revision).eval().to(self.device, self.dtype)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision   # the commit actually loaded

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        check_input(x_uint8)
        x = imagenet_normalise(x_uint8.to(self.device), self.dtype)
        return self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu()


class ResNet50Trunc:
    """ImageNet ResNet-50 cut after layer3 and average-pooled: the CLAM baseline encoder."""
    name = "resnet50"
    dim = 1024

    def __init__(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        from torchvision.models import ResNet50_Weights, resnet50

        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.device = device or pick_device()
        self.dtype = dtype if dtype is not None else default_dtype(self.device)
        self.net = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3,
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        self.net = self.net.eval().to(self.device, self.dtype)

    @torch.inference_mode()
    def __call__(self, x_uint8: torch.Tensor) -> torch.Tensor:
        check_input(x_uint8)
        return self.net(imagenet_normalise(x_uint8.to(self.device), self.dtype)).float().cpu()
