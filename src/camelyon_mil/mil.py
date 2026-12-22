"""Gated attention MIL, mean pooling, the five arms and the in-memory feature bags (SAP §6.1-6.2, §7.7).

The network is CLAM's "small" ABMIL without the instance loss. Its last layer is linear, so the slide logit splits
exactly into per-tile contributions that sum to it (§7.7): each tile carries its attention share of the bias.
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from . import manifest, store
from .config import ATTN_DIM, DROPOUT, HIDDEN_DIM, Paths
from .features import feature_files


@dataclass(frozen=True)
class Arm:
    name: str
    train_features: tuple[str, ...]   # the versions are raw first, then each of the 4 hed views
    infer_feature: str
    pooling: str                      # "attention" | "mean"
    in_dim: int = 1024


ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("M", ("phikon_raw", "phikon_hed"), "phikon_raw", "attention"),
    Arm("A-raw", ("phikon_raw",), "phikon_raw", "attention"),
    Arm("A-mac", ("phikon_macenko",), "phikon_macenko", "attention"),
    Arm("B-mean", ("phikon_raw", "phikon_hed"), "phikon_raw", "mean"),
    Arm("B-r50", ("resnet50_raw",), "resnet50_raw", "attention"),
)}


class ABMIL(nn.Module):
    def __init__(self, in_dim: int = 1024, pooling: str = "attention", hidden: int = HIDDEN_DIM,
                 attn: int = ATTN_DIM, dropout: float = DROPOUT):
        super().__init__()
        if pooling not in ("attention", "mean"):
            raise ValueError(f"pooling must be 'attention' or 'mean', not {pooling!r}")
        self.pooling = pooling
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention_a = nn.Sequential(nn.Linear(hidden, attn), nn.Tanh(), nn.Dropout(dropout))
        self.attention_b = nn.Sequential(nn.Linear(hidden, attn), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_c = nn.Linear(attn, 1)
        self.classifier = nn.Linear(hidden, 1)
        for m in self.modules():                       # CLAM's initialize_weights
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _embed(self, h: Tensor) -> tuple[Tensor, Tensor]:
        x = self.fc(h.float())
        n = x.shape[0]
        if self.pooling == "mean":
            w = torch.full((n,), 1.0 / n, dtype=x.dtype, device=x.device)
        else:
            a = self.attention_c(self.attention_a(x) * self.attention_b(x)).squeeze(-1)
            w = torch.softmax(a, dim=0)
        return x, w

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """h (n, in_dim) → (logit (), weights (n,))."""
        x, w = self._embed(h)
        logit = (self.classifier.weight @ (w @ x)).squeeze() + self.classifier.bias.squeeze()
        return logit, w

    def contributions(self, h: Tensor) -> Tensor:
        """(n,) per-tile shares of the logit; they sum to it (eval mode), since the weights sum to 1."""
        x, w = self._embed(h)
        return w * (x @ self.classifier.weight.T).squeeze(-1) + w * self.classifier.bias


@contextlib.contextmanager
def _eval_mode(models: list[ABMIL]):
    """Eval mode for the block; each model's earlier train/eval flag is restored after it."""
    was = [m.training for m in models]
    try:
        for m in models:
            m.eval()
        yield
    finally:
        for m, t in zip(models, was, strict=True):
            m.train(t)


@torch.no_grad()
def ensemble_logit(models: list[ABMIL], h: Tensor) -> Tensor:
    h = h.float()
    with _eval_mode(models):
        return torch.stack([m(h)[0] for m in models]).mean(0)


@torch.no_grad()
def ensemble_contributions(models: list[ABMIL], h: Tensor) -> Tensor:
    h = h.float()
    with _eval_mode(models):
        return torch.stack([m.contributions(h) for m in models]).mean(0)


class Bags:
    """Feature bags in memory as float16 CPU tensors: slide_id → tensor, per feature name."""

    def __init__(self, data: dict[str, dict[str, Tensor]]):
        self._data = data

    @classmethod
    def load(cls, paths: Paths, dataset: str, ids: list[str], features: Iterable[str]) -> Bags:
        files = feature_files(paths, dataset, ids)
        data: dict[str, dict[str, Tensor]] = {}
        for name in features:
            data[name] = {sid: torch.from_numpy(store.read_features(p, name)) for sid, p in files.items()}
        return cls(data)

    def get(self, feature: str, slide_id: str) -> Tensor:
        """(n, d); phikon_hed → (4, n, d)."""
        return self._data[feature][slide_id]

    def versions(self, arm: Arm, slide_id: str) -> int:
        return 1 + (4 if len(arm.train_features) > 1 else 0)

    def train_version(self, arm: Arm, slide_id: str, v: int) -> Tensor:
        """v = 0 the raw (first) feature, 1..4 the hed views."""
        if not 0 <= v < self.versions(arm, slide_id):
            raise IndexError(f"arm {arm.name} has {self.versions(arm, slide_id)} versions, not {v}")
        if v == 0:
            return self.get(arm.train_features[0], slide_id)
        return self.get(arm.train_features[1], slide_id)[v - 1]

    def infer(self, arm: Arm, slide_id: str) -> Tensor:
        return self.get(arm.infer_feature, slide_id)

    def drop(self, feature: str) -> None:
        self._data.pop(feature, None)


def _c16_train(paths: Paths) -> list[manifest.SlideRecord]:
    return [r for r in manifest.read_records(paths.manifest) if r.dataset == "c16" and r.subset == "train"]


def c16_train_labels(paths: Paths) -> dict[str, int]:
    """negative → 0, micro and macro → 1."""
    out = {}
    for r in _c16_train(paths):
        if r.label not in ("negative", "micro", "macro"):
            raise ValueError(f"a CAMELYON16 training slide has the label {r.label!r}")
        out[r.slide_id] = int(r.label != "negative")
    return out


def c16_train_centres(paths: Paths) -> dict[str, int]:
    return {r.slide_id: r.center for r in _c16_train(paths)}
