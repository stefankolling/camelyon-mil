"""Model M of "Slide-level detection of lymph-node metastases" (CAMELYON16/17): a standalone inference file.

It needs only torch, safetensors, numpy and the standard library. It is copied into the model folder by `cm package`
and never imports the camelyon_mil package.

    from inference import load_model_m, score, triage
    import json, numpy as np

    models = load_model_m("path/to/model-m")                  # five fold models, eval mode
    features = np.load("slide_features.npy")                  # (n_tiles, 1024), Phikon-v2 CLS features
    prob, contributions = score(models, features)             # prob: float; contributions: (n_tiles,)
    prob, contributions, logit = score(models, features, return_logit=True)   # also the mean fold logit
    prob_recal = recalibrate(logit, config)                   # optional: sigmoid(a + b * logit), its own thresholds
    flagged = triage(prob, json.load(open("path/to/model-m/config.json")))

Computing the features is your job: one 1,024-d Phikon-v2 CLS vector (owkin/phikon-v2, the revision in config.json,
which needs the licence accepted on Hugging Face) for every 224 px tile cut at 0.5 um/px (112 um) from tissue
(at least 25 % tissue in the tile, tissue mask as in config.json). The repo's extraction code is
src/camelyon_mil/extract.py (tiling, tissue mask) and src/camelyon_mil/encoders.py (the encoder).

The contributions are the mean over the folds of w_i * (c . h_i + b): a tile's attention weight times the output
weights applied to its hidden vector plus the output bias, so each tile carries its attention share of the bias. They
sum to the mean fold logit, and a positive value pushes towards tumour. The probability is the sigmoid of the mean
fold logit, in float64.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


class GatedABMIL(nn.Module):
    """Gated attention MIL (Ilse et al. 2018; CLAM's small sizes). Parameter names match the training code."""

    def __init__(self, in_dim: int = 1024, hidden: int = 512, attn: int = 256, dropout: float = 0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention_a = nn.Sequential(nn.Linear(hidden, attn), nn.Tanh(), nn.Dropout(dropout))
        self.attention_b = nn.Sequential(nn.Linear(hidden, attn), nn.Sigmoid(), nn.Dropout(dropout))
        self.attention_c = nn.Linear(attn, 1)
        self.classifier = nn.Linear(hidden, 1)

    def _embed(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.fc(h.float())
        a = self.attention_c(self.attention_a(x) * self.attention_b(x)).squeeze(-1)
        return x, torch.softmax(a, dim=0)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h (n, in_dim) -> (slide logit (), attention weights (n,))."""
        x, w = self._embed(h)
        return (self.classifier.weight @ (w @ x)).squeeze() + self.classifier.bias.squeeze(), w

    def contributions(self, h: torch.Tensor) -> torch.Tensor:
        """(n,) shares of the logit that sum to it: each tile carries its attention share of the bias."""
        x, w = self._embed(h)
        return w * (x @ self.classifier.weight.T).squeeze(-1) + w * self.classifier.bias


def load_model_m(folder: str | Path) -> list[nn.Module]:
    """The fold models of a model folder, in fold order, in eval mode, the architecture read from config.json."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    a = cfg["architecture"]
    models = []
    for name in a["weights"]:
        m = GatedABMIL(a["in_dim"], a["hidden_dim"], a["attention_dim"], a["dropout"])
        m.load_state_dict(load_file(folder / name))
        models.append(m.eval())
    return models


@torch.no_grad()
def score(models: list[nn.Module], features: np.ndarray, return_logit: bool = False):
    """features (n, 1024) -> (probability, contributions (n,)): the sigmoid of the mean fold logit (float64) and the
    mean over the folds of the per-tile contributions, which sum to that mean logit. With return_logit=True the mean
    logit is returned as a third value."""
    h = torch.as_tensor(np.asarray(features)).float()
    if h.ndim != 2 or h.shape[0] == 0:
        raise ValueError(f"features must be (n, in_dim) with n >= 1, not {tuple(h.shape)}")
    for m in models:
        m.eval()
    logit = float(torch.stack([m(h)[0] for m in models]).double().mean())
    contrib = torch.stack([m.contributions(h) for m in models]).mean(0).numpy().astype(np.float64)
    out = (_sigmoid(logit), contrib)
    return (*out, logit) if return_logit else out


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def recalibrate(logit: float, config: dict) -> float:
    """Optional: sigmoid(a + b * logit) in float64, with a and b of config["recalibration"], fitted on the CAMELYON17
    adaptation slides (config["recalibration"]["fitted_on"] gives how many). Judge it against
    config["recalibration"]["thresholds"], not the main ones."""
    r = config["recalibration"]
    return _sigmoid(float(r["a"]) + float(r["b"]) * float(logit))


def triage(prob: float, config: dict) -> bool:
    """True if the slide is flagged at the triage threshold (95 % sensitivity on out-of-fold CAMELYON16 training
    scores): prob >= the threshold in config.json."""
    return bool(prob >= config["thresholds"]["triage"])
