"""Gated attention MIL, mean pooling, the five arms and the in-memory feature bags (SAP §6.1-6.2, §7.7).

The network is CLAM's "small" ABMIL without the instance loss. Its last layer is linear, so the slide logit splits
exactly into per-tile contributions that sum to it (§7.7): each tile carries its attention share of the bias.
"""
from __future__ import annotations

import contextlib
import csv
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import Tensor, nn

from . import gitinfo, manifest, stats, store
from .config import (
    ATTN_DIM,
    DROPOUT,
    HIDDEN_DIM,
    INNER_VAL_FRACTION,
    LR,
    MASTER_SEED,
    MAX_EPOCHS,
    MIN_EPOCHS,
    N_FOLDS,
    PATIENCE,
    WEIGHT_DECAY,
    Paths,
)
from .features import FeatureSetError, feature_files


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
def slide_logits(models: list[ABMIL], h: Tensor) -> tuple[float, list[float]]:
    """One slide's (ensemble logit, fold logits) on the CPU: the one inference path of the frozen predictions, of the
    logits `cm adapt` fits on and of the frozen-chain check (deviations entry 9), so the three agree exactly. Each
    model in eval mode; the ensemble logit is ensemble_logit's mean. Raises ValueError for a model off the CPU."""
    if any(t.device.type != "cpu" for m in models for t in m.parameters()):
        raise ValueError("slide_logits runs on the CPU: move the models there first")
    h = h.float().cpu()
    with _eval_mode(models):
        folds = torch.stack([m(h)[0] for m in models])
    return float(folds.mean(0)), [float(x) for x in folds]


MACENKO_FEATURE = "phikon_macenko"
MACENKO_FALLBACK = "phikon_raw"


def infer_features(arm: Arm, path: Path) -> tuple[np.ndarray, bool]:
    """The arm's inference features of one slide's feature file, and whether they are the Macenko fallback
    (docs/data/deviations.csv, entry 6): an arm scored on Macenko features scores a slide whose Macenko stain estimate
    failed (attr macenko_failed true) on its raw Phikon-v2 features. extract.py stores those raw features as
    phikon_macenko too; a file may also have no phikon_macenko. Every other arm, and every other slide, reads
    arm.infer_feature. Raises FeatureSetError for a file without that feature (and, for Macenko, without
    macenko_failed)."""
    name = arm.infer_feature
    if name == MACENKO_FEATURE and store.read_attr(path, "macenko_failed", False) is True:
        return store.read_features(path, MACENKO_FALLBACK), True
    if name not in store.feature_names(path):
        raise FeatureSetError(f"{path.name}: no {name} features"
                              + (" and no recorded Macenko failure (macenko_failed)" if name == MACENKO_FEATURE
                                 else ""))
    return store.read_features(path, name), False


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

    @classmethod
    def load_infer(cls, arm: Arm, files: dict[str, Path]) -> tuple[Bags, list[str]]:
        """The arm's inference features (infer_features) of the given feature files, under arm.infer_feature, and
        the slides among them scored on the Macenko fallback."""
        data, fallback = {}, []
        for sid, p in files.items():
            x, fb = infer_features(arm, p)
            data[sid] = torch.from_numpy(x)
            if fb:
                fallback.append(sid)
        return cls({arm.infer_feature: data}), fallback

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
        hed = self.get(arm.train_features[1], slide_id)
        assert hed.ndim == 3 and hed.shape[0] == 4, f"{arm.train_features[1]} must be (4, n, d), not {tuple(hed.shape)}"
        return hed[v - 1]

    def infer(self, arm: Arm, slide_id: str) -> Tensor:
        return self.get(arm.infer_feature, slide_id)

    def drop(self, feature: str) -> None:
        self._data.pop(feature, None)

    def features(self) -> set[str]:
        return set(self._data)

    def add(self, other: Bags) -> None:
        """Take over the features of `other` (same slides)."""
        self._data.update(other._data)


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


# ---- training (SAP §6.3-6.5) ----

TRAIN_ORDER = ("M", "B-mean", "A-raw", "A-mac", "B-r50")


def make_folds(ids: list[str], labels: dict[str, int], centres: dict[str, int], k: int = N_FOLDS,
               seed: int = MASTER_SEED) -> list[list[str]]:
    """The outer-test ids of each of k folds, each sorted (SAP §6.4): StratifiedKFold(shuffle, random_state=seed) on
    the key "<label>-<centre>" over the sorted ids, so each fold has about the same label x centre mix."""
    ids = sorted(ids)
    key = [f"{labels[i]}-{centres[i]}" for i in ids]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [sorted(ids[j] for j in test) for _, test in skf.split(np.zeros(len(ids)), key)]


def inner_split(train_ids: list[str], labels: dict[str, int], fold: int,
                seed: int = MASTER_SEED) -> tuple[list[str], list[str]]:
    """(fit_ids, val_ids), each sorted: INNER_VAL_FRACTION of a fold's training ids held out for early stopping,
    stratified by label, random_state = seed * 100 + fold (SAP §6.4)."""
    ids = sorted(train_ids)
    fit, val = train_test_split(ids, test_size=INNER_VAL_FRACTION, stratify=[labels[i] for i in ids],
                                random_state=seed * 100 + fold)
    return sorted(fit), sorted(val)


class EarlyStopping:
    """CLAM's utils.EarlyStopping (utils/core_utils.py), as SAP §6.3 adopts it.

    score = -val_loss. The first call is the best. A later loss that is strictly higher than the best counts one
    epoch against; stop once counter >= patience and epoch > stop_epoch. Any other loss (an equal one included) is a
    new best and resets the counter."""

    def __init__(self, patience: int = PATIENCE, stop_epoch: int = MIN_EPOCHS):
        self.patience, self.stop_epoch = patience, stop_epoch
        self.counter = 0
        self.best_score: float | None = None
        self.stop = False

    def step(self, epoch: int, val_loss: float) -> bool:
        """True if this epoch's weights are the new best."""
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            return True
        if score < self.best_score:
            self.counter += 1
            if self.counter >= self.patience and epoch > self.stop_epoch:
                self.stop = True
            return False
        self.best_score = score
        self.counter = 0
        return True


def prob_from_logit(logit: float) -> float:
    """sigmoid(logit) in float64 and numerically stable: logits 20 and 25 stay distinct, so no ties at 1.0 for the
    thresholds (§6.5)."""
    return float(expit(np.float64(logit)))


def _to(x: Tensor, device) -> Tensor:
    return x.to(device=device, dtype=torch.float32)


def _label(y: int, device) -> Tensor:
    return torch.tensor(float(y), dtype=torch.float32, device=device)


def _val_loss(model: ABMIL, arm: Arm, bags: Bags, labels: dict[str, int], ids: list[str], device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for sid in ids:
            logit, _ = model(_to(bags.infer(arm, sid), device))
            total += F.binary_cross_entropy_with_logits(logit, _label(labels[sid], device)).item()
    return total / len(ids)


def train_fold(arm: Arm, bags: Bags, labels: dict[str, int], fit_ids: list[str], val_ids: list[str], fold: int,
               device, max_epochs: int = MAX_EPOCHS, log: Callable[[str], None] = print) -> tuple[dict, list[dict]]:
    """Train one model (SAP §6.3, CLAM's loop): one slide per step, BCE on the logit, Adam; each epoch draws the
    permutation of fit_ids (and, for an arm with versions, each slide's version, in that order) from
    default_rng([MASTER_SEED, fold, epoch]); after each epoch the mean validation BCE on the inference features
    feeds EarlyStopping. Returns (the best epoch's state dict on the CPU, history rows
    {epoch, train_loss, val_loss, best}). Logs training and validation losses only."""
    torch.manual_seed(MASTER_SEED * 1000 + fold)
    model = ABMIL(arm.in_dim, arm.pooling).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    es = EarlyStopping()
    best_state: dict = {}
    history: list[dict] = []
    for epoch in range(max_epochs):
        rng = np.random.default_rng([MASTER_SEED, fold, epoch])
        order = [fit_ids[j] for j in rng.permutation(len(fit_ids))]
        model.train()
        total = 0.0
        for sid in order:
            n_versions = bags.versions(arm, sid)
            v = int(rng.integers(0, n_versions)) if n_versions > 1 else 0
            logit, _ = model(_to(bags.train_version(arm, sid, v), device))
            loss = F.binary_cross_entropy_with_logits(logit, _label(labels[sid], device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        train_loss = total / len(order)
        val_loss = _val_loss(model, arm, bags, labels, val_ids, device)
        best = es.step(epoch, val_loss)
        if best:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "best": best})
        if epoch % 10 == 0:
            log(f"  {arm.name} fold {fold} epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        if es.stop:
            break
    return best_state, history


def _write_csv(path, header: list[str], rows: Iterable[Iterable]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def train_arm(paths: Paths, arm: Arm, bags: Bags, labels: dict[str, int], centres: dict[str, int], device,
              max_epochs: int = MAX_EPOCHS, log: Callable[[str], None] = print) -> dict:
    """Stratified 5-fold CV of one arm over the CAMELYON16 training slides (labels' keys; never a test slide)
    (SAP §6.4-6.5). Writes runs/<arm>/fold{k}.pt, history_fold{k}.csv, folds.csv, oof.csv (each training slide's
    out-of-fold logit and probability) and thresholds.json (triage and flagging on the pooled out-of-fold
    probabilities, no slide id); returns the thresholds dict."""
    out = paths.runs / arm.name
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(labels)
    folds = make_folds(ids, labels, centres)
    commit = gitinfo.git_head(paths.root)
    oof: list[tuple[str, int, float, float]] = []
    for k, test_ids in enumerate(folds):
        held = set(test_ids)
        fit_ids, val_ids = inner_split([i for i in ids if i not in held], labels, k)
        t0 = time.monotonic()
        state, history = train_fold(arm, bags, labels, fit_ids, val_ids, k, device, max_epochs, log)
        best_epoch = next(r["epoch"] for r in reversed(history) if r["best"])
        best_val = next(r["val_loss"] for r in history if r["epoch"] == best_epoch)
        log(f"{arm.name} fold {k}: epochs run {len(history)}, best epoch {best_epoch}, best val loss {best_val:.4f}, "
            f"{time.monotonic() - t0:.0f} s; fit {len(fit_ids)}, val {len(val_ids)}, test {len(test_ids)}")
        torch.save({"state_dict": state, "arm": arm.name, "fold": k, "best_epoch": best_epoch,
                    "epochs_run": len(history), "code_commit": commit, "torch": torch.__version__,
                    "seed": MASTER_SEED}, out / f"fold{k}.pt")
        _write_csv(out / f"history_fold{k}.csv", ["epoch", "train_loss", "val_loss", "best"],
                   ([r["epoch"], r["train_loss"], r["val_loss"], int(r["best"])] for r in history))
        model = ABMIL(arm.in_dim, arm.pooling).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            for sid in test_ids:
                logit = float(model(_to(bags.infer(arm, sid), device))[0].item())
                oof.append((sid, k, logit, prob_from_logit(logit)))
    oof.sort()
    _write_csv(out / "oof.csv", ["slide_id", "fold", "logit", "prob"], oof)
    _write_csv(out / "folds.csv", ["slide_id", "fold"], sorted((sid, k) for k, f in enumerate(folds) for sid in f))
    y = np.array([labels[r[0]] for r in oof])
    fold_of = np.array([r[1] for r in oof])
    p = np.array([r[3] for r in oof])
    triage = stats.triage_threshold(y, p)
    flagging = stats.flagging_threshold(y, p)
    per_fold = []
    for k in range(len(folds)):
        m = fold_of == k
        sens, spec = stats.sens_spec(y[m], p[m], triage)
        per_fold.append({"fold": k, "sensitivity": sens, "specificity": spec})
    thresholds = {"arm": arm.name, "triage": triage, "flagging": flagging, "n_pos": int((y == 1).sum()),
                  "n_neg": int((y == 0).sum()), "per_fold": per_fold, "code_commit": commit, "seed": MASTER_SEED}
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    return thresholds


def load_fold_models(paths: Paths, arm: str, prefix: str = "fold") -> list[ABMIL]:
    """The fold models of runs/<arm>/<prefix>{k}.pt, in fold order, in eval mode on the CPU."""
    a = ARMS[arm]
    models = []
    for f in sorted((paths.runs / arm).glob(f"{prefix}[0-9]*.pt"), key=lambda p: int(p.stem[len(prefix):])):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        m = ABMIL(a.in_dim, a.pooling)
        m.load_state_dict(ck["state_dict"])
        models.append(m.eval())
    return models


def train_arms(paths: Paths, names: list[str], device, max_epochs: int = MAX_EPOCHS,
               log: Callable[[str], None] = print) -> None:
    """Train the named arms in TRAIN_ORDER on the CAMELYON16 training slides. A feature set is loaded once and
    shared by the arms that use it, and dropped after the last arm that needs it."""
    order = [n for n in TRAIN_ORDER if n in names]
    labels, centres = c16_train_labels(paths), c16_train_centres(paths)
    ids = sorted(labels)
    bags: Bags | None = None
    for i, name in enumerate(order):
        arm = ARMS[name]
        need = set(arm.train_features) | {arm.infer_feature}
        have = bags.features() if bags else set()
        if need - have:
            fresh = Bags.load(paths, "c16", ids, sorted(need - have))
            if bags is None:
                bags = fresh
            else:
                bags.add(fresh)
        assert bags is not None
        log(f"arm {name}: {len(ids)} training slides")
        train_arm(paths, arm, bags, labels, centres, device, max_epochs, log)
        later = set().union(*(set(ARMS[n].train_features) | {ARMS[n].infer_feature} for n in order[i + 1:]))
        for feature in bags.features() - later:
            bags.drop(feature)
