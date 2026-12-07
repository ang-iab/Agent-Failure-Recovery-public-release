"""Small supervised classifiers over shared frozen components; no label inputs."""
from __future__ import annotations

import copy
import os
import random
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .io import write_json


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def trajectory_indices(examples: list[dict]) -> list[list[int]]:
    grouped = defaultdict(list)
    for i, ex in enumerate(examples):
        grouped[ex["trajectory_id"]].append(i)
    result = []
    for indices in grouped.values():
        indices.sort(key=lambda i: examples[i]["step_index"])
        assert [examples[i]["step_index"] for i in indices] == list(range(len(indices)))
        result.append(indices)
    return result


def step_windows(examples: list[dict], k: int | None) -> list[list[int]]:
    """Exactly k previous steps plus current; a new zero state for each window."""
    assert k is None or k >= 0
    windows = [None] * len(examples)
    for indices in trajectory_indices(examples):
        for t, i in enumerate(indices):
            windows[i] = indices[0 if k is None else max(0, t - k):t + 1]
    return windows


def pooled_features(u: np.ndarray, examples: list[dict], k: int | None) -> np.ndarray:
    history = np.zeros_like(u)
    empty = np.ones((len(u), 1), dtype=np.float32)
    for i, window in enumerate(step_windows(examples, k)):
        previous = window[:-1]
        if previous:
            history[i] = u[previous].mean(axis=0)
            empty[i] = 0
    return np.concatenate([u, history, empty], axis=1)


class CurrentMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.head(u)


class ForwardGRU(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True, num_layers=1,
                          bidirectional=False, dropout=0)
        self.dropout = nn.Dropout(dropout)
        self.head = CurrentMLP(input_dim + hidden, hidden, dropout)

    def forward(self, u: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # No persistent state: PyTorch initializes a fresh zero state per batch row.
        packed = pack_padded_sequence(u, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.gru(packed)
        # pad_packed_sequence restores the original (unsorted) batch ordering.
        hidden, _ = pad_packed_sequence(output, batch_first=True, total_length=u.shape[1])
        return self.head(torch.cat([u, self.dropout(hidden)], dim=-1))


def build_model(config: dict, input_dim: int) -> nn.Module:
    if config["family"] == "E3":
        return ForwardGRU(input_dim, config["hidden"], config["dropout"])
    dim = input_dim * 2 + 1 if config["family"] == "E2" else input_dim
    return CurrentMLP(dim, config["hidden"], config["dropout"])


def masked_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean over valid steps, never a mean of per-trajectory losses."""
    valid = labels != -100
    assert valid.any()
    return F.cross_entropy(logits[valid], labels[valid], weight=weights, reduction="sum") / weights[labels[valid]].sum()


class PreparedInputs:
    def __init__(self, u: np.ndarray, examples: list[dict], config: dict, device: str):
        self.config = config
        self.device = device
        if config["family"] == "E2":
            u = pooled_features(u, examples, config["window"])
        self.u = torch.as_tensor(u, dtype=torch.float32, device=device)
        self.labels = torch.tensor([ex["label"] + 1 for ex in examples], device=device)
        self.full_gru = config["family"] == "E3" and config["window"] is None
        self.is_gru = config["family"] == "E3"
        self.groups = (trajectory_indices(examples) if self.full_gru else
                       step_windows(examples, config["window"]) if self.is_gru else
                       [[i] for i in range(len(examples))])

    def batches(self, order: np.ndarray, batch_size: int):
        for start in range(0, len(order), batch_size):
            groups = [self.groups[i] for i in order[start:start + batch_size]]
            if not self.is_gru:
                indices = torch.tensor([g[0] for g in groups], device=self.device)
                yield self.u[indices], None, self.labels[indices], indices
                continue
            lengths = torch.tensor([len(g) for g in groups], dtype=torch.long)
            x = self.u.new_zeros((len(groups), int(lengths.max()), self.u.shape[1]))
            y = torch.full(x.shape[:2], -100, dtype=torch.long, device=self.device)
            mapping = torch.full(x.shape[:2], -1, dtype=torch.long, device=self.device)
            for row, indices in enumerate(groups):
                x[row, :len(indices)] = self.u[indices]
                if self.full_gru:
                    y[row, :len(indices)] = self.labels[indices]
                    mapping[row, :len(indices)] = torch.tensor(indices, device=self.device)
                else:
                    # History is input only; count the current target exactly once.
                    y[row, len(indices) - 1] = self.labels[indices[-1]]
                    mapping[row, len(indices) - 1] = indices[-1]
            yield x, lengths, y, mapping


def batch_size(config: dict) -> int:
    return config["batch_trajectories"] if config["family"] == "E3" and config["window"] is None else config["batch_steps"]


def predict_prepared(model: nn.Module, data: PreparedInputs) -> np.ndarray:
    model.eval()
    probabilities = np.zeros((len(data.u), 3), dtype=np.float32)
    covered = []
    with torch.inference_mode():
        for x, lengths, labels, indices in data.batches(np.arange(len(data.groups)), batch_size(data.config)):
            logits = model(x, lengths) if data.is_gru else model(x)
            valid = labels != -100
            ids = indices[valid].cpu().numpy()
            probabilities[ids] = logits[valid].softmax(-1).cpu().numpy()
            covered.extend(ids.tolist())
    assert sorted(covered) == list(range(len(data.u))), "Each step must be predicted exactly once"
    return probabilities


def train_neural(train_u: np.ndarray, dev_u: np.ndarray, train_examples: list[dict],
                 dev_examples: list[dict], config: dict, run_dir: Path, checkpoint: Path,
                 device: str = "cuda") -> tuple[np.ndarray, dict]:
    seed_everything(config["seed"])
    scaler = StandardScaler().fit(train_u)
    train = PreparedInputs(scaler.transform(train_u), train_examples, config, device)
    dev = PreparedInputs(scaler.transform(dev_u), dev_examples, config, device)
    model = build_model(config, train_u.shape[1]).to(device)
    counts = np.bincount([e["label"] + 1 for e in train_examples], minlength=3)
    assert (counts > 0).all()
    weights = torch.tensor(len(train_examples) / (3 * counts), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    rng = np.random.default_rng(config["seed"])
    best_score, best_epoch, best_state, stale = -1., 0, None, 0
    curves = []
    started = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        numerator = denominator = 0.
        count_steps = 0
        for x, lengths, y, _ in train.batches(rng.permutation(len(train.groups)), batch_size(config)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, lengths) if train.is_gru else model(x)
            loss = masked_loss(logits, y, weights)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            valid = y != -100
            total_weight = float(weights[y[valid]].sum())
            numerator += float(loss.detach()) * total_weight
            denominator += total_weight
            count_steps += int(valid.sum())
        assert count_steps == len(train_examples)
        probs = predict_prepared(model, dev)
        score = f1_score([e["label"] for e in dev_examples], probs.argmax(1) - 1,
                         labels=[-1, 0, 1], average="macro", zero_division=0)
        curves.append({"epoch": epoch, "training_weighted_loss": numerator / denominator,
                       "dev_macro_f1": float(score), "valid_training_steps": count_steps,
                       "elapsed_seconds": time.perf_counter() - started})
        if score > best_score + 1e-12:
            best_score, best_epoch = float(score), epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    model.load_state_dict(best_state)
    training_seconds = time.perf_counter() - started
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    probabilities = predict_prepared(model, dev)
    inference_seconds = time.perf_counter() - started
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": config, "input_dim": train_u.shape[1],
                "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_, "class_counts": counts}, checkpoint)
    info = {"config": config, "best_epoch": best_epoch, "epochs_run": len(curves),
            "dev_macro_f1": best_score, "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "input_dimension": train_u.shape[1], "class_counts": counts.tolist(),
            "class_weights": weights.cpu().tolist(), "training_seconds": training_seconds,
            "dev_classifier_inference_seconds": inference_seconds, "device": device,
            "checkpoint": str(checkpoint), "scaler_fit_steps": int(scaler.n_samples_seen_),
            "encoder_trainable_parameters": 0}
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curves).to_csv(run_dir / "learning_curve.csv", index=False)
    write_json(run_dir / "training.json", info)
    print(f"{run_dir.name} epoch={best_epoch} dev={best_score:.4f} seconds={training_seconds:.1f}", flush=True)
    return probabilities, info


def predict_checkpoint(checkpoint: Path, u: np.ndarray, examples: list[dict], device: str) -> np.ndarray:
    # Locally produced trusted checkpoint, never downloaded pickle input.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(saved["config"], saved["input_dim"]).to(device)
    model.load_state_dict(saved["state_dict"])
    scaled = ((u - saved["scaler_mean"]) / saved["scaler_scale"]).astype(np.float32)
    return predict_prepared(model, PreparedInputs(scaled, examples, saved["config"], device))


def sanity_check(u: np.ndarray, examples: list[dict], config: dict, device: str) -> dict:
    """Real training-only balanced overfit check, including GRU-module gradients."""
    rng = np.random.default_rng(467)
    chosen = []
    for label in [-1, 0, 1]:
        ids = [i for i, e in enumerate(examples) if e["label"] == label]
        chosen.extend(rng.choice(ids, 10, replace=False).tolist())
    tiny = [dict(examples[i], trajectory_id=f"sanity-{i}", step_index=0) for i in chosen]
    x = StandardScaler().fit_transform(u[chosen]).astype(np.float32)
    results = {}
    for family in ["E1", "E2", "E3"]:
        seed_everything(467)
        cfg = dict(config, family=family, hidden=64, dropout=0., window=None if family == "E3" else 3)
        data = PreparedInputs(x, tiny, cfg, device)
        model = build_model(cfg, u.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0)
        gradient_norms = {}
        for epoch in range(100):
            model.train()
            for bx, lengths, y, _ in data.batches(np.arange(len(tiny)), len(tiny)):
                optimizer.zero_grad(set_to_none=True)
                logits = model(bx, lengths) if data.is_gru else model(bx)
                masked_loss(logits, y, torch.ones(3, device=device)).backward()
                if epoch == 0:
                    gradient_norms = {name: float(p.grad.norm()) for name, p in model.named_parameters()}
                optimizer.step()
            accuracy = float(np.mean(predict_prepared(model, data).argmax(1) == [e["label"] + 1 for e in tiny]))
            if accuracy == 1.0:
                break
        assert accuracy == 1.0 and all(v > 0 for k, v in gradient_norms.items() if "weight_hh" not in k)
        # Singleton sanity sequences cannot give recurrent hidden-to-hidden gradients;
        # multi-step recurrent gradient behavior is checked in unit tests.
        results[family] = {"training_accuracy": accuracy, "epochs": epoch + 1, "gradient_norms": gradient_norms}
    return {"n": len(tiny), "labels_per_class": 10, "source": "training only", "models": results}
