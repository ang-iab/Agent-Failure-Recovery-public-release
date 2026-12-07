"""Causal components and content-addressed frozen MPNet embeddings.

Uses the checkpoint's published Transformers mean-pooling implementation, without
requiring sentence-transformers. Every chunk includes special tokens. Components
are never capped; chunks are disjoint and their normalized vectors are averaged
with non-special-token counts as weights, then normalized again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import read_jsonl, sha256, write_json

COMPONENT_FIELDS = ("task_text", "current_text", "observation_text")


def components(example: dict) -> tuple[str, str, str]:
    """Strict allowlist over the existing, audited causal extractor's outputs."""
    return tuple(example[key] for key in COMPONENT_FIELDS)


def fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def token_chunks(tokenizer: Any, text: str, max_length: int) -> tuple[list[dict], list[int]]:
    if not text.strip():
        return [], []
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    assert capacity > 0
    chunks, weights = [], []
    for start in range(0, len(ids), capacity):
        part = ids[start:start + capacity]
        encoded = tokenizer.prepare_for_model(part, add_special_tokens=True,
                                             truncation=False, return_attention_mask=True)
        assert len(encoded["input_ids"]) <= max_length
        chunks.append(encoded)
        weights.append(len(part))
    return chunks, weights


class ComponentCache:
    def __init__(self, root: Path, config: dict):
        self.root = root / fingerprint(config)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = self.root / "manifest.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == config, "Cache configuration mismatch"
        else:
            write_json(manifest, config)
        self.db = sqlite3.connect(self.root / "components.sqlite3")
        self.db.execute("CREATE TABLE IF NOT EXISTS components "
                        "(hash TEXT PRIMARY KEY, vector BLOB, tokens INTEGER, chunks INTEGER)")

    def get(self, text: str) -> tuple[np.ndarray, int, int] | None:
        row = self.db.execute("SELECT vector,tokens,chunks FROM components WHERE hash=?",
                              (content_hash(text),)).fetchone()
        return None if row is None else (np.frombuffer(row[0], dtype=np.float32).copy(), row[1], row[2])

    def put(self, text: str, vector: np.ndarray, tokens: int, chunks: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO components VALUES (?,?,?,?)",
                        (content_hash(text), np.asarray(vector, dtype=np.float32).tobytes(), tokens, chunks))

    def close(self) -> None:
        self.db.commit()
        self.db.close()


def encode_missing(cache: ComponentCache, texts: list[str], config: dict,
                   device: str = "cuda") -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    started = time.perf_counter()
    path = Path(config["path"])
    assert json.loads((path / "download_manifest.json").read_text())["revision"] == config["revision"]
    st_config = json.loads((path / "sentence_bert_config.json").read_text())
    assert config["max_length"] == st_config["max_seq_length"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
    model.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())
    assert model.config.hidden_size == config["dimension"]
    assert config["chunk_cap"] is None and config["chunk_overlap"] == 0
    load_seconds = time.perf_counter() - started
    pending, owners, weights = [], [], []
    accum: dict[str, np.ndarray] = {}
    counts: dict[str, list[int]] = {}
    processed_chunks = 0

    def flush() -> None:
        nonlocal processed_chunks
        if not pending:
            return
        batch = tokenizer.pad(pending, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
        for text, weight, vector in zip(owners, weights, vectors):
            accum[text] += weight * vector
        processed_chunks += len(pending)
        pending.clear(); owners.clear(); weights.clear()

    for number, text in enumerate(texts):
        chunks, lengths = token_chunks(tokenizer, text, config["max_length"])
        accum[text] = np.zeros(config["dimension"], dtype=np.float64)
        counts[text] = [sum(lengths), len(chunks)]
        for chunk, length in zip(chunks, lengths):
            pending.append(chunk); owners.append(text); weights.append(length)
            if len(pending) == config["batch_size"]:
                flush()
        if (number + 1) % 500 == 0:
            print(f"components={number + 1}/{len(texts)} chunks={processed_chunks}", flush=True)
    flush()
    for text, vector in accum.items():
        norm = np.linalg.norm(vector)
        cache.put(text, vector / norm if norm else vector, *counts[text])
    cache.db.commit()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return {"encoder_load_seconds": load_seconds, "encoder_seconds": time.perf_counter() - started,
            "encoded_unique_components": len(texts), "encoded_chunks": processed_chunks,
            "encoder_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_encoder_parameters": 0, "device": device,
            "special_tokens": tokenizer.num_special_tokens_to_add(pair=False),
            "base_max_position_embeddings": model.config.max_position_embeddings}


def generate(split: str, config: dict, output: Path, device: str, permit_test: bool = False) -> dict:
    if split == "test" and not permit_test:
        raise ValueError("Test encoding requires the frozen final-evaluation command")
    data_path = Path("data/processed") / f"{split}.jsonl"
    examples = read_jsonl(data_path)
    cache = ComponentCache(Path(".cache/component_embeddings"), config)
    unique = list(dict.fromkeys(text for ex in examples for text in components(ex)))
    missing = [text for text in unique if cache.get(text) is None]
    cost = encode_missing(cache, missing, config, device) if missing else {
        "encoder_seconds": 0, "encoded_unique_components": 0, "encoded_chunks": 0}
    vectors, statistics = [], []
    for ex in examples:
        parts, indicators = [], []
        for key, text in zip(COMPONENT_FIELDS, components(ex)):
            vector, tokens, chunks = cache.get(text)
            present = int(bool(text.strip()))
            assert len(vector) == config["dimension"] and np.isfinite(vector).all()
            if not present:
                assert not vector.any() and chunks == 0
            parts.append(vector); indicators.append(present)
            statistics.append({"example_id": ex["example_id"], "component": key,
                               "content_hash": content_hash(text), "characters": len(text),
                               "tokens": tokens, "chunks": chunks, "present": present})
        vectors.append(np.concatenate(parts + [np.array(indicators, dtype=np.float32)]))
    destination = Path("artifacts/representations") / fingerprint(config)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / f"{split}.npz", u=np.asarray(vectors, dtype=np.float32),
                        ids=np.array([ex["example_id"] for ex in examples]))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(statistics).to_csv(output / f"{split}_component_lengths.csv", index=False)
    metadata = {"split": split, "config": config, "fingerprint": fingerprint(config),
                "data_sha256": sha256(data_path), "artifact": str(destination / f"{split}.npz"),
                "artifact_sha256": sha256(destination / f"{split}.npz"),
                "n_examples": len(examples), "dimension": len(vectors[0]),
                "unique_components": len(unique), "component_uses": 3 * len(examples),
                "truncated_examples": 0, "chunked_component_uses": sum(r["chunks"] > 1 for r in statistics),
                "max_component_tokens": max(r["tokens"] for r in statistics), **cost}
    write_json(output / f"{split}_embedding_manifest.json", metadata)
    cache.close()
    return metadata


def load_embeddings(examples: list[dict], split: str, config: dict) -> np.ndarray:
    artifact = Path("artifacts/representations") / fingerprint(config) / f"{split}.npz"
    with np.load(artifact) as saved:
        assert saved["ids"].tolist() == [e["example_id"] for e in examples]
        return saved["u"].copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=["train", "dev"], default=["train", "dev"])
    parser.add_argument("--config", type=Path, default=Path("configs/history_models.json"))
    parser.add_argument("--output", type=Path, default=Path("results/history_models/representations"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())["encoder"]
    for split in args.splits:
        print(json.dumps(generate(split, config, args.output, args.device), indent=2), flush=True)
