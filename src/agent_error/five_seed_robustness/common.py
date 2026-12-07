"""Stage paths and pure matrix checks; no model/data imports or reads at import."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path

OUT = Path(os.environ.get("AFR_FIVE_RESULTS", "results/five_seed_robustness"))
ART = Path(os.environ.get("AFR_FIVE_ARTIFACTS", "artifacts/five_seed_robustness"))
BASE = Path("results/final_consistency")
CONFIG = Path("configs/five_seed_robustness.json")


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def matrix(cfg: dict) -> list[tuple]:
    assert cfg["retained_seeds"] == [467, 468, 469]
    assert cfg["added_seeds"] == [470, 471]
    assert cfg["all_seeds"] == cfg["retained_seeds"] + cfg["added_seeds"]
    assert cfg["families"] == ["Wh", "Wh_both", "Wh_counts", "Wh_capacity"]
    assert cfg["plans"] == ["outer1", "outer2", "outer3"]
    assert cfg["learning_rates"] == [.0003, .001] and cfg["epochs"] == 20
    jobs = list(itertools.product(cfg["plans"], cfg["families"], cfg["added_seeds"], cfg["learning_rates"]))
    assert len(jobs) == len(set(jobs)) == cfg["max_new_banks"] == 48
    return jobs


def bank_id(job: tuple) -> str:
    plan, family, seed, rate = job
    return f"{plan}__{family}__seed{seed}__rate{rate:g}"


def verify_bank_sources(recorded: dict, original: dict) -> dict:
    """Require every frozen fitting source; inventory later non-fitting files."""
    assert all(recorded.get(path) == digest for path, digest in original.items())
    extras = {path: digest for path, digest in recorded.items() if path not in original}
    allowed = {f"src/agent_error/final_consistency/{name}.py"
               for name in ("analysis", "evaluate", "review", "reproduce", "verify")}
    assert set(extras) <= allowed, "Uninvestigated source addition"
    return extras


def bind_legacy() -> None:
    """Redirect only this process's output roots; frozen caches still point to BASE."""
    import sys
    assert OUT.resolve() != BASE.resolve()
    if "agent_error.final_consistency.common" in sys.modules:
        old = sys.modules["agent_error.final_consistency.common"]
        assert old.OUT.resolve() == OUT.resolve(), "Bind before importing legacy modules"
    os.environ["AFR_FINAL_RESULTS"] = str(OUT)
    os.environ["AFR_FINAL_ARTIFACTS"] = str(ART)


def check_frozen() -> dict:
    frozen = read(OUT / "protocol_freeze.json")
    for path, expected in frozen["source_hashes"].items():
        assert sha(Path(path)) == expected, path
    assert sha(OUT / "feature_manifest.json") == frozen["feature_manifest_sha256"]
    assert sha(OUT / "partitions.json") == frozen["partitions_sha256"]
    assert sha(OUT / "partition_manifest.csv") == frozen["partition_manifest_sha256"]
    return frozen
