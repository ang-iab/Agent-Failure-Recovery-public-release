"""Original-test access guard for all new experiment entry points."""
from __future__ import annotations
import os
import sys
from pathlib import Path
from agent_error.io import read_jsonl

ROOT = Path(__file__).resolve().parents[3]
_installed = False


def forbidden_path(path) -> bool:
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    p = Path(os.fsdecode(path)).resolve()
    text = str(p)
    return (p.name == "test.jsonl" and "/processed/" in text
            or p.name == "test.npz" and "/representations/" in text
            or p.name == "test_predictions.csv"
            or p.name.startswith("test_") and "/predictions/" in text
            or p.name == "test.jsonl" and "reproduced_data" in text)


def install_test_lock() -> None:
    global _installed
    if _installed:
        return
    def audit(event, args):
        if event == "open" and forbidden_path(args[0]):
            raise PermissionError("Original test is locked for this research stage; separate user authorization is required.")
    sys.addaudithook(audit)
    _installed = True


def load_examples(split: str) -> list[dict]:
    if split not in {"train", "dev"}:
        raise ValueError("Original test is locked; only train/dev are permitted")
    install_test_lock()
    examples = read_jsonl(Path("data/processed") / f"{split}.jsonl")
    assert all(e["split"] == split for e in examples)
    return examples
