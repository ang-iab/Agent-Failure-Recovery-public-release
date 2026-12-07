"""Download only one pinned public encoder; no remote code or inference services."""
from pathlib import Path
import json
from huggingface_hub import snapshot_download

REPO = "sentence-transformers/all-mpnet-base-v2"
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"

if __name__ == "__main__":
    dest = Path("artifacts/encoder/all-mpnet-base-v2")
    snapshot_download(REPO, revision=REVISION, local_dir=dest,
                      cache_dir=".cache/huggingface", max_workers=2,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json",
                                      "vocab.txt", "sentence_bert_config.json", "modules.json",
                                      "1_Pooling/config.json", "README.md"])
    (dest / "download_manifest.json").write_text(json.dumps(
        {"repo": REPO, "revision": REVISION}, indent=2) + "\n")
    print(dest)
