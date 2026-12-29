import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT / "config.json").read_text())
seeds = spec["seeds"]
variants = spec["variants"]
tag = spec["tag"]


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_files():
    return {
        f: sha(ROOT / f) for f in ["common.py", "config.json", "train.py", "model.py"]
    }


def check_run(dest, seed, variant):
    cfg = json.loads((dest / "config.json").read_text())
    if (
        (cfg["seed"], cfg["variant"]) != (seed, variant)
        or cfg["files"] != training_files()
        or cfg["weight_sha"] != sha(dest / "checkpoint.pt")
    ):
        raise ValueError(
            f"Incompatible checkpoint: {dest}. Use a new output directory."
        )
