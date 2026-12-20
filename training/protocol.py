"""Validate immutable training protocol and pilot selection."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINES = ("P01", "P02", "P03", "P04")
MODEL_IDS = ("M01", "M02", "M03", "M04", "M05", "M06")


def load_protocol():
    return json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def experiment_fingerprint():
    files = [ROOT / "configs" / name for name in ("training.json", "architecture.json", "preprocessing.json")]
    for folder in ("src", "models", "training"):
        files.extend(sorted((ROOT / folder).glob("*.py")))
    files.append(ROOT / "tools/train_experiment.py")
    return digest({p.relative_to(ROOT).as_posix(): sha_file(p) for p in files})


def read_selection(path, *, manifest_hash, fingerprint):
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    lock_hash = selection.get("selection_sha256")
    if lock_hash != digest({k: v for k,v in selection.items() if k != "selection_sha256"}):
        raise ValueError("Selection lock hash mismatch.")
    if (selection.get("manifest_sha256") != manifest_hash or
            selection.get("experiment_fingerprint") != fingerprint or
            selection.get("selected_pipeline") not in PIPELINES or
            selection.get("pilot_model") != "M01" or selection.get("metric") != "validation_macro_f1"):
        raise ValueError("Pipeline lock does not match this dataset/protocol.")
    rows = selection.get("pilot_results", [])
    if len(rows) != 4 or {r["pipeline"] for r in rows} != set(PIPELINES):
        raise ValueError("Selection requires all four completed pilot runs.")
    winner = sorted(rows, key=lambda r: (-r["macro_f1"], -r["accuracy"], r["pipeline"]))[0]
    if winner["pipeline"] != selection["selected_pipeline"]:
        raise ValueError("Selection result is inconsistent.")
    return selection


def run_directory(root, spec):
    name = f"{spec['pipeline']}_s{spec['seed']}" if spec["profile"] == "pilot" else f"{spec['model']}_s{spec['seed']}"
    return Path(root) / spec["profile"] / name
