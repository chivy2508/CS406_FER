"""Atomic checkpoint transactions. Candidates are immutable until referenced by latest.pt."""
import csv
import json
import os
from pathlib import Path
import shutil
import torch


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def atomic_copy(src, dest):
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def write_history(path, history):
    if not history: return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, path)


def cleanup_candidates(run, keep):
    for file in run.glob("candidate_s*_e*.pt"):
        if file.name not in keep:
            file.unlink()
