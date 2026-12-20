"""Validate frozen validation-selected checkpoints before any test prediction."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from training.protocol import MODEL_IDS, digest, sha_file

HERE = Path(__file__).resolve().parent
LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
TEST_COUNTS = (162, 160, 74, 1185, 680, 478, 329)


def load_reference(path=HERE / "frozen_main.json"):
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    if digest({k: v for k, v in ref.items() if k != "reference_sha256"}) != ref.get("reference_sha256"):
        raise ValueError("Frozen main reference hash mismatch.")
    if set(ref["runs"]) != set(MODEL_IDS) or ref["seed"] != 42 or ref["pipeline"] != "P01":
        raise ValueError("Unexpected frozen suite.")
    return ref


def validate_metadata(model_id, summary, spec, history_bytes, ref):
    expected = ref["runs"][model_id]
    if summary.get("status") != "complete" or spec != summary.get("spec"):
        raise ValueError(f"{model_id}: incomplete or mismatched spec.")
    for key, value in {"model": model_id, "profile": "main", "seed": ref["seed"],
                       "pipeline": ref["pipeline"], "selection_sha256": ref["selection_sha256"],
                       "manifest_sha256": ref["manifest_sha256"],
                       "experiment_fingerprint": ref["experiment_fingerprint"],
                       "label_order": list(LABELS), "pretrained": True}.items():
        if spec.get(key) != value:
            raise ValueError(f"{model_id}: wrong {key}.")
    if digest(spec) != summary.get("spec_sha256") or digest(spec) != expected["spec_sha256"]:
        raise ValueError(f"{model_id}: spec checksum mismatch.")
    if digest(summary) != expected["summary_digest"]:
        raise ValueError(f"{model_id}: summary differs from the submitted validation results.")
    if hashlib.sha256(history_bytes).hexdigest() != expected["history_sha256"]:
        raise ValueError(f"{model_id}: history differs from frozen reference.")
    if summary["best_checkpoint"] != "best.pt" or summary["best_checkpoint_sha256"] != expected["best_checkpoint_sha256"]:
        raise ValueError(f"{model_id}: wrong best checkpoint declaration.")
    history = list(csv.DictReader(io.StringIO(history_bytes.decode("utf-8-sig"))))
    if not history or len(history) != summary["epochs_completed"] or [int(row["epoch"]) for row in history] != list(range(1, len(history)+1)):
        raise ValueError(f"{model_id}: incomplete history.")
    if any(not math.isfinite(float(row["val_macro_f1"])) for row in history):
        raise ValueError(f"{model_id}: nonfinite history.")
    best = max(history, key=lambda row: float(row["val_macro_f1"]))
    val = summary["best_validation"]
    if int(best["epoch"]) != val["epoch"] or float(best["val_macro_f1"]) != val["macro_f1"] or float(best["val_accuracy"]) != val["accuracy"] or val["n"] != 1227:
        raise ValueError(f"{model_id}: best validation record mismatch.")
    return summary


def validate_suite(root, ref, *, verify_weights=True):
    root = Path(root)
    summaries = {}
    for mid in MODEL_IDS:
        run = root / "main" / f"{mid}_s{ref['seed']}"
        s = json.loads((run/"summary.json").read_text(encoding="utf-8"))
        sp = json.loads((run/"run_spec.json").read_text(encoding="utf-8"))
        validate_metadata(mid, s, sp, (run/"history.csv").read_bytes(), ref)
        if verify_weights and sha_file(run/"best.pt") != s["best_checkpoint_sha256"]:
            raise ValueError(f"{mid}: actual checkpoint bytes mismatch.")
        summaries[mid] = s
    base = {k:v for k,v in summaries["M01"]["spec"].items() if k != "model"}
    for mid,s in summaries.items():
        if {k:v for k,v in s["spec"].items() if k != "model"} != base:
            raise ValueError(f"{mid}: not comparable to M01.")
    for a,b in zip(MODEL_IDS[::2], MODEL_IDS[1::2]):
        if summaries[a]["initial"] != summaries[b]["initial"]:
            raise ValueError(f"{a}/{b}: initial weights differ.")
    return summaries
