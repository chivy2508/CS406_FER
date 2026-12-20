"""Freeze the submitted Phase 5 metrics without evaluating test again."""
from pathlib import Path
import csv
import io
import json
import math
import zipfile

from evaluation.guard import LABELS, TEST_COUNTS, load_reference
from training.protocol import MODEL_IDS, digest, sha_file

HERE=Path(__file__).resolve().parent
PAIRS=tuple(zip(MODEL_IDS[::2],MODEL_IDS[1::2]))
PARAM_COUNTS=dict(zip(MODEL_IDS,(8428297,8676203,28018535,28092361,49653095,49726921)))

def build_reference(path):
    from evaluation.metrics import classification_metrics
    ref=load_reference()
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError("Corrupt test ZIP.")
        summary=json.loads(z.read("evaluation_summary.json"))
        keys=("reference_sha256","manifest_sha256","experiment_fingerprint","selection_sha256")
        if summary["status"]!="complete" or any(summary[k]!=ref[k] for k in keys):
            raise ValueError("Unexpected test suite.")
        if summary["label_order"]!=list(LABELS) or summary["test_counts"]!=dict(zip(LABELS,TEST_COUNTS)):
            raise ValueError("Wrong official test classes.")
        p=summary["protocol"]
        if p["n"]!=3068 or p["scope"]!="official_test" or p["training"] or p["tta"] or p["precision"]!="float32":
            raise ValueError("Wrong test protocol.")
        records={}
        paths=None
        for m in MODEL_IDS:
            r=summary["models"][m]
            if r["checkpoint_sha256"]!=ref["runs"][m]["best_checkpoint_sha256"] or r["parameters"]!=PARAM_COUNTS[m]:
                raise ValueError(f"{m}: inconsistent checkpoint/parameter count.")
            rows=list(csv.DictReader(io.StringIO(z.read(m+"/test_predictions.csv").decode())))
            current={x["path"]:int(x["true_label"]) for x in rows}
            if len(current)!=3068 or len(rows)!=3068:raise ValueError("Invalid test rows.")
            if paths is None:paths=current
            if paths!=current:raise ValueError("Test image labels differ.")
            metric=classification_metrics([int(x["true_label"]) for x in rows],[int(x["predicted_label"]) for x in rows])
            if tuple(map(sum,metric["confusion_matrix"]))!=TEST_COUNTS or metric!=r["test"]:
                raise ValueError(f"{m}: test metrics do not reproduce.")
            records[m]={"architecture":r["architecture"],"cbam":r["cbam"],"parameters":r["parameters"],
                        "checkpoint_sha256":r["checkpoint_sha256"],"test_accuracy":metric["accuracy"],"test_macro_f1":metric["macro_f1"]}
        lock={"version":1,"source":"submitted Phase 5 official test FP32","test_zip_sha256":sha_file(path),
              **{k:ref[k] for k in keys},"test_n":3068,"models":records}
        lock["benchmark_reference_sha256"]=digest(lock)
        return lock

def load_benchmark_reference(path=HERE/"frozen_test.json"):
    lock=json.loads(Path(path).read_text(encoding="utf-8"))
    ref=load_reference()
    if digest({k:v for k,v in lock.items() if k!="benchmark_reference_sha256"})!=lock.get("benchmark_reference_sha256"):
        raise ValueError("Benchmark reference checksum mismatch.")
    if any(lock[k]!=ref[k] for k in ("reference_sha256","manifest_sha256","experiment_fingerprint","selection_sha256")) or lock["test_n"]!=3068:
        raise ValueError("Wrong frozen suite.")
    if set(lock["models"])!=set(MODEL_IDS):raise ValueError("Wrong model IDs.")
    for m,r in lock["models"].items():
        if r["checkpoint_sha256"]!=ref["runs"][m]["best_checkpoint_sha256"] or r["parameters"]!=PARAM_COUNTS[m]:
            raise ValueError(f"{m}: checkpoint/parameter mismatch.")
        for k in ("test_accuracy","test_macro_f1"):
            if not math.isfinite(r[k]) or not 0<=r[k]<=1:raise ValueError("Invalid metric.")
    return lock
