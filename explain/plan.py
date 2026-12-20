"""Reproducible stratified selection from the completed held-out predictions."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

from evaluation.guard import LABELS, TEST_COUNTS, load_reference
from training.protocol import digest,sha_file

HERE=Path(__file__).resolve().parent
PAIRS=(("M01","M02"),("M03","M04"),("M05","M06"))
OUTCOMES=("both_correct","cbam_improves","cbam_regresses","both_wrong")
SEED=42

def outcome(y,a,b):
    return ("both_correct" if a==y and b==y else "cbam_improves" if b==y else "cbam_regresses" if a==y else "both_wrong")

def ranking(*args):
    return hashlib.sha256("|".join(map(str,(SEED,*args))).encode()).hexdigest()

def choose_cases(predictions, label_order=LABELS):
    cases=[];strata=[]
    for a,b in PAIRS:
        pair=a+"_"+b
        x,y=predictions[a],predictions[b]
        if set(x)!=set(y):raise ValueError("Test paths differ across pair.")
        for label,name in enumerate(label_order):
            for group in OUTCOMES:
                candidates=[]
                for path in x:
                    if x[path]["true"]!=y[path]["true"]:raise ValueError("Test label mismatch.")
                    if x[path]["true"]==label and outcome(label,x[path]["pred"],y[path]["pred"])==group:
                        candidates.append(path)
                n=len(candidates)
                item={"pair":pair,"label":label,"emotion":name,"outcome":group,"candidate_count":n}
                strata.append(item)
                if not n:continue
                path=min(candidates,key=lambda p:(ranking(pair,name,group,p),p))
                case_id=f"{pair}_{name}_{group}"
                cases.append({**item,"case_id":case_id,"path":path,"models":{a:x[path],b:y[path]}})
    return cases,strata

def build_plan(results_zip):
    ref=load_reference()
    with zipfile.ZipFile(results_zip) as z:
        if z.testzip() is not None:raise ValueError("Test archive corruption.")
        s=json.loads(z.read("evaluation_summary.json"))
        if s.get("status")!="complete" or any(s.get(k)!=ref[k] for k in ("manifest_sha256","reference_sha256","experiment_fingerprint","selection_sha256")):
            raise ValueError("Test results do not match frozen reference.")
        if s["label_order"]!=list(LABELS) or s["protocol"]["n"]!=3068 or s["protocol"]["precision"]!="float32" or s["protocol"]["tta"]:
            raise ValueError("Unexpected test protocol.")
        preds={};base=None
        for pair in PAIRS:
            for mid in pair:
                if s["models"][mid]["checkpoint_sha256"]!=ref["runs"][mid]["best_checkpoint_sha256"]:
                    raise ValueError(f"{mid} checkpoint mismatch.")
                rows=list(csv.DictReader(io.StringIO(z.read(mid+"/test_predictions.csv").decode())))
                if len(rows)!=3068:raise ValueError("Wrong test length.")
                ps={}
                counts=[0]*7
                for r in rows:
                    path=r["path"];p=PurePosixPath(path)
                    if p.is_absolute() or ".." in p.parts or "\\" in path or path in ps:raise ValueError("Unsafe/duplicate test path.")
                    t,y=int(r["true_label"]),int(r["predicted_label"])
                    if not (0<=t<7 and 0<=y<7):raise ValueError("Invalid class.")
                    probs=[float(r["prob_"+c]) for c in LABELS]
                    if not all(math.isfinite(q) and 0<=q<=1 for q in probs) or abs(sum(probs)-1)>1e-5 or max(range(7),key=lambda i:probs[i])!=y:
                        raise ValueError("Invalid prediction probabilities.")
                    if int(r["correct"])!=int(t==y) or r["true_emotion"]!=LABELS[t] or r["predicted_emotion"]!=LABELS[y]:raise ValueError("Prediction label mismatch.")
                    counts[t]+=1
                    ps[path]={"true":t,"pred":y,"true_probability":probs[t],"confidence":probs[y]}
                if tuple(counts)!=TEST_COUNTS:raise ValueError("Wrong test class counts.")
                current={p:r["true"] for p,r in ps.items()}
                if base is None:base=current
                elif current!=base:raise ValueError("Different test image labels.")
                preds[mid]=ps
        cases,strata=choose_cases(preds)
        plan={"version":1,"scope":"posthoc_qualitative_test","selection_rule":"one per nonempty pair/class/outcome stratum; minimum seeded SHA256 rank; no confidence or CAM-based selection",
              "seed":SEED,"test_results_zip_sha256":sha_file(results_zip),"reference_sha256":ref["reference_sha256"],"manifest_sha256":ref["manifest_sha256"],
              "selection_sha256":ref["selection_sha256"],"experiment_fingerprint":ref["experiment_fingerprint"],
              "checkpoint_sha256":{m:r["best_checkpoint_sha256"] for m,r in ref["runs"].items()},
              "target":"ground_truth_logit","target_layer":"last backbone feature map before attention; identical location within each pair",
              "strata":strata,"cases":cases}
        plan["plan_sha256"]=digest(plan)
        return plan

def load_plan(path=HERE/"gradcam_plan.json"):
    plan=json.loads(Path(path).read_text(encoding="utf-8"))
    ref=load_reference()
    if digest({k:v for k,v in plan.items() if k!="plan_sha256"})!=plan.get("plan_sha256"):
        raise ValueError("Grad-CAM plan hash mismatch.")
    if any(plan[k]!=ref[k] for k in ("manifest_sha256","reference_sha256","selection_sha256","experiment_fingerprint")):
        raise ValueError("Grad-CAM plan not from this frozen suite.")
    if plan["checkpoint_sha256"]!={m:r["best_checkpoint_sha256"] for m,r in ref["runs"].items()}:
        raise ValueError("Checkpoint locks mismatch.")
    if plan["target"]!="ground_truth_logit" or plan["seed"]!=SEED:
        raise ValueError("Unexpected Grad-CAM protocol.")
    keys=[x["case_id"] for x in plan["cases"]]
    if len(set(keys))!=len(keys):raise ValueError("Duplicate case ID.")
    return plan
