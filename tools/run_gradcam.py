"""Explain frozen RAF-DB predictions without retraining or changing test selection."""
import argparse
from collections import Counter
import csv
import gc
import json
from pathlib import Path
import platform
import shutil
import tempfile

from evaluation.guard import HERE, LABELS, TEST_COUNTS, load_reference, validate_suite
from training.protocol import MODEL_IDS, experiment_fingerprint, read_selection
from src.manifest import read_manifest, read_rgb
from explain.plan import PAIRS, OUTCOMES, load_plan, outcome

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def preflight(root,manifest_path,input_root):
    ref=load_reference()
    plan=load_plan()
    fingerprint=experiment_fingerprint()
    if fingerprint!=ref["experiment_fingerprint"]:
        raise ValueError("Training source changed; use original Kaggle code.")
    manifest=read_manifest(root,manifest_path)
    lock=read_selection(HERE/"pilot_selection.json",manifest_hash=manifest.sha256,fingerprint=fingerprint)
    if lock["selection_sha256"]!=ref["selection_sha256"] or manifest.sha256!=ref["manifest_sha256"]:
        raise ValueError("Manifest or selection changed.")
    samples={s.path:s for s in manifest.split("test")}
    counts=Counter(s.label for s in samples.values())
    if tuple(counts[i] for i in range(7))!=TEST_COUNTS:
        raise ValueError("Official held-out class counts differ.")
    summaries=validate_suite(input_root,ref)
    pairs={a+"_"+b:(a,b) for a,b in PAIRS}
    expected={(pair,i,g) for pair in pairs for i in range(7) for g in OUTCOMES}
    strata={(s["pair"],s["label"],s["outcome"]):s["candidate_count"] for s in plan["strata"]}
    if len(plan["strata"])!=len(expected) or set(strata)!=expected or any(type(v)!=int or v<0 for v in strata.values()):
        raise ValueError("Invalid plan strata.")
    for pair in pairs:
        for label,n in enumerate(TEST_COUNTS):
            if sum(strata[pair,label,g] for g in OUTCOMES)!=n:raise ValueError("Invalid plan class totals.")
    seen=set();seen_paths=set()
    for c in plan["cases"]:
        m,n=pairs[c["pair"]];sample=samples[c["path"]]
        k=(c["pair"],c["label"],c["outcome"])
        if k in seen or (c["pair"],c["path"]) in seen_paths or strata[k]!=c["candidate_count"] or not strata[k]:
            raise ValueError("Invalid duplicate/empty case.")
        if sample.label!=c["label"] or sample.emotion!=c["emotion"] or set(c["models"])!={m,n}:
            raise ValueError("Case does not match official test manifest.")
        if c["case_id"]!=f"{c['pair']}_{c['emotion']}_{c['outcome']}":raise ValueError("Invalid case ID.")
        a,b=c["models"][m],c["models"][n]
        if a["true"]!=sample.label or b["true"]!=sample.label or outcome(sample.label,a["pred"],b["pred"])!=c["outcome"]:
            raise ValueError("Case label/outcome mismatch.")
        seen.add(k);seen_paths.add((c["pair"],c["path"]))
    if seen!={k for k,v in strata.items() if v}:raise ValueError("Missing planned strata.")
    print(f"PASS: all six frozen checkpoints, manifest, selection, {len(plan['cases'])} locked case pairs",flush=True)
    return ref,plan,manifest,samples,summaries

def run(args):
    import numpy as np
    import torch
    import torchvision
    import cv2
    from models import build_model
    from src.preprocessing import ImageProcessor, normalize
    from explain.cam import compute_cam
    from explain.render import render_all

    if args.out.exists():raise FileExistsError(f"Output exists: {args.out}; choose a new output directory.")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("Enable GPU.")
    ref,plan,manifest,samples,summaries=preflight(args.root,args.manifest,args.input_root)
    processor=ImageProcessor(ref["pipeline"])
    images={}
    for c in plan["cases"]:
        images[c["case_id"]]=processor(read_rgb(manifest,samples[c["path"]],verify=True))
    print(f"PASS: verified and preprocessed {len(images)} case inputs (unique image paths: {len(set(c['path'] for c in plan['cases']))})",flush=True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_float32_matmul_precision("highest")
    if device.type=="cuda":torch.backends.cudnn.allow_tf32=False
    args.out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=args.out.name+"_inprogress_",dir=args.out.parent))
    print(f"Output staging: {work}",flush=True)
    results={};rows=[]
    for mid in MODEL_IDS:
        summary=summaries[mid]
        ck=torch.load(args.input_root/"main"/f"{mid}_s42"/"best.pt",map_location="cpu",weights_only=True)
        if ck["spec_sha256"]!=summary["spec_sha256"] or ck["initial"]!=summary["initial"] or ck["val"]!=summary["best_validation"]:
            raise ValueError(f"{mid}: checkpoint payload mismatch.")
        model=build_model(mid,pretrained=False,seed=ref["seed"])
        model.load_state_dict(ck["model"],strict=True)
        del ck
        model=model.to(device=device,dtype=torch.float32).eval().requires_grad_(False)
        cases=[c for c in plan["cases"] if mid in c["models"]]
        maps={}
        matches=zero_count=0
        for c in cases:
            cid=c["case_id"];expect=c["models"][mid];label=c["label"]
            x=torch.from_numpy(normalize(images[cid],processor.config)).unsqueeze(0).to(device)
            raw,cam,zero,prob=compute_cam(model,x,label)
            if raw.shape!=(7,7):raise ValueError(f"{mid}: expected 7x7 target feature map, got {raw.shape}")
            pred=int(prob.argmax());match=pred==expect["pred"]
            matches+=int(match);zero_count+=int(zero)
            r={"case_id":cid,"pair":c["pair"],"model":mid,"path":c["path"],
               "true_label":label,"true_emotion":c["emotion"],"outcome":c["outcome"],
               "candidate_count":c["candidate_count"],"frozen_pred":expect["pred"],
               "frozen_pred_emotion":LABELS[expect["pred"]],"frozen_target_probability":expect["true_probability"],
               "frozen_confidence":expect["confidence"],"replay_pred":pred,"replay_pred_emotion":LABELS[pred],
               "replay_confidence":float(prob[pred]),"replay_target_probability":float(prob[label]),
               "prediction_match":match,"target_probability_abs_diff":abs(float(prob[label])-expect["true_probability"]),
               "zero_cam":bool(zero),"raw_cam_max":float(raw.max())}
            rows.append(r);results[(cid,mid)]={**r,"cam":cam}
            maps[cid+"__raw"]=raw;maps[cid+"__normalized"]=cam
        np.savez_compressed(work/(mid+"_maps.npz"),**maps)
        print(f"{mid} | {len(cases)} CAMs | replay match {matches}/{len(cases)} | zero maps {zero_count}",flush=True)
        del model,maps
        gc.collect()
        if device.type=="cuda":torch.cuda.empty_cache()
    if len(rows)!=2*len(plan["cases"]):raise ValueError("Incomplete CAM output.")
    write_csv(work/"gradcam_cases.csv",rows)
    write_csv(work/"gradcam_strata.csv",plan["strata"])
    write_json(work/"gradcam_plan.json",plan)
    render_all(work/"figures",plan,images,results)
    counts={mid:{"maps":sum(r["model"]==mid for r in rows),
                 "replay_mismatches":sum(r["model"]==mid and not r["prediction_match"] for r in rows),
                 "zero_maps":sum(r["model"]==mid and r["zero_cam"] for r in rows)} for mid in MODEL_IDS}
    write_json(work/"gradcam_summary.json",{
        "status":"complete","case_pairs":len(plan["cases"]),"cam_count":len(rows),
        "unique_image_paths":len(set(c["path"] for c in plan["cases"])),
        "plan_sha256":plan["plan_sha256"],"reference_sha256":ref["reference_sha256"],
        "manifest_sha256":manifest.sha256,"experiment_fingerprint":ref["experiment_fingerprint"],
        "selection_sha256":ref["selection_sha256"],"checkpoint_sha256":plan["checkpoint_sha256"],
        "pipeline":ref["pipeline"],"target":plan["target"],"target_layer":plan["target_layer"],
        "selection_rule":plan["selection_rule"],"feature_size":[7,7],"normalization":"ReLU then divide by own maximum; all-zero maps preserved",
        "replay":"single-image FP32; frozen test evaluation used batched FP32; discrepancies reported, never resample",
        "per_model":counts,"runtime":{"device":str(device),"device_name":torch.cuda.get_device_name(0) if device.type=="cuda" else platform.machine(),
            "python":platform.python_version(),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),
            "numpy":np.__version__,"opencv":cv2.__version__},
        "note":"Post-hoc qualitative explanation, not a test for causal importance or statistical significance. No training, TTA or test-driven model selection."
    })
    if args.out.exists():raise FileExistsError(args.out)
    shutil.move(str(work),str(args.out))
    print(f"COMPLETE: {args.out} | {len(plan['cases'])} case pairs, {len(rows)} Grad-CAM maps",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--input-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(p.parse_args())

if __name__=="__main__":main()
