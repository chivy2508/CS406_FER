"""Evaluate all six frozen best checkpoints once on the official RAF-DB test set."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import platform
import tempfile
import time
import shutil

from evaluation.guard import HERE,LABELS,TEST_COUNTS,load_reference,validate_suite
from training.protocol import MODEL_IDS,experiment_fingerprint,read_selection,sha_file
from src.manifest import read_manifest

def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def preflight(root, manifest_path, input_root):
    ref=load_reference()
    fingerprint=experiment_fingerprint()
    if fingerprint!=ref["experiment_fingerprint"]:
        raise ValueError("Phase 1–4 source fingerprint differs from actual training. Use the original Kaggle code dataset.")
    manifest=read_manifest(root,manifest_path)
    lock=read_selection(HERE/"pilot_selection.json",manifest_hash=manifest.sha256,fingerprint=fingerprint)
    if lock["selection_sha256"]!=ref["selection_sha256"] or manifest.sha256!=ref["manifest_sha256"]:
        raise ValueError("Frozen manifest or pilot selection changed.")
    samples=manifest.split("test")
    counts=Counter(s.label for s in samples)
    if tuple(counts[i] for i in range(7))!=TEST_COUNTS:
        raise ValueError("Official held-out class counts differ.")
    summaries=validate_suite(input_root,ref)
    print("PASS: all six complete runs / specs / best.pt SHA256 / paired initialization",flush=True)
    # Verify actual held-out image bytes once, before evaluation; never modify the dataset.
    for i,s in enumerate(samples,1):
        if sha_file(manifest.image_path(s))!=s.sha256:
            raise ValueError(f"Test image checksum mismatch: {s.path}")
        if i%500==0:print(f"Verified {i}/{len(samples)} test images",flush=True)
    print(f"PASS: {len(samples)} test images; manifest={manifest.sha256}",flush=True)
    return ref,manifest,summaries

def evaluate(args):
    ref,manifest,summaries=preflight(args.root,args.manifest,args.input_root)
    if args.check_only:
        print("CHECK ONLY: no model inference, no test metrics produced.")
        return
    import numpy as np
    import torch
    import torchvision
    import cv2
    from torch.utils.data import DataLoader
    from models import build_model
    from src.dataset import RAFDBDataset
    from evaluation.metrics import classification_metrics
    from evaluation.report import save_csv,plot_and_tables
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable.")
    # Prespecified single-image inference, no TTA, no optimization, uniform FP32 for all models.
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_float32_matmul_precision("highest")
    if device.type=="cuda":
        torch.backends.cudnn.allow_tf32=False
    dataset=RAFDBDataset(manifest,"test",ref["pipeline"],seed=ref["seed"])
    loader=DataLoader(dataset,batch_size=args.batch_size,num_workers=args.num_workers,shuffle=False,
                      drop_last=False,pin_memory=device.type=="cuda",persistent_workers=False)
    expected=np.array([s.label for s in dataset.samples],dtype=np.int64)
    out=args.out
    if out.exists():raise FileExistsError(f"Output exists: {out}; choose a new output directory.")
    out.parent.mkdir(parents=True,exist_ok=True)
    # Publish only after each model and suite-level report have succeeded.
    work=Path(tempfile.mkdtemp(prefix=out.name+"_inprogress_",dir=out.parent))
    print(f"Output staging: {work}",flush=True)
    runtime={"device":str(device),"device_name":torch.cuda.get_device_name(0) if device.type=="cuda" else platform.machine(),
             "torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"python":platform.python_version(),
             "numpy":np.__version__,"opencv":cv2.__version__,"precision":"float32","batch_size":args.batch_size,"num_workers":args.num_workers,
             "tta":False,"training":False,"scope":"official_test","n":len(expected)}
    records={}
    for mid in MODEL_IDS:
        summary=summaries[mid]
        path=args.input_root/"main"/f"{mid}_s42"/"best.pt"
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck["spec_sha256"]!=summary["spec_sha256"] or ck["initial"]!=summary["initial"] or ck["val"]!=summary["best_validation"]:
            raise ValueError(f"{mid}: checkpoint payload differs from summary.")
        model=build_model(mid,pretrained=False,seed=ref["seed"])
        model.load_state_dict(ck["model"],strict=True)
        del ck
        model=model.to(device=device,dtype=torch.float32).eval()
        params=model.parameter_summary()["total"]
        t0=time.perf_counter()
        ys=[]; logits_all=[]
        with torch.inference_mode():
            for images,labels in loader:
                logits=model(images.to(device,dtype=torch.float32,non_blocking=True))
                if logits.ndim!=2 or logits.shape!=(len(labels),7) or not torch.isfinite(logits).all():
                    raise FloatingPointError(f"{mid}: invalid logits.")
                ys.extend(labels.tolist());logits_all.append(logits.float().cpu().numpy())
        if device.type=="cuda":torch.cuda.synchronize()
        seconds=time.perf_counter()-t0
        truth=np.asarray(ys,dtype=np.int64);logits=np.concatenate(logits_all)
        if not np.array_equal(truth,expected):raise ValueError(f"{mid}: test order or labels differ.")
        pred=logits.argmax(axis=1)
        shifted=logits-logits.max(axis=1,keepdims=True);prob=np.exp(shifted);prob/=prob.sum(axis=1,keepdims=True)
        if not np.isfinite(prob).all():raise FloatingPointError(f"{mid}: invalid probabilities.")
        test=classification_metrics(truth,pred)
        record={"model":mid,"architecture":model.backbone_name,"cbam":model.with_cbam,"parameters":params,
                "checkpoint_sha256":summary["best_checkpoint_sha256"],"validation":summary["best_validation"],
                "test":test,"evaluation_seconds":seconds}
        records[mid]=record
        folder=work/mid;folder.mkdir()
        write_json(folder/"test_metrics.json",record)
        rows=[]
        for i,s in enumerate(dataset.samples):
            rows.append({"path":s.path,"true_label":int(truth[i]),"true_emotion":LABELS[truth[i]],"predicted_label":int(pred[i]),"predicted_emotion":LABELS[pred[i]],
                         "correct":int(truth[i]==pred[i]),"confidence":float(prob[i,pred[i]]),
                         **{f"prob_{c}":float(prob[i,j]) for j,c in enumerate(LABELS)}})
        save_csv(folder/"test_predictions.csv",rows)
        print(f"{mid} | test accuracy={test['accuracy']:.4f} | macro_f1={test['macro_f1']:.4f} | {test['n']} samples",flush=True)
        del model,logits_all,logits,prob,rows
        gc.collect()
        if device.type=="cuda":torch.cuda.empty_cache()
    plot_and_tables(work,records)
    write_json(work/"evaluation_summary.json",{"status":"complete","protocol":runtime,"reference_sha256":ref["reference_sha256"],
        "manifest_sha256":manifest.sha256,"experiment_fingerprint":ref["experiment_fingerprint"],"selection_sha256":ref["selection_sha256"],
        "label_order":list(LABELS),"test_counts":dict(zip(LABELS,TEST_COUNTS)),"models":records,
        "note":"No model selection or training on test; descriptive one-seed comparisons. Validation used training-time precision; test uses common FP32. Evaluation seconds include loader/preprocessing and are not controlled inference latency."})
    if out.exists():raise FileExistsError(out)
    shutil.move(str(work),str(out))
    print(f"COMPLETE: {out} | all six evaluated on {len(expected)} test images",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--input-root",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("results/test_evaluation"))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--check-only",action="store_true")
    a=p.parse_args()
    if a.batch_size<1 or a.num_workers<0:p.error("Invalid batch size/workers.")
    evaluate(a)

if __name__=="__main__":main()
