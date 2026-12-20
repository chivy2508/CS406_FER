"""Benchmark the exact six Phase 5 checkpoints on one GPU using fixed RAF-DB train inputs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
from collections import defaultdict

from efficiency.reference import load_benchmark_reference,PAIRS
from efficiency.measure import count_macs,measure_block,summarize_times
from efficiency.report import save_csv,paired_deltas,plot_report
from evaluation.guard import HERE,load_reference,validate_suite
from training.protocol import MODEL_IDS,experiment_fingerprint,read_selection
from src.manifest import read_manifest,read_rgb

ROUNDS=(MODEL_IDS,tuple(reversed(MODEL_IDS)),MODEL_IDS[2:]+MODEL_IDS[:2])
WARMUP=30
REPS={1:100,16:50}

def save_json(path,doc):
    Path(path).write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def preflight(a):
    ref=load_reference();lock=load_benchmark_reference()
    fp=experiment_fingerprint()
    if fp!=ref["experiment_fingerprint"]:raise ValueError("Original training source required.")
    manifest=read_manifest(a.root,a.manifest)
    sel=read_selection(HERE/"pilot_selection.json",manifest_hash=manifest.sha256,fingerprint=fp)
    if manifest.sha256!=ref["manifest_sha256"] or sel["selection_sha256"]!=ref["selection_sha256"]:
        raise ValueError("Manifest or selection mismatch.")
    summaries=validate_suite(a.input_root,ref)
    print("PASS: six frozen checkpoints and Phase 5 test metrics",flush=True)
    return ref,lock,manifest,summaries

def select_workload(manifest):
    return sorted(manifest.split("train"),key=lambda s:(hashlib.sha256(("42|benchmark|"+s.path).encode()).hexdigest(),s.path))[:16]

def load_model(mid,a,ref,summary,device):
    import torch
    from models import build_model
    path=a.input_root/"main"/f"{mid}_s42"/"best.pt"
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["spec_sha256"]!=summary["spec_sha256"] or ck["initial"]!=summary["initial"] or ck["val"]!=summary["best_validation"]:
        raise ValueError(f"{mid}: checkpoint payload mismatch.")
    model=build_model(mid,pretrained=False,seed=ref["seed"])
    model.load_state_dict(ck["model"],strict=True)
    del ck
    return model.to(device=device,dtype=torch.float32).eval().requires_grad_(False),path

def verify_pair_costs(rows):
    by={r["model"]:r for r in rows}
    for a,b in PAIRS:
        x,y=by[a],by[b];c=1408 if a=="M01" else 768;h=c//16
        expected_params=2*c*h+98
        expected_macs=4*c*h+98*49
        if x["cbam_parameters"]!=0 or y["cbam_parameters"]!=expected_params or y["parameters"]-x["parameters"]!=expected_params:
            raise ValueError(f"{a}/{b}: unexpected CBAM params.")
        if x["attention_macs"]!=0 or y["attention_macs"]!=expected_macs or y["macs"]-x["macs"]!=expected_macs:
            raise ValueError(f"{a}/{b}: unexpected CBAM MAC count (check shared MLP calls).")

def run(a):
    import numpy as np
    import torch
    import torchvision
    import cv2
    from src.preprocessing import ImageProcessor,normalize
    if a.out.exists():raise FileExistsError(f"Output exists: {a.out}")
    if not torch.cuda.is_available():raise RuntimeError("Enable one CUDA GPU.")
    device=torch.device("cuda:0")
    torch.cuda.set_device(device)
    ref,lock,manifest,summaries=preflight(a)
    samples=select_workload(manifest)
    if len(samples)!=16:raise ValueError("Not enough train inputs.")
    proc=ImageProcessor(ref["pipeline"])
    array=np.stack([normalize(proc(read_rgb(manifest,s,verify=True)),proc.config) for s in samples])
    if array.shape!=(16,3,224,224) or not np.isfinite(array).all():raise ValueError("Invalid input tensor.")
    workload_sha=hashlib.sha256(array.tobytes()).hexdigest()
    inputs=torch.from_numpy(array).to(device)
    batches={1:inputs[:1],16:inputs}
    print("PASS: same 16 verified RAF-DB train images, preloaded GPU FP32",flush=True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    a.out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=a.out.name+"_inprogress_",dir=a.out.parent))
    print(f"Output staging: {work}",flush=True)
    save_json(work/"workload.json",{"source_split":"train","rule":"minimum SHA256 rank of 42|benchmark|path",
          "pipeline":ref["pipeline"],"size":[16,3,224,224],"tensor_sha256":workload_sha,
          "batch1_path":samples[0].path,"samples":[{"path":s.path,"sha256":s.sha256} for s in samples]})
    costs={};raw=[];blocks=[];collected=defaultdict(list);mac_detail=[]
    for round_no,order in enumerate(ROUNDS,1):
        print(f"ROUND {round_no}/{len(ROUNDS)} | {' '.join(order)}",flush=True)
        for mid in order:
            model,path=load_model(mid,a,ref,summaries[mid],device)
            artifact=lock["models"][mid]
            ps=model.parameter_summary()
            if ps["total"]!=artifact["parameters"] or model.backbone_name!=artifact["architecture"] or model.with_cbam!=artifact["cbam"]:
                raise ValueError(f"{mid}: architecture mismatch.")
            if round_no==1:
                mac=count_macs(model,batches[1])
                costs[mid]={"model":mid,"architecture":artifact["architecture"],"cbam":artifact["cbam"],
                    "parameters":ps["total"],"backbone_parameters":ps["backbone"],"classifier_parameters":ps["classifier"],
                    "cbam_parameters":ps["cbam"],"macs":mac["total"],"backbone_macs":mac["backbone"],
                    "classifier_macs":mac["classifier"],"attention_macs":mac["attention"],
                    "conv_linear_flops_approx":2*mac["total"],"checkpoint_bytes":path.stat().st_size,
                    "state_tensor_bytes":sum(t.numel()*t.element_size() for t in model.state_dict().values()),
                    "checkpoint_sha256":artifact["checkpoint_sha256"],"test_accuracy":artifact["test_accuracy"],
                    "test_macro_f1":artifact["test_macro_f1"]}
                mac_detail.extend({"model":mid,**r} for r in mac["modules"])
                print(f"{mid}: {ps['total']:,} parameters | {mac['total']:,} Conv/Linear MACs",flush=True)
            sizes=(1,16) if round_no%2 else (16,1)
            for bs in sizes:
                times,memory=measure_block(model,batches[bs],WARMUP,REPS[bs])
                collected[mid,bs].extend(times)
                stats=summarize_times(times,bs)
                blocks.append({"model":mid,"round":round_no,"batch_size":bs,**stats,**memory})
                raw.extend({"model":mid,"round":round_no,"batch_size":bs,"iteration":i,"gpu_ms":ms}
                           for i,ms in enumerate(times,1))
                print(f"{mid} | batch={bs} | median={stats['median_ms']:.3f} ms | {stats['images_per_second']:.2f} img/s",flush=True)
            del model
            gc.collect();torch.cuda.empty_cache()
    rows=[]
    for mid in MODEL_IDS:
        row=costs[mid].copy()
        for bs in (1,16):
            stats=summarize_times(collected[mid,bs],bs)
            if stats["n"]!=len(ROUNDS)*REPS[bs]:raise ValueError("Missing timing samples.")
            row.update({f"b{bs}_{k}":v for k,v in stats.items()})
            mem=[b for b in blocks if b["model"]==mid and b["batch_size"]==bs]
            row[f"b{bs}_peak_mib"]=max(b["peak_allocated_bytes"] for b in mem)/2**20
            row[f"b{bs}_additional_peak_mib"]=max(b["additional_peak_allocated_bytes"] for b in mem)/2**20
        rows.append(row)
    verify_pair_costs(rows)
    if len(raw)!=len(MODEL_IDS)*len(ROUNDS)*sum(REPS.values()) or len(blocks)!=36:
        raise ValueError("Incomplete benchmark.")
    save_csv(work/"benchmark_summary.csv",rows)
    save_csv(work/"paired_cbam_deltas.csv",paired_deltas(rows))
    save_csv(work/"timing_samples.csv",raw)
    save_csv(work/"timing_blocks.csv",blocks)
    save_csv(work/"macs_by_module.csv",mac_detail)
    save_json(work/"frozen_test.json",lock)
    plot_report(work/"figures",rows)
    prop=torch.cuda.get_device_properties(device)
    runtime={"device":str(device),"device_name":prop.name,"device_total_memory_bytes":prop.total_memory,
             "visible_cuda_devices":torch.cuda.device_count(),"precision":"float32","torch":str(torch.__version__),
             "torchvision":str(torchvision.__version__),"cuda_version":torch.version.cuda,"cudnn_version":torch.backends.cudnn.version(),
             "python":platform.python_version(),"numpy":np.__version__,"opencv":cv2.__version__}
    save_json(work/"benchmark_summary.json",{"status":"complete","models":rows,"reference_sha256":ref["reference_sha256"],
        "manifest_sha256":manifest.sha256,"experiment_fingerprint":ref["experiment_fingerprint"],
        "selection_sha256":ref["selection_sha256"],"benchmark_reference_sha256":lock["benchmark_reference_sha256"],
        "workload_sha256":workload_sha,"runtime":runtime,
        "protocol":{"round_orders":[list(o) for o in ROUNDS],"warmup_per_block":WARMUP,"reps_per_round":REPS,
                    "batch_sizes":[1,16],"input_shape":[3,224,224],"timing":"CUDA event elapsed, synchronize each forward",
                    "inference_mode":True,"tta":False,"amp":False,"tf32":False,"cudnn_benchmark":False,
                    "cudnn_deterministic":True,"deterministic_warn_only":True,
                    "latency_scope":"GPU forward only, excludes decode/preprocessing, H2D/D2H, postprocess and model loading",
                    "throughput":"images per second from sum of measured GPU forward intervals, not end-to-end",
                    "memory_scope":"PyTorch peak allocated memory (model, inputs and activations); excludes CUDA context and other processes",
                    "mac_scope":"Conv2d and Linear only, all executions including shared layers; excludes bias, norms, pools, activations and elementwise operations; FLOPs approx=2*MACs"},
        "sample_count":len(raw),"block_count":len(blocks),"note":"Descriptive timing, one physical GPU/session; thermal and host scheduling effects remain. No training or test resampling."})
    if a.out.exists():raise FileExistsError(a.out)
    shutil.move(str(work),str(a.out))
    print(f"COMPLETE: {a.out} | 6 models | {len(raw)} measured forward passes",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","manifest","input-root","out"):p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
