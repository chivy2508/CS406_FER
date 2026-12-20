"""Train one isolated pilot or main run. Test is neither loaded nor evaluated."""
import argparse
import json
import os
from pathlib import Path
import platform

# Deterministic cuBLAS setting before any CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torchvision
import numpy as np
import cv2
from src.manifest import read_manifest, EMOTIONS
from src.dataset import make_loaders
from models import build_model
from training.protocol import (PIPELINES, MODEL_IDS, load_protocol, sha_file,
                               experiment_fingerprint, read_selection, run_directory)
from training.runner import execute_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("pilot", "main"), required=True)
    p.add_argument("--model", choices=MODEL_IDS, default="M01")
    p.add_argument("--pipeline", choices=PIPELINES)
    p.add_argument("--selection", type=Path, default=Path("results/training/pilot_selection.json"))
    p.add_argument("--root", type=Path, default=Path("data/RAF-DB"))
    p.add_argument("--manifest", type=Path, default=Path("results/data/manifest.csv"))
    p.add_argument("--out-root", type=Path, default=Path("results/training"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--accumulation-steps", type=int)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--local-weights", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-hours", type=float)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--verify-files", action="store_true")
    args = p.parse_args()

    cfg = load_protocol()
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use a GPU notebook, or --device cpu for an explicitly chosen CPU experiment.")
    if args.max_hours is not None and args.max_hours <= 0:
        raise ValueError("--max-hours must be positive.")
    if args.seed < 0 or args.num_workers < 0 or args.log_every < 0:
        raise ValueError("Invalid seed, num_workers or log frequency.")
    batch_size = cfg["batch_size"] if args.batch_size is None else args.batch_size
    accumulation = cfg["accumulation_steps"] if args.accumulation_steps is None else args.accumulation_steps
    if batch_size < 2 or accumulation < 1:
        raise ValueError("Batch must be >=2; accumulation must be >=1.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Request deterministic kernels; not all CUDA/library combinations guarantee exact equality.
    torch.use_deterministic_algorithms(True, warn_only=True)

    manifest = read_manifest(args.root, args.manifest, verify_files=args.verify_files)
    if len(manifest.split("train")) % batch_size == 1:
        raise ValueError("Last train microbatch would have one image; choose another batch size (BatchNorm compatibility).")

    fingerprint = experiment_fingerprint()
    selection_sha = None
    if args.profile == "pilot":
        if args.model != cfg["pilot"]["model"] or args.seed != cfg["pilot"]["seed"] or not args.pipeline:
            raise ValueError("Pilot must use M01, seed=42, and one of P01–P04.")
        pipeline = args.pipeline
    else:
        if args.pipeline is not None:
            raise ValueError("Main pipeline must come from the validation selection lock, not --pipeline.")
        if args.seed not in cfg["main"]["seeds"]:
            raise ValueError("Main seed must be one of the prespecified seeds.")
        lock = read_selection(args.selection, manifest_hash=manifest.sha256, fingerprint=fingerprint)
        pipeline = lock["selected_pipeline"]
        selection_sha = lock["selection_sha256"]
    profile = cfg[args.profile]
    spec = {"profile": args.profile, "model": args.model, "pipeline": pipeline,
            "seed": args.seed, "manifest_sha256": manifest.sha256,
            "experiment_fingerprint": fingerprint, "selection_sha256": selection_sha,
            "label_order": list(EMOTIONS), "pretrained": True,
            "local_weights_sha256": sha_file(args.local_weights) if args.local_weights else None,
            "batch_size": batch_size, "accumulation_steps": accumulation, "num_workers": args.num_workers,
            "amp": device.type == "cuda" and not args.no_amp, "device_type": device.type,
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.machine(),
            "training_settings": {**{k: cfg[k] for k in ("weight_decay", "grad_clip_norm", "focal_gamma",
                                  "label_smoothing", "mixup_alpha", "mixup_stages", "scheduler")},
                                  "epochs_per_stage": profile["epochs_per_stage"], "patience": profile["patience"]}}
    run = run_directory(args.out_root, spec)
    # Catch accidental changes before paying for another GPU run. Model-specific
    # weights differ across backbones; initial shared weight hashes are recorded.
    excluded = {"pipeline"} if args.profile == "pilot" else {"model", "seed", "local_weights_sha256"}
    comparable = {k: v for k, v in spec.items() if k not in excluded}
    for previous in (args.out_root / args.profile).glob("*/run_spec.json"):
        prior = json.loads(previous.read_text(encoding="utf-8"))
        if {k: v for k, v in prior.items() if k not in excluded} != comparable:
            raise ValueError(f"Experiment settings differ from {previous}. Keep all runs comparable or use a new suite.")
    print(f"{args.profile} | {args.model} | {pipeline} | seed={args.seed} | {device} | "
          f"batch={batch_size} x {accumulation} | AMP={spec['amp']}\n"
          f"manifest={manifest.sha256}\nOutput={run}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    loaders = make_loaders(manifest, pipeline, seed=args.seed, batch_size=batch_size,
                           num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
                           include_test=False)

    def factory(new):
        return build_model(args.model, pretrained=new, seed=args.seed,
                           local_weights=args.local_weights if new else None)

    execute_run(factory, loaders, spec, run, device, resume=args.resume, max_hours=args.max_hours,
                log_every=args.log_every)


if __name__ == "__main__":
    main()
