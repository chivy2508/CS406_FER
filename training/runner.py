"""Stage runner: stage-best warm starts, global-best selection, exact epoch resume."""
import hashlib
import time
from pathlib import Path
import torch
from .engine import FocalLoss, make_scaler, train_epoch, validate
from .checkpoints import atomic_json, atomic_torch, atomic_copy, load_torch, write_history, cleanup_candidates
from .protocol import digest, sha_file


def state_hash(module):
    h = hashlib.sha256()
    for name, x in module.state_dict().items():
        x = x.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def scheduler_for(optimizer, epochs):
    # Decay every group's own LR to 10% of its initial rate (preserves LR ratios).
    import math
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda completed: .1 + .9 * (1 + math.cos(math.pi * min(completed, epochs) / epochs)) / 2
    )


def strictly_better(a, b):
    return b is None or a["macro_f1"] > b["macro_f1"]


def execute_run(model_builder, loaders, spec, run, device, *, resume=False, max_hours=None,
                log_every=100, stop_after_epochs=None):
    """Trainer accepts a factory to allow small CPU smoke fixtures without real weights.
    The public CLI always uses official ImageNet weights for new runs.
    """
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    spec_path, latest = run / "run_spec.json", run / "latest.pt"
    completed = run / "summary.json"
    config_hash = digest(spec)
    if completed.exists():
        raise FileExistsError(f"Run already completed: {run}. Do not overwrite.")
    if resume:
        saved_spec = __import__("json").loads(spec_path.read_text(encoding="utf-8"))
        if saved_spec != spec:
            raise ValueError("Resume configuration differs; use same model, manifest, pipeline, batch, seed and code.")
        if not latest.exists():
            raise FileNotFoundError(f"No epoch checkpoint in {run}; start a NEW run if first epoch never committed.")
        ck = load_torch(latest)
        if ck["spec_sha256"] != config_hash:
            raise ValueError("Checkpoint protocol mismatch.")
        model = model_builder(False).to(device)
        model.load_state_dict(ck["model"], strict=True)
        progress, initial = ck["progress"], ck["initial"]
        history = ck["history"]
        # Delete candidates left by an interrupted, uncommitted epoch, after reading latest.
        cleanup_candidates(run, {progress["global_best_path"], progress["stage_best_path"]})
        write_history(run / "history.csv", history)
    else:
        if spec_path.exists() or latest.exists() or any(run.iterdir()):
            raise FileExistsError(f"Run directory is not empty: {run}; use --resume or a new output root.")
        model = model_builder(True).to(device)
        initial = {"backbone_sha256": state_hash(model.backbone), "classifier_sha256": state_hash(model.classifier),
                   "weights_source": model.weights_source}
        atomic_json(spec_path, spec)
        ck, history = None, []
        progress = {"stage": 1, "stage_epoch": 0, "global_epoch": 0, "stage_finished": False,
                    "stage_best": None, "stage_best_path": None, "bad_epochs": 0,
                    "global_best": None, "global_best_path": None}
    settings = spec["training_settings"]
    epochs_per_stage = settings["epochs_per_stage"]
    criterion = FocalLoss(settings["focal_gamma"], settings["label_smoothing"])
    start, run_epoch_count = time.monotonic(), 0
    while progress["stage"] <= 3:
        stage = progress["stage"]
        if progress["stage_finished"]:
            if stage == 3:
                break
            # Start next stage from best model in previous stage, not last model.
            previous_best = load_torch(run / progress["stage_best_path"])
            model.load_state_dict(previous_best["model"], strict=True)
            del previous_best
            stage += 1
            progress.update(stage=stage, stage_epoch=0, stage_finished=False,
                            stage_best=None, stage_best_path=None, bad_epochs=0)
            ck = None
        model.set_stage(stage)
        optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=settings["weight_decay"])
        scheduler = scheduler_for(optimizer, epochs_per_stage[stage-1])
        scaler = make_scaler(spec["amp"])
        if ck is not None:
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            del ck
            ck = None
        print(f"Stage {stage} | trainable={model.parameter_summary()['trainable']:,} | max_epochs={epochs_per_stage[stage-1]}", flush=True)
        while not progress["stage_finished"]:
            epoch = progress["global_epoch"] + 1
            stage_epoch = progress["stage_epoch"] + 1
            current_lr = ";".join(f"{g['name']}={g['lr']:.8g}" for g in optimizer.param_groups)
            tm = train_epoch(model, loaders["train"], optimizer, scaler, criterion, device,
                             seed=spec["seed"], epoch=epoch, mixup_alpha=settings["mixup_alpha"] if stage in settings["mixup_stages"] else 0.0,
                             accumulation_steps=spec["accumulation_steps"], grad_clip=settings["grad_clip_norm"],
                             amp=spec["amp"], log_every=log_every)
            val = validate(model, loaders["val"], criterion, device, amp=spec["amp"])
            summary = {**val, "stage": stage, "stage_epoch": stage_epoch, "epoch": epoch}
            record = {"epoch": epoch, "stage": stage, "stage_epoch": stage_epoch, **tm,
                      "val_loss": val["loss"], "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
                      "val_macro_precision": val["macro_precision"], "val_macro_recall": val["macro_recall"],
                      "learning_rates": current_lr}
            history.append(record)
            improved_stage = strictly_better(summary, progress["stage_best"])
            improved_global = strictly_better(summary, progress["global_best"])
            if improved_stage or improved_global:
                candidate = f"candidate_s{stage}_e{epoch:04d}.pt"
                atomic_torch(run / candidate, {"model": model.state_dict(), "val": summary,
                                              "spec_sha256": config_hash, "initial": initial})
                if improved_stage:
                    progress["stage_best"], progress["stage_best_path"] = summary, candidate
                    progress["bad_epochs"] = 0
                if improved_global:
                    progress["global_best"], progress["global_best_path"] = summary, candidate
            if not improved_stage:
                progress["bad_epochs"] += 1
            progress.update(stage_epoch=stage_epoch, global_epoch=epoch,
                            stage_finished=(stage_epoch >= epochs_per_stage[stage-1] or
                                            progress["bad_epochs"] >= settings["patience"]))
            scheduler.step()
            # Atomic latest references only committed candidates; cleanup after commit.
            atomic_torch(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                  "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                                  "spec_sha256": config_hash, "initial": initial, "history": history,
                                  "progress": progress})
            cleanup_candidates(run, {progress["stage_best_path"], progress["global_best_path"]})
            write_history(run / "history.csv", history)
            print(f"epoch {epoch} | loss={tm['train_loss']:.4f} | val_acc={val['accuracy']:.4f} | "
                  f"val_macro_f1={val['macro_f1']:.4f} | best={progress['global_best']['macro_f1']:.4f}", flush=True)
            run_epoch_count += 1
            if (stop_after_epochs is not None and run_epoch_count >= stop_after_epochs or
                    max_hours is not None and (time.monotonic()-start)/3600 >= max_hours):
                if not (stage == 3 and progress["stage_finished"]):
                    print("PAUSED after committed epoch; resume with the same arguments and --resume.", flush=True)
                    return None
        del optimizer, scheduler, scaler
    best_path = run / "best.pt"
    atomic_copy(run / progress["global_best_path"], best_path)
    results = {"status": "complete", "spec": spec, "spec_sha256": config_hash, "initial": initial,
               "best_validation": progress["global_best"], "best_checkpoint": best_path.name,
               "best_checkpoint_sha256": sha_file(best_path), "epochs_completed": progress["global_epoch"]}
    atomic_json(completed, results)
    print(f"COMPLETE | best val Macro F1={results['best_validation']['macro_f1']:.4f} | {run}", flush=True)
    return results
