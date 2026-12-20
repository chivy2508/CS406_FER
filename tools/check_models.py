"""Architecture smoke tests: all six configurations, no pretrained download or RAF-DB required."""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import platform

import torch
import torchvision
from torch import nn

from models import MODEL_IDS, build_model


def state_hash(module):
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        cpu = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def assert_gradients(model):
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen parameter unexpectedly has gradient: {name}"
        else:
            assert p.grad is not None, f"Missing gradient: {name}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite gradient: {name}"


def check_model(model_id, device="cpu", seed=42, batch_size=2,
                image_size=224, full_backward=False, backward_size=64):
    if batch_size < 2 or image_size < 32 or image_size % 32 or backward_size < 32 or backward_size % 32:
        raise ValueError("Use batch_size >=2 and image sizes >=32 divisible by 32.")
    model = build_model(model_id, pretrained=False, seed=seed).to(device)
    initial_backbone = state_hash(model.backbone)
    initial_head = state_hash(model.classifier)
    summary = model.parameter_summary()
    rng = torch.Generator().manual_seed(seed + 999)
    x = torch.randn(batch_size, 3, image_size, image_size, generator=rng).to(device)
    y = torch.arange(batch_size, device=device, dtype=torch.long) % 7
    model.eval()
    with torch.inference_mode():
        f = model.extract_features(x)
        refined = model.attention(f)
        logits = model(x)
        assert tuple(f.shape) == (batch_size, model.feature_channels, image_size // 32, image_size // 32)
        assert refined.shape == f.shape
        assert tuple(logits.shape) == (batch_size, 7) and torch.isfinite(logits).all()
        if model.with_cbam:
            o, cm, sm = model.attention.forward_with_masks(f)
            assert o.shape == f.shape
            assert cm.shape == (batch_size, model.feature_channels, 1, 1)
            assert sm.shape == (batch_size, 1, f.shape[-2], f.shape[-1])
            assert ((cm >= 0) & (cm <= 1)).all() and ((sm >= 0) & (sm <= 1)).all()
        else:
            assert torch.equal(f, refined)
    feature_shape, logits_shape = list(f.shape), list(logits.shape)
    del f, refined, logits

    # Stage 1 synthetic optimization step checks classifier/CBAM gradient and frozen state;
    # no actual data or training claims.
    stages = {}
    model.set_stage(1)
    model.train()
    assert not model.backbone.training
    assert all(not p.requires_grad for p in model.backbone.parameters())
    optimizer = torch.optim.AdamW(model.optimizer_groups(), weight_decay=1e-4)
    optimizer.zero_grad(set_to_none=True)
    loss = nn.CrossEntropyLoss()(model(x), y)
    assert torch.isfinite(loss)
    loss.backward()
    assert_gradients(model)
    optimizer.step()
    assert state_hash(model.backbone) == initial_backbone, "Frozen backbone weights/buffers changed."
    assert state_hash(model.classifier) != initial_head, "No classifier update after optimizer.step."
    stages["1"] = {"trainable": model.parameter_summary()["trainable"], "backward_checked": True,
                   "frozen_backbone_unchanged": True}
    del optimizer, loss, x

    # Stage2/3 state + optimizer group coverage; optional real gradients at smaller input.
    x_small = torch.randn(batch_size, 3, backward_size, backward_size, generator=rng).to(device)
    for stage in (2, 3):
        model.set_stage(stage)
        model.train()
        tail = model.settings["stage2_unfreeze_last"]
        modules = list(model.backbone.children())
        if stage == 2:
            frozen = modules[:-tail]
            unfrozen = modules[-tail:]
        else:
            frozen, unfrozen = [], modules
        for module in frozen:
            assert not module.training and all(not p.requires_grad for p in module.parameters())
        for module in unfrozen:
            assert module.training and all(p.requires_grad for p in module.parameters())
        groups = model.optimizer_groups()
        stages[str(stage)] = {"trainable": model.parameter_summary()["trainable"],
                              "backward_checked": bool(full_backward),
                              "lr_groups": {g["name"]: g["lr"] for g in groups}}
        if full_backward:
            # Verify frozen prefixes, including BatchNorm running statistics.
            before = [state_hash(m) for m in frozen]
            loss = nn.CrossEntropyLoss()(model(x_small), y)
            assert torch.isfinite(loss)
            loss.backward()
            assert_gradients(model)
            assert [state_hash(m) for m in frozen] == before
            del loss
        model.zero_grad(set_to_none=True)
        del groups
    assert stages["1"]["trainable"] < stages["2"]["trainable"] < stages["3"]["trainable"] == summary["total"]
    result = {
        "model_id": model_id, "backbone": model.backbone_name, "cbam": model.with_cbam,
        "weights_source": model.weights_source, "feature_shape": feature_shape, "logits_shape": logits_shape,
        "parameters": summary, "stages": stages, "backbone_initial_sha256": initial_backbone,
        "classifier_initial_sha256": initial_head, "status": "PASS"
    }
    del model, x_small, y
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def check_pairs(results):
    by_id = {r["model_id"]: r for r in results}
    deltas = []
    for i in range(0, 6, 2):
        a, b = MODEL_IDS[i:i+2]
        if a not in by_id or b not in by_id:
            continue
        ra, rb = by_id[a], by_id[b]
        assert ra["backbone_initial_sha256"] == rb["backbone_initial_sha256"], "Paired backbone init differs."
        assert ra["classifier_initial_sha256"] == rb["classifier_initial_sha256"], "Paired head init differs."
        pa, pb = ra["parameters"], rb["parameters"]
        assert pa["backbone"] == pb["backbone"] and pa["classifier"] == pb["classifier"]
        assert pa["cbam"] == 0 and pb["total"] - pa["total"] == pb["cbam"]
        for stage in ("1", "2", "3"):
            assert rb["stages"][stage]["trainable"] - ra["stages"][stage]["trainable"] == pb["cbam"]
        deltas.append({"backbone": ra["backbone"], "baseline": a, "attention": b,
                       "baseline_params": pa["total"], "cbam_params": pb["total"],
                       "additional_params": pb["cbam"],
                       "overhead_percent": 100 * pb["cbam"] / pa["total"],
                       "paired_initialization_verified": True})
    return deltas


def save_outputs(out, results, pairs, metadata):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "architecture_check.json").write_text(json.dumps({**metadata, "models": results, "pairs": pairs},
                                                           indent=2) + "\n", encoding="utf-8")
    rows = [{"model": r["model_id"], "backbone": r["backbone"], "cbam": r["cbam"],
             "total_params": r["parameters"]["total"], "backbone_params": r["parameters"]["backbone"],
             "classifier_params": r["parameters"]["classifier"], "cbam_params": r["parameters"]["cbam"],
             **{f"stage_{s}_trainable": r["stages"][s]["trainable"] for s in ("1", "2", "3")}}
            for r in results]
    with (out / "model_parameters.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if pairs:
        with (out / "cbam_overhead.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [x["backbone"].replace("efficientnet_b2","EfficientNet-B2").replace("convnext_tiny","ConvNeXt-Tiny").replace("convnext_small","ConvNeXt-Small") for x in pairs]
        v0 = [x["baseline_params"] / 1e6 for x in pairs]
        v1 = [x["cbam_params"] / 1e6 for x in pairs]
        y = list(range(len(pairs)))
        fig, (ax, extra) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.9, 1]})
        b0 = ax.barh([i-.18 for i in y], v0, height=.32, color="#476C92", label="Baseline")
        b1 = ax.barh([i+.18 for i in y], v1, height=.32, color="#87B4D8", label="+ CBAM")
        ax.bar_label(b0, fmt="%.3f M", padding=3, fontsize=9)
        ax.bar_label(b1, fmt="%.3f M", padding=3, fontsize=9)
        ax.set_yticks(y, names); ax.set_xlim(0, max(v1)*1.25); ax.set_ylim(len(y)-.5, -.5)
        ax.set_title("Total parameters"); ax.set_xlabel("Millions"); ax.legend(loc="upper right", frameon=False)
        bars = extra.barh(y, [x["overhead_percent"] for x in pairs], height=.42, color="#407D6E")
        extra.bar_label(bars, labels=[f"{x['overhead_percent']:.2f}%\n(+{x['additional_params']:,})" for x in pairs],
                        padding=4, fontsize=9)
        extra.tick_params(axis="y", labelleft=False, left=False)
        extra.set_xlim(0, max(x["overhead_percent"] for x in pairs)*1.5)
        extra.set_xlabel("Added parameters (%)"); extra.set_title("CBAM parameter overhead")
        for axis in (ax, extra): axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("FER architectures — exact counts with 7-class heads", fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out / f"model_parameters.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["all", *MODEL_IDS], default="all")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--full-backward", action="store_true")
    p.add_argument("--backward-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("results/models"))
    args = p.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable.")
    torch.set_num_threads(max(1, args.threads))
    ids = MODEL_IDS if args.model == "all" else (args.model,)
    results = []
    for m in ids:
        row = check_model(m, device=device, batch_size=args.batch_size, image_size=args.image_size,
                          full_backward=args.full_backward, backward_size=args.backward_size)
        print(f"{m}: PASS | feature={row['feature_shape']} | logits={row['logits_shape']} | "
              f"params={row['parameters']['total']:,}", flush=True)
        results.append(row)
    pairs = check_pairs(results)
    metadata = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                "python": platform.python_version(), "device": device, "seed": 42,
                "input_size": args.image_size, "stage2_3_backward_size": args.backward_size if args.full_backward else None,
                "note": "Synthetic tensor smoke test, randomized weights; no FER training or accuracy measurement."}
    save_outputs(args.out, results, pairs, metadata)
    for pair in pairs:
        print(f"{pair['baseline']}/{pair['attention']}: identical shared initialization; "
              f"+{pair['additional_params']:,} parameters (+{pair['overhead_percent']:.2f}%)")
    print(f"PASS: architecture checks; results in {args.out}")


if __name__ == "__main__":
    main()
