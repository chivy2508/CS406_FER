"""Run real-data smoke tests; no model weights or training required."""
import argparse
import json
from pathlib import Path

import torch

from src.dataset import make_loaders
from src.manifest import read_manifest
from src.preprocessing import PIPELINES


def check(manifest, batch_size=8, num_workers=0, seed=42):
    checks = []
    reference_labels = None
    for p in PIPELINES:
        loaders = make_loaders(manifest, p, seed=seed, batch_size=batch_size, num_workers=num_workers)
        assert set(loaders) == {"train", "val"}
        train_loader, val_loader = loaders["train"], loaders["val"]
        x, y = next(iter(train_loader))
        v, labels = next(iter(val_loader))
        for images, targets in [(x, y), (v, labels)]:
            assert images.ndim == 4 and tuple(images.shape[1:]) == (3, 224, 224)
            assert images.dtype == torch.float32 and torch.isfinite(images).all()
            assert targets.dtype == torch.int64 and ((targets >= 0) & (targets < 7)).all()
        if reference_labels is None:
            reference_labels = y.clone()
        else:
            assert torch.equal(y, reference_labels), "Paired pipelines must receive same first-batch labels"
        v2, labels2 = next(iter(val_loader))
        assert torch.equal(v, v2) and torch.equal(labels, labels2), "Validation is not deterministic."
        dataset = train_loader.dataset
        x0, _ = dataset[0]
        x0_repeat, _ = dataset[0]
        assert torch.equal(x0, x0_repeat), "Train augmentation not reproducible within epoch."
        dataset.set_epoch(1)
        x1, _ = dataset[0]
        assert not torch.equal(x0, x1), "Augmentation appears identical across epochs."
        checks.append({"pipeline": p, "train_shape": list(x.shape), "val_shape": list(v.shape),
                       "train_dtype": str(x.dtype), "validation_deterministic": True,
                       "same_epoch_reproducible": True, "augmentation_changes_with_epoch": True})
        print(f"{p}: PASS — train {tuple(x.shape)}, val {tuple(v.shape)}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/RAF-DB"))
    parser.add_argument("--manifest", type=Path, default=Path("results/data/manifest.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/checks/phase2_pipeline_check.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--verify-files", action="store_true", help="Verify SHA256 for all images, not just paths.")
    args = parser.parse_args()
    manifest = read_manifest(args.root, args.manifest, verify_files=args.verify_files)
    result = {"manifest_sha256": manifest.sha256, "all_file_hashes_verified": args.verify_files,
              "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available(),
              "checks": check(manifest, args.batch_size, args.num_workers)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS: four pipelines; matching train shuffle, deterministic validation, finite tensors.")
    print(f"CUDA available: {result['cuda_available']}")


if __name__ == "__main__":
    main()
