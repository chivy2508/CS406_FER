"""RAF-DB Basic Expression: verify images and freeze a shared split manifest."""
import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiments.json"
EMOTIONS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
# Preserve the label order used by the CS338 source.
RAF_TO_INDEX = {"1": 6, "2": 2, "3": 1, "4": 3, "5": 5, "6": 0, "7": 4}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover(root):
    """Return (layout, [(split, path, raw_label), ...]). Paths are root-relative."""
    if not root.is_dir():
        raise ValueError(f"Dataset not found: {root}")
    candidates = [p for p in (root, root / "DATASET") if
                  (p / "train").is_dir() and (p / "test").is_dir()]
    label_files = [p for p in (root / "EmoLabel" / "list_patition_label.txt",
                              root / "list_patition_label.txt") if p.is_file()]
    if len(candidates) + bool(label_files) != 1 or len(label_files) > 1:
        raise ValueError("Expected exactly one layout: train/test/1..7 OR "
                         "EmoLabel/list_patition_label.txt with aligned images.")
    records = []
    if candidates:
        base = candidates[0]
        for split in ("train", "test"):
            directory = base / split
            unexpected = {p.name for p in directory.iterdir() if p.is_dir() and not p.name.startswith(".")} - set(RAF_TO_INDEX)
            if unexpected:
                raise ValueError(f"Unexpected classes in {directory}: {sorted(unexpected)}")
            for raw in RAF_TO_INDEX:
                folder = directory / raw
                if not folder.is_dir():
                    raise ValueError(f"Missing class folder: {folder}")
                images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
                if not images:
                    raise ValueError(f"Empty class: {folder}")
                for p in images:
                    records.append((split, p, raw))
        layout = "numeric_folders"
    else:
        aligned = [p for p in (root / "Image" / "aligned", root / "aligned") if p.is_dir()]
        if len(aligned) != 1:
            raise ValueError("Expected exactly one aligned image directory.")
        for lineno, line in enumerate(label_files[0].read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"Invalid annotation line {lineno}")
            filename, raw = fields
            if Path(filename).name != filename or raw not in RAF_TO_INDEX:
                raise ValueError(f"Invalid filename/label at line {lineno}")
            stem = Path(filename).stem
            split = stem.split("_", 1)[0]
            if split not in ("train", "test"):
                raise ValueError(f"Invalid official split at line {lineno}")
            p = aligned[0] / (stem.removesuffix("_aligned") + "_aligned" + Path(filename).suffix)
            records.append((split, p, raw))
        layout = "official_aligned"
    return layout, sorted(records, key=lambda v: (v[0], v[1].relative_to(root).as_posix()))


def audit_and_split(root, fraction=0.1, seed=42, allow_nonstandard_counts=False):
    root = Path(root).resolve()
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    layout, records = discover(root)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))["dataset"]
    official = Counter(v[0] for v in records)
    expected = {"train": config["expected_official_train"], "test": config["expected_official_test"]}
    if dict(official) != expected and not allow_nonstandard_counts:
        raise ValueError(f"Official count mismatch: found {dict(official)}, expected {expected}. "
                         "Check dataset completeness; --allow-nonstandard-counts is for fixture/debug only.")
    rows = []
    seen = set()
    hashes = defaultdict(list)
    for split, path, raw in records:
        relative = path.relative_to(root).as_posix()
        if relative in seen or not path.resolve().is_relative_to(root):
            raise ValueError(f"Repeated or out-of-root sample: {relative}")
        seen.add(relative)
        try:
            payload = path.read_bytes()
            with Image.open(io.BytesIO(payload)) as im:
                im.verify()
            with Image.open(io.BytesIO(payload)) as im:
                im.load()
                w, h = im.size
                # Decoded RGB catches exact pixel duplicates encoded with different metadata.
                rgb = im.convert("RGB")
                pixel_hash = hashlib.sha256(f"{w}x{h}:".encode() + rgb.tobytes()).hexdigest()
            digest = hashlib.sha256(payload).hexdigest()
        except Exception as exc:
            raise ValueError(f"Missing/corrupt image {relative}: {exc}") from exc
        label = RAF_TO_INDEX[raw]
        row = {"path": relative, "official_split": split, "split": split, "raf_label": int(raw),
               "label": label, "emotion": EMOTIONS[label], "width": w, "height": h,
               "sha256": digest, "pixel_sha256": pixel_hash}
        rows.append(row)
        hashes[pixel_hash].append(row)
    for split in ("train", "test"):
        if {r["label"] for r in rows if r["split"] == split} != set(range(7)):
            raise ValueError(f"Missing one or more classes in {split}")
    # Do not silently delete official samples. Stop on leakage or conflicting labels.
    duplicates = [group for group in hashes.values() if len(group) > 1]
    for group in duplicates:
        if len({r["official_split"] for r in group}) > 1 or len({r["label"] for r in group}) > 1:
            raise ValueError(f"Duplicate pixels across official splits or conflicting labels: {[r['path'] for r in group]}")
    
    training = [r for r in rows if r["official_split"] == "train"]

    # Group-aware Stratified Split
    groups = defaultdict(list)

    for row in training:
        groups[row["pixel_sha256"]].append(row)

    group_keys = sorted(groups.keys())
    group_labels = [groups[key][0]["label"] for key in group_keys]

    _, valid_groups = train_test_split(
        group_keys,
        test_size=fraction,
        random_state=seed,
        stratify=group_labels
    )

    valid_groups = set(valid_groups)

    for key, samples in groups.items():
        split = "val" if key in valid_groups else "train"

        for sample in samples:
            sample["split"] = split
    
    for group in duplicates:
        if len({r["split"] for r in group}) > 1:
            raise ValueError(f"Duplicate pixels across train/val: {[r['path'] for r in group]}. "
                             "A group-aware split is required; do not remove test images.")
    rows.sort(key=lambda r: (r["split"], r["path"]))
    counts = {split: {name: sum(r["split"] == split and r["emotion"] == name for r in rows)
                      for name in EMOTIONS} for split in ("train", "val", "test")}
    if any(n == 0 for distribution in counts.values() for n in distribution.values()):
        raise ValueError("A final split is missing a class.")
    report = {"layout": layout, "official_counts": dict(official),
              "official_counts_match": dict(official) == expected,
              "benchmark_status": "expected_counts_only" if dict(official) == expected else "debug_only",
              "split_seed": seed, "validation_fraction": fraction, "label_order": list(EMOTIONS),
              "raf_label_to_index": RAF_TO_INDEX, "counts": counts,
              "split_totals": {s: sum(c.values()) for s, c in counts.items()},
              "same_split_duplicate_groups": len(duplicates),
              "note": "Exact decoded-pixel duplicates checked; near duplicates, identity overlap and origin not certified."}
    return rows, report


def save_manifest(rows, report, out):
    out = Path(out)
    if (out / "manifest.csv").exists() or (out / "audit.json").exists():
        raise ValueError(f"Manifest already exists in {out}; choose a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report["manifest_sha256"] = hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest()
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out / "class_distribution.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["emotion", "train", "val", "test"])
        for emotion in EMOTIONS:
            writer.writerow([emotion, *(report["counts"][split][emotion] for split in ("train", "val", "test"))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/data"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-nonstandard-counts", action="store_true", help="debug/synthetic fixtures only")
    args = parser.parse_args()
    try:
        rows, report = audit_and_split(args.root, args.val_fraction, args.seed, args.allow_nonstandard_counts)
        save_manifest(rows, report, args.out)
    except (ValueError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    print(f"PASS: created shared manifest in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
