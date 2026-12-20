import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import cv2
import torch

from src.manifest import EMOTIONS, RAF_TO_INDEX, read_manifest, SPLITS
from src.preprocessing import PIPELINES, ImageProcessor, augment, gamma_correct, normalize, denormalize, load_config
from src.dataset import make_loaders
from tools.analyze_preprocessing import analyze
from tools.check_data_pipeline import check


def fixture(base):
    root = base / "dataset"
    manifest = base / "data" / "manifest.csv"
    manifest.parent.mkdir(parents=True)
    records = []
    rng = np.random.default_rng(42)
    for split in SPLITS:
        for raw, label in RAF_TO_INDEX.items():
            for i in range(3 if split == "train" else 1):
                rel = f"{split}/{raw}/{i}.png"
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                image = rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)
                Image.fromarray(image).save(path)
                records.append({"path": rel, "official_split": "test" if split == "test" else "train",
                                "split": split, "raf_label": raw, "label": label, "emotion": EMOTIONS[label],
                                "width": 100, "height": 100, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "pixel_sha256": hashlib.sha256(b"100x100:" + image.tobytes()).hexdigest()})
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    counts = Counter((r["split"], r["emotion"]) for r in records)
    audit = {"label_order": list(EMOTIONS), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "official_counts_match": False, "official_counts": {"train": 28, "test": 7},
             "counts": {s: {e: counts[s, e] for e in EMOTIONS} for s in SPLITS},
             "split_totals": {"train": 21, "val": 7, "test": 7}}
    manifest.with_name("audit.json").write_text(json.dumps(audit))
    return root, manifest


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root, self.path = fixture(self.base)
        self.manifest = read_manifest(self.root, self.path, allow_fixture=True, verify_files=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_benchmark_guard(self):
        with self.assertRaisesRegex(ValueError, "Not a complete"):
            read_manifest(self.root, self.path)

    def test_manifest_hash_rejected(self):
        self.path.write_bytes(self.path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            read_manifest(self.root, self.path, allow_fixture=True)

    def test_file_hash_rejected(self):
        target = self.manifest.image_path(self.manifest.samples[0])
        target.write_bytes(target.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Image bytes differ"):
            read_manifest(self.root, self.path, allow_fixture=True, verify_files=True)

    def test_duplicate_group_rejected(self):
        with self.path.open() as f:
            rows = list(csv.DictReader(f))
        a = rows[0]
        b = next(r for r in rows if r["split"] == "test" and r["label"] == a["label"])
        b["pixel_sha256"] = a["pixel_sha256"]
        with self.path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        audit_path = self.path.with_name("audit.json")
        audit = json.loads(audit_path.read_text())
        audit["manifest_sha256"] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        audit_path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "Duplicate content"):
            read_manifest(self.root, self.path, allow_fixture=True)

    def test_pipelines_and_normalization(self):
        # Non-grayscale input with a smooth brightness ramp.
        y, x = np.mgrid[0:100, 0:100]
        image = np.stack((x + 40, y + 100, x // 2 + 20), axis=-1).astype(np.uint8)
        results = {}
        for p in PIPELINES:
            rgb = ImageProcessor(p)(Image.fromarray(image))
            results[p] = rgb
            self.assertEqual(rgb.shape, (224, 224, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            normalized = normalize(rgb)
            self.assertEqual(normalized.shape, (3, 224, 224))
            self.assertTrue(np.isfinite(normalized).all())
            np.testing.assert_array_equal(rgb, denormalize(normalized))
        for p in ("P02", "P03"):
            np.testing.assert_array_equal(results[p][..., 0], results[p][..., 1])
            np.testing.assert_array_equal(results[p][..., 1], results[p][..., 2])
        self.assertFalse(np.array_equal(results["P02"], results["P03"]))
        self.assertFalse(np.array_equal(results["P04"][..., 0], results["P04"][..., 1]))
        self.assertFalse(np.array_equal(results["P01"], results["P04"]))

    def test_gamma(self):
        rgb = np.array([[[0, 128, 255]]], dtype=np.uint8)
        self.assertGreater(gamma_correct(rgb, .8)[0, 0, 1], 128)
        self.assertLess(gamma_correct(rgb, 1.2)[0, 0, 1], 128)
        np.testing.assert_array_equal(gamma_correct(rgb, 1), rgb)

    def test_augmentation_reproducible(self):
        image = np.random.default_rng(19).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        cfg = load_config()["augmentation"]
        a = augment(image, np.random.default_rng(1), cfg)
        b = augment(image, np.random.default_rng(1), cfg)
        c = augment(image, np.random.default_rng(2), cfg)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_torch_smoke_four_pipelines(self):
        checks = check(self.manifest, batch_size=4)
        self.assertEqual(len(checks), 4)
        loaders = make_loaders(self.manifest, "P01", include_test=True, batch_size=4)
        self.assertEqual(len(loaders["test"].dataset), 7)
        y = torch.cat([y for _, y in loaders["test"]])
        self.assertEqual(sorted(y.tolist()), list(range(7)))

    def test_real_output_generation_on_fixture(self):
        out = self.base / "figures"
        meta = analyze(self.manifest, out, samples_per_class=2)
        self.assertEqual(meta["sample_count"], 14)
        self.assertEqual(meta["source_split"], "train")
        self.assertEqual(len(list(out.glob("*.png"))), 5)
        self.assertEqual(len(list(out.glob("*.svg"))), 5)
        with (out / "image_metrics.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 56)
        for p in out.glob("*.png"):
            with Image.open(p) as im:
                im.verify()


if __name__ == "__main__":
    unittest.main()
