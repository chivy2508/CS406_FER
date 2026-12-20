import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tools.audit_rafdb import audit_and_split, save_manifest, RAF_TO_INDEX


def fixture(root, layout="numeric"):
    n = 0
    label_lines = []
    for split, count in [("train", 10), ("test", 3)]:
        for raw in RAF_TO_INDEX:
            for i in range(count):
                n += 1
                if layout == "numeric":
                    dst = root / split / raw / f"{i:03}.png"
                else:
                    name = f"{split}_{n:05d}"
                    dst = root / "Image" / "aligned" / f"{name}_aligned.png"
                    label_lines.append(f"{name}.png {raw}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (4, 4), (n, n // 2, 0)).save(dst)
    if label_lines:
        path = root / "EmoLabel" / "list_patition_label.txt"
        path.parent.mkdir()
        path.write_text("\n".join(label_lines))


class AuditTests(unittest.TestCase):
    def test_reproducibility_and_mappings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            rows, report = audit_and_split(root, allow_nonstandard_counts=True)
            self.assertEqual(report["split_totals"], {"train": 63, "val": 7, "test": 21})
            self.assertEqual(rows, audit_and_split(root, allow_nonstandard_counts=True)[0])
            self.assertTrue(all(r["label"] == RAF_TO_INDEX[str(r["raf_label"])] for r in rows))
            self.assertTrue(all(r["split"] == "test" for r in rows if r["official_split"] == "test"))
            save_manifest(rows, report, root / "results")
            self.assertEqual(json.loads((root / "results/audit.json").read_text())["benchmark_status"], "debug_only")
            with self.assertRaisesRegex(ValueError, "already exists"):
                save_manifest(rows, report, root / "results")

    def test_official_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, "official")
            rows, report = audit_and_split(root, allow_nonstandard_counts=True)
            self.assertEqual(report["layout"], "official_aligned")
            self.assertEqual(len(rows), 91)

    def test_nonstandard_counts_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            with self.assertRaisesRegex(ValueError, "count mismatch"):
                audit_and_split(root)

    def test_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            (root / "test/1/000.png").write_bytes((root / "train/1/000.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicate pixels"):
                audit_and_split(root, allow_nonstandard_counts=True)

    def test_corrupt_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            (root / "train/1/000.png").write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError, "corrupt image"):
                audit_and_split(root, allow_nonstandard_counts=True)


if __name__ == "__main__":
    unittest.main()
