"""Read the frozen Phase 1 manifest; never recompute or mutate the split."""
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

EMOTIONS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
RAF_TO_INDEX = {1: 6, 2: 2, 3: 1, 4: 3, 5: 5, 6: 0, 7: 4}
SPLITS = ("train", "val", "test")
REQUIRED = {"path", "official_split", "split", "raf_label", "label", "emotion",
            "width", "height", "sha256", "pixel_sha256"}


@dataclass(frozen=True)
class Sample:
    path: str
    split: str
    label: int
    emotion: str
    sha256: str
    pixel_sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class Manifest:
    root: Path
    samples: tuple
    sha256: str

    def split(self, name):
        if name not in SPLITS:
            raise ValueError(f"Unknown split: {name}")
        return tuple(s for s in self.samples if s.split == name)

    def image_path(self, sample):
        path = (self.root / sample.path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Image outside dataset root: {sample.path}")
        return path


def read_manifest(root, manifest, audit=None, *, allow_fixture=False, verify_files=False):
    root = Path(root).resolve()
    manifest = Path(manifest)
    audit = Path(audit) if audit else manifest.with_name("audit.json")
    if not root.is_dir():
        raise ValueError(f"Dataset root not found: {root}")
    fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = json.loads(audit.read_text(encoding="utf-8"))
    if metadata.get("manifest_sha256") != fingerprint:
        raise ValueError("Manifest SHA256 mismatch; retain the original Phase 1 manifest.")
    if metadata.get("label_order") != list(EMOTIONS):
        raise ValueError("Unexpected class order.")
    if not allow_fixture and (
        not metadata.get("official_counts_match") or
        metadata.get("official_counts") != {"train": 12271, "test": 3068}
    ):
        raise ValueError("Not a complete RAF-DB benchmark manifest.")
    rows, paths, groups = [], set(), {}
    official_counts = Counter()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not REQUIRED.issubset(reader.fieldnames or []):
            raise ValueError("Manifest schema does not match Phase 1.")
        for r in reader:
            path_text = r["path"]
            p = PurePosixPath(path_text)
            if p.is_absolute() or ".." in p.parts or "\\" in path_text or ":" in path_text or path_text in paths:
                raise ValueError(f"Unsafe or duplicate manifest path: {path_text}")
            path = (root / path_text).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or out-of-root image: {path_text}")
            split, official = r["split"], r["official_split"]
            if split not in SPLITS or official != ("test" if split == "test" else "train"):
                raise ValueError(f"Official split violation: {path_text}")
            label, raw = int(r["label"]), int(r["raf_label"])
            if not 0 <= label < 7 or RAF_TO_INDEX.get(raw) != label or r["emotion"] != EMOTIONS[label]:
                raise ValueError(f"Inconsistent label: {path_text}")
            for k in ("sha256", "pixel_sha256"):
                if len(r[k]) != 64 or any(c not in "0123456789abcdef" for c in r[k]):
                    raise ValueError(f"Invalid {k}: {path_text}")
            for key in (("pixel", r["pixel_sha256"]), ("file", r["sha256"])):
                prior = groups.setdefault(key, (split, label))
                if prior != (split, label):
                    raise ValueError(f"Duplicate content across splits or labels: {path_text}")
            if verify_files and hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"Image bytes differ from audit: {path_text}")
            w, h = int(r["width"]), int(r["height"])
            if min(w, h) < 1:
                raise ValueError(f"Invalid image dimensions: {path_text}")
            paths.add(path_text)
            official_counts[official] += 1
            rows.append(Sample(path_text, split, label, r["emotion"], r["sha256"], r["pixel_sha256"], w, h))
    counts = Counter((r.split, r.emotion) for r in rows)
    expected_counts = {s: {e: counts[s, e] for e in EMOTIONS} for s in SPLITS}
    totals = {s: sum(expected_counts[s].values()) for s in SPLITS}
    if any(n < 1 for counts_by_class in expected_counts.values() for n in counts_by_class.values()):
        raise ValueError("One or more splits are missing a class.")
    if (expected_counts != metadata.get("counts") or totals != metadata.get("split_totals")
            or dict(official_counts) != metadata.get("official_counts")):
        raise ValueError("Manifest and audit counts disagree.")
    return Manifest(root, tuple(rows), fingerprint)


def read_rgb(manifest, sample, verify=False):
    from PIL import Image
    import io
    path = manifest.image_path(sample)
    if verify:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sample.sha256:
            raise ValueError(f"Image bytes differ from audit: {sample.path}")
        source = io.BytesIO(payload)
    else:
        source = path
    with Image.open(source) as im:
        if im.size != (sample.width, sample.height):
            raise ValueError(f"Image dimensions changed: {sample.path}")
        return im.convert("RGB")
