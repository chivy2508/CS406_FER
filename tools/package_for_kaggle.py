"""Create a small code+frozen-manifest zip. Never includes images or trained weights."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import hashlib


def package(project, out):
    project, out = Path(project).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new output.")
    manifest = project / "results/data/manifest.csv"
    audit = manifest.with_name("audit.json")
    metadata = json.loads(audit.read_text(encoding="utf-8"))
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != metadata["manifest_sha256"]:
        raise ValueError("Frozen manifest and audit do not match.")
    required = (project / "configs/training.json", project / "tools/train_experiment.py",
                project / "src/dataset.py", project / "models/factory.py")
    if not all(p.is_file() for p in required):
        raise ValueError("Phase 1–4 code is incomplete.")
    files = [manifest, audit]
    for directory, pattern in (("configs", "*.json"), ("src", "*.py"), ("models", "*.py"),
                               ("training", "*.py"), ("tools", "*.py")):
        files.extend(sorted((project/directory).glob(pattern)))
    files.extend(project.glob("requirements*.txt"))
    files.extend(project.glob("PHASE*_README.md"))
    if (project / "results/data/class_distribution.csv").is_file():
        files.append(project / "results/data/class_distribution.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(project).as_posix())
    with ZipFile(out) as z:
        if z.testzip() is not None: raise RuntimeError("Zip corrupted.")
    print(f"PASS: code + frozen manifest only: {out} ({out.stat().st_size:,} bytes)")
    print("RAF-DB images are NOT included. Use your authorized separate dataset.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("CS406_Kaggle_code.zip"))
    a = p.parse_args()
    package(a.project, a.out)


if __name__ == "__main__":
    main()

