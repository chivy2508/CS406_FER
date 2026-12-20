"""Windows-friendly: extract only the six locked checkpoints and evaluation code."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from evaluation.guard import HERE, load_reference, validate_metadata
from training.protocol import MODEL_IDS


def unique_member(z, name):
    matches = [x for x in z.namelist() if x.rsplit("/", 1)[-1] == name]
    if len(matches) != 1:
        raise ValueError(f"Missing/ambiguous {name} in {z.filename}")
    return matches[0]


def package(zip_dir, output):
    zip_dir, output = Path(zip_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    ref = load_reference()
    output.parent.mkdir(parents=True, exist_ok=True)
    # ZIP_STORED avoids recompressing large tensors; copy only the required best checkpoint.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp)/output.name
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as out:
            for mid in MODEL_IDS:
                source = zip_dir / f"{mid}_s42.zip"
                with zipfile.ZipFile(source) as z:
                    entries = {k: z.read(unique_member(z,k)) for k in ("summary.json","run_spec.json","history.csv")}
                    s=json.loads(entries["summary.json"]); sp=json.loads(entries["run_spec.json"])
                    validate_metadata(mid,s,sp,entries["history.csv"],ref)
                    folder=f"main/{mid}_s42"
                    h=hashlib.sha256()
                    with z.open(unique_member(z,"best.pt")) as reader, out.open(folder+"/best.pt","w",force_zip64=True) as writer:
                        for chunk in iter(lambda:reader.read(1024*1024),b""):
                            h.update(chunk);writer.write(chunk)
                    if h.hexdigest()!=s["best_checkpoint_sha256"]:
                        raise ValueError(f"{mid}: checkpoint SHA mismatch.")
                    for k,v in entries.items():out.writestr(folder+"/"+k,v)
                    print(f"PASS: {mid} metadata and actual best.pt SHA256",flush=True)
            # New evaluation code only; original training code comes from existing Kaggle dataset.
            for file in sorted(HERE.glob("*.py")) + sorted(HERE.glob("*.json")):
                out.write(file,"evaluation/"+file.name)
            tools=HERE.parent/"tools"
            out.write(tools/"evaluate_test.py","tools/evaluate_test.py")
        with zipfile.ZipFile(target) as check:
            if check.testzip() is not None:raise RuntimeError("Output ZIP CRC failed.")
        shutil.move(str(target),str(output))
    print(f"PASS: {output} ({output.stat().st_size/1024**2:.1f} MiB)",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip-dir",type=Path,default=Path.home()/"Downloads")
    p.add_argument("--out",type=Path,default=Path.home()/"Downloads"/"CS406_Test_Inputs.zip")
    a=p.parse_args();package(a.zip_dir,a.out)

if __name__=="__main__":main()
