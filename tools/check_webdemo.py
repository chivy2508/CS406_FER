"""Smoke test using a genuine, verified RAF-DB train image; no accuracy estimate."""
import argparse
import math
from pathlib import Path
from src.manifest import read_manifest
from webdemo.service import FERService,IDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("data/RAF-DB"))
    p.add_argument("--manifest",type=Path,default=Path("results/data/manifest.csv"))
    p.add_argument("--model",choices=IDS,default="M06")
    p.add_argument("--all",action="store_true")
    a=p.parse_args()
    manifest=read_manifest(a.root,a.manifest)
    sample=manifest.split("train")[0]
    payload=manifest.image_path(sample).read_bytes()
    import hashlib
    if hashlib.sha256(payload).hexdigest()!=sample.sha256:raise ValueError("Image SHA256 mismatch")
    service=FERService()
    catalog=service.catalog()
    print("PASS source fingerprint, test reference; device:",catalog["device_name"],flush=True)
    result=service.analyze(payload,"all" if a.all else "single",a.model,"aligned",True,-1)
    for r in result["results"]:
        ps=[p["probability"] for p in r["probabilities"]]
        assert len(ps)==7 and all(math.isfinite(p) and 0<=p<=1 for p in ps) and abs(sum(ps)-1)<1e-5
        assert r["gradcam"].startswith("data:image/png;base64,")
        print(f"{r['model']}: PASS loaded hash-verified checkpoint; 7 probabilities; Grad-CAM generated | {r['prediction']}",flush=True)
    print("PASS: real checkpoint inference on one RAF-DB train image; NOT an accuracy measurement.")

if __name__=="__main__":main()
