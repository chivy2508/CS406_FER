import sys
import json
import csv
import io
import re
import hashlib
from pathlib import Path
from zipfile import ZipFile

def check_zip(path):
    print(f"\nChecking: {path.name}")

    with ZipFile(path) as z:
        assert z.testzip() is None, "ZIP bị hỏng"

        def locate(name):
            matches = [
                n for n in z.namelist()
                if Path(n).name == name
            ]
            assert len(matches) == 1, f"Thiếu hoặc trùng {name}"
            return matches[0]

        summary = json.loads(z.read(locate("summary.json")))
        spec = json.loads(z.read(locate("run_spec.json")))

        model = spec["model"]
        expected = re.search(r"M0[1-6]", path.stem)

        if expected:
            assert model == expected.group(), "Nhầm model"

        assert summary["spec"] == spec, "Sai cấu hình"
        assert summary["status"] == "complete", "Chưa hoàn thành"

        # Kiểm tra SHA256 của checkpoint
        sha = hashlib.sha256()

        with z.open(locate("best.pt")) as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)

        assert sha.hexdigest() == summary["best_checkpoint_sha256"], \
            "Checkpoint không khớp"

        history = list(csv.DictReader(
            io.StringIO(z.read(locate("history.csv")).decode())
        ))

        assert len(history) == summary["epochs_completed"]

        print("PASS: ZIP integrity")
        print("PASS: Model identity")
        print("PASS: Checkpoint SHA256")
        print("PASS: Training history")
        print("Model:", model)
        print("Epochs:", summary["epochs_completed"])
        print("Macro F1:", summary["best_validation"]["macro_f1"])

for filename in sys.argv[1:]:
    try:
        check_zip(Path(filename))
    except Exception as e:
        print("FAIL:", e)