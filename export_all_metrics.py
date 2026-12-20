from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path.home() / "Downloads"
output = root / "CS406_Main_Metrics.zip"

with ZipFile(output, "w", ZIP_DEFLATED) as out:
    for i in range(1, 7):
        model = f"M{i:02d}"
        source = root / f"{model}_s42.zip"

        with ZipFile(source) as z:
            for name in [
                "summary.json",
                "history.csv",
                "run_spec.json"
            ]:
                member = next(
                    n for n in z.namelist()
                    if Path(n).name == name
                )
                out.writestr(f"{model}/{name}", z.read(member))

        print(f"PASS: {model}")

print("Saved:", output)