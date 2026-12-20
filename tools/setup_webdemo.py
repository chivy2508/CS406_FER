"""Append only Web Demo dependencies and usage to the existing root files."""
from pathlib import Path
import argparse
import re
import datetime
import shutil

DEPS={"fastapi":"fastapi>=0.110","uvicorn":"uvicorn>=0.27","python-multipart":"python-multipart>=0.0.9","httpx":"httpx>=0.27"}
BLOCK="""<!-- CS406_WEBDEMO_BEGIN -->
### Web Demo — FER Lab

Ứng dụng FastAPI local hỗ trợ ảnh upload/webcam, P01 RGB, sáu checkpoint độc lập, chế độ so sánh baseline/CBAM hoặc tất cả model, phân bố xác suất và Grad-CAM dùng chung lớp đích trong từng yêu cầu.

Cài dependencies vào môi trường hiện có:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn webdemo.app:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Cần cài PyTorch/torchvision tương thích và khôi phục đúng sáu checkpoint cùng metadata tại results/main/. Ảnh không được lưu trong project. Không mở ứng dụng ra mạng công cộng.

Hướng dẫn: [Phase 8 — Web Demo](docs/phases/PHASE8_README.md). Mô hình phân lớp biểu cảm thị giác, không xác định chắc chắn cảm xúc nội tâm. Số đo Tesla T4 trong bảng thực nghiệm khác thời gian chạy demo local.
<!-- CS406_WEBDEMO_END -->
"""
def update(root,verified=False):
    root=Path(root)
    req=root/"requirements.txt"
    if not req.is_file():raise FileNotFoundError("requirements.txt; cần chạy từ CS406_FER đã gộp dependencies.")
    old=req.read_text(encoding="utf-8-sig")
    installed={re.split(r"[<>=!~;\[\s]",l.strip(),maxsplit=1)[0].lower().replace("_","-") for l in old.splitlines() if l.strip() and not l.lstrip().startswith("#")}
    missing=[v for k,v in DEPS.items() if k not in installed]
    if missing:
        with req.open("a",encoding="utf-8") as f:f.write("\n# Phase 8 — Web Demo\n"+"\n".join(missing)+"\n")
        print("Added:",", ".join(missing))
    else:print("Web Demo dependencies already present.")
    readme=root/"README.md"
    if not readme.is_file():raise FileNotFoundError(readme)
    text=readme.read_text(encoding="utf-8-sig")
    updated=text
    if "<!-- CS406_WEBDEMO_BEGIN -->" not in updated:
        anchor="## 10. Tiến độ và giới hạn"
        if anchor in updated:updated=updated.replace(anchor,BLOCK+"\n"+anchor,1)
        else:updated=updated.rstrip()+"\n\n"+BLOCK+"\n"
    if verified:
        updated=updated.replace("- [ ] Phase 8: Web Demo","- [x] Phase 8: Web Demo")
        updated=updated.replace("Hoàn thành Phase 1–7; Web Demo (Phase 8) và báo cáo/slide (Phase 9) đang chờ triển khai.",
                                "Hoàn thành Phase 1–8; báo cáo/slide (Phase 9) đang chờ triển khai.")
        updated=updated.replace("README này cập nhật trạng thái đến hết Phase 7","README này cập nhật trạng thái đến hết Phase 8")
    if updated!=text:
        backup=root/".local"/("README_before_demo_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".md")
        backup.parent.mkdir(exist_ok=True)
        shutil.copy2(readme,backup)
        readme.write_text(updated,encoding="utf-8")
        print("README updated; backup:",backup)
    else:print("README already up to date.")
    print("PASS: no training/config/checkpoint files modified.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verified",action="store_true",help="Use only after real checkpoint and browser demo smoke checks have passed.")
    a=p.parse_args();update(Path.cwd(),a.verified)

if __name__=="__main__":main()
