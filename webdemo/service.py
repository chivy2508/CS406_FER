"""Local inference with frozen FER checkpoints. No image persistence or training."""
from collections import OrderedDict
from pathlib import Path
import base64
import io
import json
import os
import threading
import time

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LABELS=("Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise")
LABELS_VI=("Giận dữ","Ghê tởm","Sợ hãi","Vui vẻ","Trung tính","Buồn","Ngạc nhiên")
IDS=("M01","M02","M03","M04","M05","M06")
PAIRS=(IDS[:2],IDS[2:4],IDS[4:])
ROOT=Path(__file__).resolve().parents[1]
MAX_BYTES=8*1024*1024
MAX_PIXELS=12_000_000

class DemoError(Exception):
    def __init__(self,message,status=400):
        super().__init__(message);self.status=status

def decode_image(payload):
    if not payload or len(payload)>MAX_BYTES:
        raise DemoError("Ảnh phải có dung lượng từ 1 byte đến 8 MiB.",413)
    try:
        with Image.open(io.BytesIO(payload)) as im:
            if im.format not in ("JPEG","PNG","WEBP") or getattr(im,"n_frames",1)!=1:
                raise DemoError("Chỉ hỗ trợ JPEG, PNG, WebP tĩnh.",415)
            if min(im.size)<32 or im.width*im.height>MAX_PIXELS:
                raise DemoError("Ảnh quá nhỏ hoặc vượt quá 12 megapixel.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except DemoError:raise
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as e:
        raise DemoError("Không đọc được ảnh hợp lệ.",415) from e

def png_url(rgb):
    buf=io.BytesIO()
    im=Image.fromarray(np.asarray(rgb,dtype=np.uint8)) if not isinstance(rgb,Image.Image) else rgb
    im.save(buf,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")

def choose_models(mode,mid):
    if mid not in IDS:raise DemoError("Model không hợp lệ.")
    if mode=="single":return (mid,)
    if mode=="pair":return next(p for p in PAIRS if mid in p)
    if mode=="all":return IDS
    raise DemoError("Chế độ không hợp lệ.")

def crop_input(image,mode):
    if mode=="aligned":
        return image,{"mode":"aligned","face_count":None,"note":"Ảnh đầu vào được xem là khuôn mặt đã cắt/căn chỉnh."}
    if mode!="auto":raise DemoError("Chế độ cắt ảnh không hợp lệ.")
    import cv2
    arr=np.asarray(image,dtype=np.uint8)
    h,w=arr.shape[:2];scale=min(1.,800/max(h,w))
    small=cv2.resize(arr,(max(1,round(w*scale)),max(1,round(h*scale)))) if scale<1 else arr
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    detector=cv2.CascadeClassifier(str(Path(cv2.data.haarcascades)/"haarcascade_frontalface_default.xml"))
    if detector.empty():raise DemoError("OpenCV không có Haar Cascade; dùng chế độ ảnh mặt đã cắt.",503)
    faces=detector.detectMultiScale(cv2.equalizeHist(gray),scaleFactor=1.1,minNeighbors=5,minSize=(30,30))
    if len(faces)!=1:
        msg="Không phát hiện được một khuôn mặt chính diện. Hãy cắt ảnh khuôn mặt rồi chọn chế độ ảnh đã cắt." if len(faces)==0 else "Phát hiện nhiều khuôn mặt. Vui lòng cắt riêng một khuôn mặt."
        raise DemoError(msg,422)
    x,y,fw,fh=map(float,faces[0])
    cx=(x+fw/2)/scale;cy=(y+fh/2)/scale
    side=max(fw,fh)*1.25/scale
    x0=max(0,int(cx-side/2));y0=max(0,int(cy-side/2))
    x1=min(w,int(np.ceil(cx+side/2)));y1=min(h,int(np.ceil(cy+side/2)))
    if min(x1-x0,y1-y0)<24:raise DemoError("Vùng khuôn mặt quá nhỏ.",422)
    return image.crop((x0,y0,x1,y1)),{"mode":"auto","face_count":1,"box":[x0,y0,x1,y1],"note":"Haar Cascade + cắt vùng mặt (không căn chỉnh landmark). Dữ liệu ngoài RAF-DB có thể làm giảm độ chính xác."}

class FERService:
    def __init__(self,root=ROOT,cache_size=2):
        self.root=Path(root)
        self.cache=OrderedDict()
        self.cache_size=max(1,int(cache_size))
        self.mutex=threading.RLock()
        self.device=None
        self._verified_ref=None

    def _reference(self):
        from evaluation.guard import load_reference
        from efficiency.reference import load_benchmark_reference
        from training.protocol import experiment_fingerprint
        ref=load_reference();quality=load_benchmark_reference()
        if experiment_fingerprint()!=ref["experiment_fingerprint"]:
            raise DemoError("Source huấn luyện không khớp fingerprint. Hãy phục hồi bản code Kaggle gốc; không sửa hash.",409)
        return ref,quality

    def _device(self):
        if self.device is None:
            import torch
            requested=os.getenv("FER_DEMO_DEVICE","auto").lower()
            if requested not in ("auto","cpu","cuda"):raise DemoError("FER_DEMO_DEVICE phải là auto, cpu hoặc cuda.",503)
            if requested=="cuda" and not torch.cuda.is_available():raise DemoError("CUDA không khả dụng; chọn CPU.",503)
            self.device=torch.device("cuda:0" if requested=="cuda" or (requested=="auto" and torch.cuda.is_available()) else "cpu")
            if self.device.type=="cpu":torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
            else:
                torch.backends.cudnn.benchmark=False
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cuda.matmul.allow_tf32=False
            torch.set_float32_matmul_precision("highest")
        return self.device

    def catalog(self):
        with self.mutex:
            ref,quality=self._reference()
            device=self._device()
            metrics={}
            # Benchmark data is optional so code still works with private checkpoints and locked test ref.
            path=self.root/"reports/benchmark/benchmark_summary.json"
            if not path.is_file():path=self.root/"results/benchmark/benchmark_summary.json"
            if path.is_file():
                try:
                    doc=json.loads(path.read_text(encoding="utf-8"))
                    if doc.get("status")=="complete" and doc.get("benchmark_reference_sha256")==quality["benchmark_reference_sha256"]:
                        metrics={r["model"]:r for r in doc["models"] if r["checkpoint_sha256"]==quality["models"][r["model"]]["checkpoint_sha256"]}
                except (ValueError,KeyError,TypeError):pass
            records=[]
            for mid,r in quality["models"].items():
                folder=self.root/"results/main"/f"{mid}_s42"
                present=all((folder/n).is_file() for n in ("best.pt","summary.json","run_spec.json","history.csv"))
                records.append({"id":mid,**{k:r[k] for k in ("architecture","cbam","parameters","test_accuracy","test_macro_f1")},
                    "present":present,"t4_median_ms":metrics.get(mid,{}).get("b1_median_ms")})
            return {"status":"ready","device":str(device),"device_name":__import__("torch").cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                    "pipeline":ref["pipeline"],"classes":list(LABELS),"labels_vi":list(LABELS_VI),"models":records,
                    "test_n":quality["test_n"],"cached":list(self.cache)}

    def _load(self,mid,ref,device):
        import torch
        import gc
        from evaluation.guard import validate_metadata
        from training.protocol import sha_file
        from models import build_model
        path=self.root/"results/main"/f"{mid}_s42"
        try:
            ckpath=path/"best.pt"
            stamp=(ckpath.stat().st_size,ckpath.stat().st_mtime_ns)
        except OSError as e:raise DemoError(f"Thiếu checkpoint {mid}: results/main/{mid}_s42/best.pt",404) from e
        cached=self.cache.pop(mid,None)
        if cached and cached[0]==stamp:
            self.cache[mid]=cached
            return cached[1]
        # Evict before loading to limit CPU/GPU resident state.
        del cached
        while len(self.cache)>=self.cache_size:
            self.cache.popitem(last=False)
        gc.collect()
        if device.type=="cuda":torch.cuda.empty_cache()
        try:
            s=json.loads((path/"summary.json").read_text(encoding="utf-8"))
            sp=json.loads((path/"run_spec.json").read_text(encoding="utf-8"))
            validate_metadata(mid,s,sp,(path/"history.csv").read_bytes(),ref)
            if sha_file(ckpath)!=s["best_checkpoint_sha256"]:raise ValueError("best.pt SHA256 mismatch")
            ck=torch.load(ckpath,map_location="cpu",weights_only=True)
            if ck["spec_sha256"]!=s["spec_sha256"] or ck["initial"]!=s["initial"] or ck["val"]!=s["best_validation"]:
                raise ValueError("Checkpoint payload mismatch")
            model=build_model(mid,pretrained=False,seed=ref["seed"])
            model.load_state_dict(ck["model"],strict=True)
            del ck
            model=model.to(device=device,dtype=torch.float32).eval().requires_grad_(False)
        except (OSError,ValueError,KeyError,RuntimeError) as e:
            raise DemoError(f"Không xác minh/nạp được {mid}: {e}",409) from e
        self.cache[mid]=(stamp,model)
        return model

    def analyze(self,payload,mode,mid,crop_mode,gradcam,target):
        import torch
        from src.preprocessing import ImageProcessor,normalize
        from explain.cam import positive_cam
        from explain.render import overlay
        if target not in range(-1,7):raise DemoError("Lớp Grad-CAM không hợp lệ.")
        ids=choose_models(mode,mid)
        image=decode_image(payload)
        face,crop_info=crop_input(image,crop_mode)
        start=time.perf_counter()
        with self.mutex:
            ref,quality=self._reference()
            device=self._device()
            processor=ImageProcessor(ref["pipeline"])
            rgb=processor(face)
            x=torch.from_numpy(normalize(rgb,processor.config)).unsqueeze(0).to(device)
            out=[]
            common=None if target==-1 else int(target)
            for model_id in ids:
                model=self._load(model_id,ref,device)
                if device.type=="cuda":torch.cuda.synchronize(device)
                t0=time.perf_counter()
                with torch.no_grad():features=model.extract_features(x)
                # Differentiate only through attention/head from the pre-attention activation.
                with torch.set_grad_enabled(bool(gradcam)):
                    features=features.detach().requires_grad_(bool(gradcam))
                    logits=model.classifier(model.gap(model.attention(features)))
                    if logits.shape!=(1,7) or not torch.isfinite(logits).all():raise DemoError("Logit không hợp lệ.",500)
                    prob=logits.detach().float().softmax(1).cpu().numpy()[0]
                    pred=int(prob.argmax())
                    if common is None:common=pred
                    gradient=torch.autograd.grad(logits[0,common],features)[0] if gradcam else None
                if device.type=="cuda":torch.cuda.synchronize(device)
                compute_ms=1000*(time.perf_counter()-t0)
                heatmap=None;zero=None
                if gradient is not None:
                    _,cam,zero=positive_cam(features.detach().cpu().numpy()[0],gradient.detach().cpu().numpy()[0])
                    heatmap=png_url(overlay(rgb,cam))
                rec=quality["models"][model_id]
                out.append({"model":model_id,"architecture":rec["architecture"],"cbam":rec["cbam"],
                    "prediction":LABELS[pred],"prediction_vi":LABELS_VI[pred],"confidence":float(prob[pred]),
                    "probabilities":[{"label":LABELS[i],"label_vi":LABELS_VI[i],"probability":float(p)} for i,p in enumerate(prob)],
                    "target_probability":float(prob[common]),"gradcam":heatmap,"zero_cam":zero,
                    "compute_ms":compute_ms,"test_accuracy":rec["test_accuracy"],"test_macro_f1":rec["test_macro_f1"]})
                del features,logits,gradient,model
            return {"device":str(device),"pipeline":ref["pipeline"],"crop":crop_info,
                    "processed_image":png_url(rgb),"input_size":[224,224],"gradcam_enabled":bool(gradcam),
                    "target":LABELS[common],"target_vi":LABELS_VI[common],"target_policy":"manual" if target!=-1 else "first_model_prediction",
                    "target_model":ids[0],"results":out,"elapsed_ms":1000*(time.perf_counter()-start)}
