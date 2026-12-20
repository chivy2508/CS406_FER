"""FastAPI application, local-first and no upload persistence."""
from pathlib import Path
import logging

from fastapi import FastAPI, File, Form, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .service import FERService, DemoError, MAX_BYTES, choose_models

STATIC=Path(__file__).resolve().parent/"static"
logger=logging.getLogger(__name__)

def create_app(service=None):
    service=service if service is not None else FERService()
    app=FastAPI(title="FER Lab — CS406.R11",version="1.0",docs_url="/api/docs",redoc_url=None)
    app.mount("/static",StaticFiles(directory=STATIC),name="static")

    @app.exception_handler(DemoError)
    async def demo_error(request,exc):
        return JSONResponse(status_code=exc.status,content={"detail":str(exc)})

    @app.get("/",include_in_schema=False)
    def home():
        return FileResponse(STATIC/"index.html",headers={"Cache-Control":"no-store"})

    @app.get("/api/status")
    async def status():
        try:return await run_in_threadpool(service.catalog)
        except DemoError:raise
        except (ModuleNotFoundError,FileNotFoundError) as e:
            raise DemoError(f"Thiếu thư viện hoặc file bắt buộc: {e}",503) from e
        except Exception as e:
            logger.exception("Catalog failed")
            raise DemoError("Không thể xác minh môi trường. Xem log terminal.",503) from e

    @app.post("/api/analyze")
    async def analyze(request:Request,image:UploadFile=File(...),mode:str=Form("single"),
                      model:str=Form("M06"),crop_mode:str=Form("auto"),
                      gradcam:bool=Form(True),target:int=Form(-1)):
        try:
            # Local browser app only: refuse cross-origin submissions when Origin is present.
            origin=request.headers.get("origin")
            if origin and origin.rstrip("/")!=str(request.base_url).rstrip("/"):
                raise DemoError("Yêu cầu từ origin khác không được hỗ trợ.",403)
            choose_models(mode,model)
            if crop_mode not in ("auto","aligned") or target not in range(-1,7):
                raise DemoError("Thiết lập không hợp lệ.")
            payload=await image.read(MAX_BYTES+1)
            if len(payload)>MAX_BYTES:raise DemoError("Ảnh vượt quá 8 MiB.",413)
            return await run_in_threadpool(service.analyze,payload,mode,model,crop_mode,gradcam,target)
        except DemoError:raise
        except ModuleNotFoundError as e:raise DemoError(f"Thiếu thư viện: {e}",503) from e
        except Exception as e:
            logger.exception("Analyze failed")
            raise DemoError("Không thể xử lý ảnh. Kiểm tra terminal hoặc thử model nhỏ hơn.",500) from e
        finally:
            await image.close()
    return app

app=create_app()
