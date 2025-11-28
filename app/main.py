# app/main.py
from typing import List
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .infer import run_inference_on_bytes, get_detector, run_inference_draw_and_save

# --------- 全域狀態 ----------

ROOT = Path(__file__).resolve().parents[1]      # /yolov7_api
RUNS_DIR = ROOT / "runs" / "detect"
STATIC_DIR = ROOT / "static"
CURRENT_DETECT_DIR = None




# --------- Pydantic 資料模型（目前只用在文件說明，可保留） ----------

class Detection(BaseModel):
    x1: int  # 左上角 x 座標
    y1: int  # 左上角 y 座標
    x2: int  # 右下角 x 座標
    y2: int  # 右下角 y 座標
    confidence: float  # 置信度 (0~1)
    class_id: int  # 類別編號
    class_name: str  # 類別名稱（例如 person, car）


class PredictResponse(BaseModel):
    success: bool
    detections: List[Detection]
    detected_lesions: List[str]


# --------- Swagger 分類標籤 ----------

tags_metadata = [
    {
        "name": "快速上手",
        "description": "檢查服務是否正常、查看模型資訊。",
    },
    {
        "name": "物件偵測",
        "description": "上傳圖片給 YOLOv7，取得偵測結果。",
    },
]


# --------- 建立 FastAPI App ----------

app = FastAPI(
    title="YOLOv7 物件偵測 API",
    description=(
        "### 使用流程（API 版）：\n"
        "1. 打開 `/docs` API 頁面。\n"
        "2. 在 `POST /predict` 點選 **Try it out**。\n"
        "3. 在 `file` 欄位選擇 JPG/PNG 圖片。\n"
        "4. 按下 **Execute**，即可取得偵測後的圖片。\n"
        "5. `class_name` 是偵測到的物件名稱。\n"
    ),
    version="0.1.3",
    openapi_tags=tags_metadata,
)

# 掛載靜態檔案（CSS / JS 等）
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --------- 首頁：回傳 index.html ----------

@app.get("/", include_in_schema=False)
def index():
    index_file = STATIC_DIR / "index.html"
    return FileResponse(index_file)


# --------- 主要偵測 API：上傳圖片（畫框＋存檔＋回傳圖片本身） ----------

@app.post(
    "/predict",
    tags=["物件偵測"],
    summary="上傳圖片並回傳畫好框的圖片",
    description=(
        "上傳 JPG / PNG 圖片，伺服器使用 YOLOv7 偵測，"
        "在圖片上畫出框框與標籤後回傳圖片，同時存檔到 `runs/detect` 資料夾。"
    ),
    responses={
        200: {
            "content": {"image/jpeg": {}},
            "description": "畫好框的輸出圖片（JPEG）",
        }
    },
)
async def predict(
    file: UploadFile = File(..., description="請選擇一張 JPG / PNG 圖片（建議小於 5MB）")
):
    # 讀取檔案
    image_bytes = await file.read()

    # 準備資料夾
    global CURRENT_DETECT_DIR
    orig_name = file.filename.lower().replace(" ", "_")

    if CURRENT_DETECT_DIR is None:
        base_dir = ROOT / "runs"
        i = 1
        while True:
            candidate = base_dir / f"detect{i}"
            if not candidate.exists():
                candidate.mkdir(parents=True)
                CURRENT_DETECT_DIR = candidate
                break
            i += 1

    detect_dir = CURRENT_DETECT_DIR
    save_path = detect_dir / f"detect_{orig_name}"

    # 執行 YOLO 偵測
    img_bytes, detections = run_inference_draw_and_save(image_bytes, save_path)

    # 整理病灶（類別名）
    lesion_names = sorted({d["class_name"] for d in detections})

    # 後端 log
    if lesion_names:
        print("偵測到的病灶：", "、".join(lesion_names))
    else:
        print("偵測到的病灶：None")

    # 回傳 JPEG + 自訂 Header
    resp = Response(content=img_bytes, media_type="image/jpeg")
    resp.headers["X-Detected-Lesions"] = ",".join(lesion_names)
    return resp



# --------- 健康檢查 & 模型資訊 ----------

@app.get("/health", tags=["快速上手"], summary="檢查服務是否正常")
def health():
    return {"status": "ok"}


@app.get(
    "/classes",
    tags=["快速上手"],
    summary="查看模型可偵測的類別",
    description="回傳目前載入的 YOLOv7 模型可以辨識的所有類別名稱。",
)
def list_classes():
    detector = get_detector()
    return {"num_classes": len(detector.names), "classes": detector.names}


@app.get("/reset_detect_session", include_in_schema=False)
def reset_detect_session():
    global CURRENT_DETECT_DIR
    CURRENT_DETECT_DIR = None
    return {"status": "reset"}


# --------- 前端查詢「最近一次偵測到的病灶」 ----------


