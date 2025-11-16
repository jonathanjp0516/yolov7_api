# app/infer.py

import os
import sys
from pathlib import Path
import os
import torch
import cv2
import numpy as np

#  yolov7 加到 sys.path
ROOT = Path(__file__).resolve().parents[1]  # yolov7_api/
YOLO_DIR = ROOT / "yolov7"
sys.path.append(str(YOLO_DIR))

from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = str(YOLO_DIR / "best.pt")  # 更變訓練權重

class YOLOv7Detector:
    def __init__(self, weights: str = WEIGHTS, img_size: int = 640, conf_thres: float = 0.25, iou_thres: float = 0.45):
        self.device = DEVICE
        self.img_size = img_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

        self.model = attempt_load(weights, map_location=self.device)
        self.model.eval()

        # 類別名稱
        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names

    def preprocess(self, img_bgr: np.ndarray):
        # resize + pad
        img = letterbox(img_bgr, self.img_size, stride=32, auto=True)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR → RGB, HWC → CHW
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device)
        img = img.float() / 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        return img

    def detect(self, img_bgr: np.ndarray):
        """
        傳入 BGR 圖 (OpenCV 讀進來的格式)
        回傳 list[ dict(x1,x2,y1,y2,conf,cls_id,cls_name) ]
        """
        img = self.preprocess(img_bgr)

        with torch.no_grad():
            pred = self.model(img)[0]

        pred = non_max_suppression(pred, self.conf_thres, self.iou_thres)[0]

        h0, w0 = img_bgr.shape[:2]
        results = []

        if pred is None or len(pred) == 0:
            return results

        pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], img_bgr.shape).round()

        for *xyxy, conf, cls in pred:
            x1, y1, x2, y2 = [int(x.item()) for x in xyxy]
            conf = float(conf.item())
            cls_id = int(cls.item())
            cls_name = self.names[cls_id]

            results.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": conf,
                "class_id": cls_id,
                "class_name": cls_name
            })

        return results


# 建一個 global 單例，避免每次 API call 都重新載入模型
detector = None

def get_detector():
    global detector
    if detector is None:
        detector = YOLOv7Detector()
    return detector


def run_inference_on_bytes(image_bytes: bytes):
    # 從 bytes 轉成 OpenCV BGR
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    model = get_detector()
    results = model.detect(img_bgr)
    return results
#v2
# 共用：把 bytes 變成 OpenCV BGR 圖片
def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img_bgr


def run_inference_on_bytes(image_bytes: bytes):
    """原本的函式：只做偵測、回傳 bbox 資訊"""
    img_bgr = _decode_image_bytes(image_bytes)
    model = get_detector()
    results = model.detect(img_bgr)
    return results


def run_inference_draw_and_save(image_bytes: bytes, save_path: Path) -> bytes:
    """
    偵測 + 在圖片上畫框 + 存到 save_path
    最後回傳畫好框的圖片 (JPEG bytes)，給 FastAPI 回傳。
    """
    img_bgr = _decode_image_bytes(image_bytes)
    model = get_detector()
    results = model.detect(img_bgr)

    # 在圖片上畫框與標籤
    for det in results:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        cls_name = det["class_name"]
        conf = det["confidence"]

        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(
            img_bgr,
            label,
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # 建立資料夾並存檔到 runs/detect/xxx.jpg
    os.makedirs(save_path.parent, exist_ok=True)
    cv2.imwrite(str(save_path), img_bgr)

    # 編碼成 JPEG bytes，給 API 回傳
    ok, buffer = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image to JPEG")

    return buffer.tobytes()
