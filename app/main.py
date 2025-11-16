# app/main.py
from typing import List

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse, Response
from pydantic import BaseModel
from pathlib import Path
import datetime

from .infer import run_inference_on_bytes, get_detector, run_inference_draw_and_save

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


# --------- Swagger 分類標籤（左邊會顯示中文分類） ----------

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

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs" / "detect"
CURRENT_DETECT_DIR = None


# --------- 建立 FastAPI App，改成中文標題與說明 ----------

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


# --------- 首頁：一顆按鈕、多張圖片、LINE 風格檢視 ----------

@app.get("/", include_in_schema=False, response_class=HTMLResponse)
@app.get("/", include_in_schema=False, response_class=HTMLResponse)
@app.get("/", include_in_schema=False, response_class=HTMLResponse)
@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def index():
    """首頁：多張圖片偵測介面 + 版本更新日誌"""
    classes = get_detector().names
    num_classes = len(classes)

    html = f"""
    <html>
      <head>
        <meta charset="utf-8" />
        <title>YOLOv7 物件偵測介面</title>
        <style>
          body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            max-width: 1100px;
            margin: 20px auto;
            padding: 0 16px 40px;
            background: #0f172a;
            color: #e5e7eb;
          }}
          h1 {{
            margin-top: 16px;
            margin-bottom: 12px;
          }}
          .top-bar {{
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 8px;
          }}
          button {{
            padding: 8px 16px;
            border-radius: 999px;
            border: none;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            background: linear-gradient(135deg, #38bdf8, #6366f1);
            color: white;
          }}
          button:hover {{
            filter: brightness(1.08);
          }}
          #status {{
            font-size: 13px;
            color: #9ca3af;
          }}
          .layout {{
            display: flex;
            gap: 16px;
            margin-top: 12px;
          }}
          .main-view {{
            flex: 1;
            min-height: 400px;
            background: #020617;
            border-radius: 16px;
            padding: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid #1f2937;
          }}
          #main-image {{
            max-width: 100%;
            max-height: 520px;
            border-radius: 12px;
          }}
          .thumb-strip {{
            width: 230px;
            background: #020617;
            border-radius: 16px;
            padding: 8px;
            border: 1px solid #1f2937;
            display: flex;
            flex-direction: column;
          }}
          .thumb-title {{
            font-size: 13px;
            color: #9ca3af;
            margin-bottom: 4px;
          }}
          .thumb-list {{
            overflow-y: auto;
            max-height: 520px;
          }}
          .thumb-item {{
            margin-bottom: 6px;
            border-radius: 10px;
            overflow: hidden;
            cursor: pointer;
            border: 2px solid transparent;
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 4px;
          }}
          .thumb-item.active {{
            border-color: #38bdf8;
            background: #0b1120;
          }}
          .thumb-item img {{
            width: 64px;
            height: 64px;
            object-fit: cover;
            border-radius: 8px;
          }}
          .thumb-name {{
            font-size: 12px;
            color: #e5e7eb;
            word-break: break-all;
          }}
          .thumb-empty {{
            font-size: 13px;
            color: #6b7280;
            padding: 12px 4px;
          }}
          code {{
            background: #111827;
            padding: 2px 4px;
            border-radius: 4px;
          }}
          /* 版本號按鈕 */
          .version-chip {{
            position: absolute;
            top: 18px;
            right: 24px;
            font-size: 13px;
            color: #94a3b8;
            background: #1e293b;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid #334155;
            cursor: pointer;
            user-select: none;
          }}
          .version-chip:hover {{
            background: #111827;
          }}
          /* 更新日誌 Modal */
          .modal-backdrop {{
            position: fixed;
            inset: 0;
            background: rgba(15,23,42,0.65);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 50;
          }}
          .modal {{
            background: #020617;
            border-radius: 16px;
            padding: 16px 20px 14px;
            width: 360px;
            max-width: calc(100% - 48px);
            border: 1px solid #334155;
            box-shadow: 0 20px 40px rgba(0,0,0,0.5);
          }}
          .modal-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
          }}
          .modal-title {{
            font-size: 15px;
            font-weight: 600;
          }}
          .modal-close {{
            border: none;
            background: transparent;
            color: #9ca3af;
            cursor: pointer;
            font-size: 18px;
            line-height: 1;
            padding: 0 4px;
          }}
          .modal-close:hover {{
            color: #e5e7eb;
          }}
          .modal-body {{
            font-size: 13px;
            color: #e5e7eb;
          }}
          .changelog-list {{
            list-style: none;
            padding-left: 0;
            margin: 0;
          }}
          .changelog-item {{
            margin-bottom: 6px;
          }}
          .changelog-item strong {{
            color: #38bdf8;
          }}
          .changelog-date {{
            font-size: 11px;
            color: #9ca3af;
            margin-left: 6px;
          }}
        </style>
      </head>
      <body>

        <!-- 版本號：點擊可查看更新日誌 -->
        <div id="version-chip" class="version-chip" title="點擊查看更新日誌">
          V2.0.4
        </div>

        <!-- 更新日誌 Modal -->
        <div id="changelog-overlay" class="modal-backdrop">
          <div class="modal">
            <div class="modal-header">
              <div class="modal-title">更新日誌</div>
              <button id="changelog-close" class="modal-close" aria-label="關閉">×</button>
            </div>
            <div class="modal-body">
              <ul class="changelog-list">
              
                <li class="changelog-item">
                  <strong>V2.0.5</strong>
                  <span class="changelog-date">（還沒更新但預計更新）</span><br>
                  ‣ 圖片要存到本機資料夾裡...<br>
                  ‣ 天氣冷了，單身久了，想交女朋友了
                </li> 
              
                <li class="changelog-item">
                  <strong>V2.0.4</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 可以成功地在區域網跑了，但圖片存錯地方...
                </li>  
              
                <li class="changelog-item">
                  <strong>V1.0.4</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 新增了本機測試用一鍵啟動入口.bat
                </li>  
              
                <li class="changelog-item">
                  <strong>V1.0.3</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 更新結果儲存方式<br>
                  ‣ 順便問了晚餐吃甚麼
                </li>    
            
                <li class="changelog-item">
                  <strong>V1.0.2</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 顯示目前圖片第幾張
                </li>
                
                <li class="changelog-item">
                  <strong>V1.0.1</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 新增首頁多張圖片上傳與縮圖瀏覽介面。<br>
                  ‣ 支援一次選擇多張圖片。
                </li>
                
                <li class="changelog-item">
                  <strong>V1.0.0</strong>
                  <span class="changelog-date">（2025/11/16）</span><br>
                  ‣ 完成頁面
                </li>
                
                <li class="changelog-item">
                  <strong>V0.9.9</strong>
                  <span class="changelog-date">（小括號）</span><br>
                  ‣ 更新日誌格式樣板
                </li>
                
              </ul>
            </div>
          </div>
        </div>

        <h1>YOLOv7 物件偵測介面</h1>

        <div class="top-bar">
          <button id="select-btn">選擇圖片進行偵測（可多張）</button>
          <span id="status">尚未選擇圖片</span>
        </div>

        <div class="layout">
          <div class="main-view">
            <img id="main-image" src="" alt="偵測結果會顯示在這裡" />
          </div>
          <div class="thumb-strip">
            <div class="thumb-title">偵測結果列表</div>
            <div id="thumb-list" class="thumb-list">
              <div class="thumb-empty">尚未有任何偵測結果</div>
            </div>
          </div>
        </div>

        <div style="margin-top:16px; font-size:12px; color:#9ca3af;">
          目前模型可偵測類別數量：<strong>{num_classes}</strong>，
          範例：<code>{", ".join(list(classes)[:10])} ...</code>
        </div>

        <input id="file-input" type="file" accept="image/*" multiple style="display:none" />

        <script>
          const fileInput = document.getElementById("file-input");
          const selectBtn = document.getElementById("select-btn");
          const statusEl = document.getElementById("status");
          const mainImage = document.getElementById("main-image");
          const thumbList = document.getElementById("thumb-list");

          const versionChip = document.getElementById("version-chip");
          const changelogOverlay = document.getElementById("changelog-overlay");
          const changelogClose = document.getElementById("changelog-close");

          let images = [];
          let currentIndex = -1;

          // 版本號 → 顯示更新日誌
          versionChip.onclick = () => {{
            changelogOverlay.style.display = "flex";
          }};
          changelogClose.onclick = () => {{
            changelogOverlay.style.display = "none";
          }};
          changelogOverlay.onclick = (e) => {{
            if (e.target === changelogOverlay) {{
              changelogOverlay.style.display = "none";
            }}
          }};

          selectBtn.onclick = () => {{
            fileInput.value = "";
            fileInput.click();
          }};

          fileInput.onchange = async (event) => {{
            const files = event.target.files;
            if (!files || files.length === 0) {{
              statusEl.textContent = "未選擇任何檔案";
              return;
            }}

            images = [];
            currentIndex = -1;
            renderGallery();

            statusEl.textContent = "偵測中，共 " + files.length + " 張圖片…";

            for (let i = 0; i < files.length; i++) {{
              const file = files[i];
              const formData = new FormData();
              formData.append("file", file);

              statusEl.textContent = "偵測 (" + (i + 1) + "/" + files.length + ")：" + file.name;

              const resp = await fetch("/predict", {{
                method: "POST",
                body: formData
              }});

              const blob = await resp.blob();
              const url = URL.createObjectURL(blob);

              images.push({{ name: file.name, url }});
              renderGallery(images.length - 1);
            }}

            // 通知後端：本次多張圖片都偵測完成，重置 detect 資料夾狀態
            fetch("/reset_detect_session");
            
          }};
          
          function renderGallery(selectIndex) {{
            if (images.length === 0) {{
              mainImage.src = "";
              thumbList.innerHTML = '<div class="thumb-empty">尚未有任何偵測結果</div>';
              currentIndex = -1;
              return;
            }}

            if (typeof selectIndex === "number") {{
              currentIndex = selectIndex;
            }} else if (currentIndex === -1) {{
              currentIndex = 0;
            }}

            mainImage.src = images[currentIndex].url;
            statusEl.textContent =(currentIndex + 1) + " / " + images.length ;
            
            
            thumbList.innerHTML = "";
            images.forEach((img, idx) => {{
              const item = document.createElement("div");
              item.className = "thumb-item" + (idx === currentIndex ? " active" : "");
              item.onclick = () => {{
                currentIndex = idx;
                renderGallery();
              }};

              const thumbImg = document.createElement("img");
              thumbImg.src = img.url;

              const nameDiv = document.createElement("div");
              nameDiv.className = "thumb-name";
              nameDiv.textContent = img.name;

              item.appendChild(thumbImg);
              item.appendChild(nameDiv);
              thumbList.appendChild(item);
            }});
          }}
        </script>
      </body>
    </html>
    """
    return html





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
async def predict(file: UploadFile = File(..., description="請選擇一張 JPG / PNG 圖片（建議小於 5MB）")):
    try:
        image_bytes = await file.read()

        # 取得原始檔名（轉小寫）
        orig_name = file.filename.lower().replace(" ", "_")

        # 自動建立 detectN 資料夾
        global CURRENT_DETECT_DIR

        # 如果這是本次上傳的第一張圖 → 建立 detectX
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

        # 使用本次偵測共用的資料夾
        detect_dir = CURRENT_DETECT_DIR

        # 設定新的檔名格式： detect_原檔名
        save_path = detect_dir / f"detect_{orig_name}"

        img_bytes = run_inference_draw_and_save(image_bytes, save_path)

        # 只回傳圖片，不要 JSON
        return Response(content=img_bytes, media_type="image/jpeg")

    except Exception as e:
        # 真的出錯時還是回傳 JSON 方便除錯
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)},
        )


# --------- 健康檢查 & 模型資訊 ----------

@app.get("/health", tags=["快速上手"], summary="檢查服務是否正常")
def health():
    """給監控或簡單測試用，回傳服務目前狀態。"""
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
