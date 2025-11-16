import sys
import os
import cv2
import torch
import glob
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QWidget, QVBoxLayout,
    QHBoxLayout, QTextEdit, QFrame, QLineEdit, QFileDialog
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer, Qt

# === 新增 yolov7 原始碼路徑 ===
sys.path.append("./yolov7")
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
import shlex
import glob
import subprocess

class DefectDetector(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv7 cap")
        self.setGeometry(100, 100, 1100, 650)

        # 模型載入（使用 yolov7 原始碼）
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = attempt_load('yolov7.pt', map_location=self.device)
        self.model.eval()

        self.image_path = None

        # 預覽視窗
        self.preview_label = QLabel("Camera viewport")
        self.preview_label.setFrameShape(QFrame.Box)
        self.preview_label.setFixedSize(640, 480)
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setScaledContents(True)

        # 狀態視窗
        self.status_label = QLabel("狀態窗口\n（尚未檢測）")
        self.status_label.setStyleSheet("color: black; font-weight: bold;")

        # 缺陷代碼視窗
        self.defect_code = QTextEdit()
        self.defect_code.setReadOnly(True)
        self.defect_code.setFixedWidth(250)

        # CLI 模擬視窗
        self.cli_output = QTextEdit()
        self.cli_output.setReadOnly(True)
        self.cli_output.setFixedHeight(120)

        # 指令輸入欄位
        self.command_input = QLineEdit()
        self.command_input.setPlaceholderText("輸入指令（例如 echo Hello）")
        self.run_cmd_button = QPushButton("執行指令")
        self.run_cmd_button.clicked.connect(self.run_command)

        # 控制按鈕
        self.reset_button = QPushButton("🔄 Reset")
        self.reset_button.clicked.connect(self.reset_all)
        self.save_button = QPushButton("💾 儲存Log")
        self.save_button.clicked.connect(self.save_log)
        self.select_button = QPushButton("📁 選擇圖片")
        self.select_button.clicked.connect(self.select_image)
        self.detect_button = QPushButton("▶️ 開始檢測")
        self.detect_button.clicked.connect(self.detect_selected_image)
        self.open_folder_button = QPushButton("📂 開啟輸出資料夾")
        self.open_folder_button.clicked.connect(self.open_latest_exp_folder)
        # Layout
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.preview_label)
        left_layout.addWidget(QLabel("CLI Log"))
        left_layout.addWidget(self.cli_output)
        left_layout.addWidget(self.command_input)
        left_layout.addWidget(self.run_cmd_button)

        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("狀態"))
        right_layout.addWidget(self.status_label)
        right_layout.addWidget(QLabel("缺陷代碼"))
        right_layout.addWidget(self.defect_code)
        right_layout.addWidget(self.select_button)
        right_layout.addWidget(self.detect_button)
        right_layout.addWidget(self.reset_button)
        right_layout.addWidget(self.save_button)
        right_layout.addWidget(self.open_folder_button)

        main_layout = QHBoxLayout()
        main_layout.addLayout(left_layout)
        main_layout.addLayout(right_layout)
        self.setLayout(main_layout)

    def select_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "選擇圖片", "", "Image Files (*.png *.jpg *.bmp)")
        if path:
            self.image_path = path
            pixmap = QPixmap(path).scaled(640, 480, Qt.KeepAspectRatio)
            self.preview_label.setPixmap(pixmap)
            self.cli_output.append(f"📁 已選擇圖片：{path}")
            self.detect_selected_image()

    def detect_selected_image(self):
        if not self.image_path:
            self.cli_output.append("⚠️ 請先選擇圖片")
            return

        img0 = cv2.imread(self.image_path)
        img = letterbox(img0, new_shape=640)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)
        img_tensor = torch.from_numpy(img).to(self.device).float() / 255.0
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():
            pred = self.model(img_tensor)[0]
            pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)[0]

        result_img = img0.copy()
        if pred is not None:
            for *xyxy, conf, cls in pred:
                label = f"{int(cls)} {conf:.2f}"
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(result_img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(result_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.preview_label.setPixmap(QPixmap.fromImage(qt_img))

        if pred is not None and len(pred):
            self.status_label.setText("❌ Defect Detected")
            self.status_label.setStyleSheet("color: red; font-weight: bold;")
            codes = "\n".join([f"• defect: 0x{1010 + i:03X}" for i in range(len(pred))])
            self.defect_code.setPlainText(codes)
        else:
            self.status_label.setText("✅ No Defect")
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self.defect_code.clear()

        self.cli_output.append("✅ 偵測完成")

    def run_command(self):
        cmd = self.command_input.text().strip()

        # 若未輸入任何指令，使用預設指令
        if not cmd:
            if not self.image_path:
                self.cli_output.append("⚠️ 請先選擇圖片！")
                return
            cmd = f'python detect.py --weights best.pt --conf 0.5 --source "{self.image_path}" --save-conf'
            self.command_input.setText(cmd)
        else:
            # 若 CLI 有指定 --source，則自動替換為選擇的圖片路徑
            if "--source" in cmd and self.image_path:
                args = shlex.split(cmd)
                for i in range(len(args)):
                    if args[i] == "--source" and i + 1 < len(args):
                        args[i + 1] = self.image_path
                        break
                cmd = " ".join(shlex.quote(a) for a in args)

        import subprocess
        try:
            result = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.cli_output.append(f"$ {cmd}\n{result.stdout}")
            self.show_latest_detect_result()  # ➜ 偵測完自動顯示最新圖
        except Exception as e:
            self.cli_output.append(f"[錯誤] {str(e)}")

    def show_latest_detect_result(self):
        detect_dirs = sorted(glob.glob('runs/detect/exp*'), key=os.path.getmtime, reverse=True)
        if detect_dirs:
            latest_dir = detect_dirs[0]
            image_files = sorted(glob.glob(os.path.join(latest_dir, '*.jpg')))
            if image_files:
                latest_img = image_files[-1]
                img = cv2.imread(latest_img)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
                self.preview_label.setPixmap(QPixmap.fromImage(qt_img).scaled(self.preview_label.size(), Qt.KeepAspectRatio))
                self.cli_output.append(f"🖼 顯示偵測結果圖：{latest_img}")


    def reset_all(self):
        self.status_label.setText("狀態窗口\n（尚未檢測）")
        self.status_label.setStyleSheet("color: black; font-weight: bold;")
        self.defect_code.clear()
        self.cli_output.clear()
        self.command_input.clear()
        self.preview_label.clear()
        self.preview_label.setText("Camera viewport")
        self.image_path = None

    def save_log(self):
        log_text = f"Status: {self.status_label.text()}\nDefects:\n{self.defect_code.toPlainText()}\nCLI Log:\n{self.cli_output.toPlainText()}"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("logs", exist_ok=True)
        path = f"logs/yolov7_log_{timestamp}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(log_text)
        self.cli_output.append(f"✅ Log 儲存成功：{path}")
    
    def open_latest_exp_folder(self):
        detect_dirs = sorted(glob.glob('runs/detect/exp*'), key=os.path.getmtime, reverse=True)
        if detect_dirs:
            latest_dir = os.path.abspath(detect_dirs[0])
            if sys.platform == "win32":
                os.startfile(latest_dir)
            elif sys.platform == "darwin":
                subprocess.run(["open", latest_dir])
            else:
                subprocess.run(["xdg-open", latest_dir])
            self.cli_output.append(f"📂 已開啟資料夾：{latest_dir}")
        else:
            self.cli_output.append("⚠️ 尚未產生偵測資料夾")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DefectDetector()
    window.show()
    sys.exit(app.exec_())
