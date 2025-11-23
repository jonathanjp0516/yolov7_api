FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
LABEL authors="JY"

# 工作目錄
WORKDIR /yolov7_api

# 建立 runs 資料夾（用 volume 掛載到主機）
RUN mkdir -p /yolov7_api/runs

# 有 conda ，跳過，沒有， Miniconda
RUN if [ -x "$(command -v conda)" ]; then \
        echo "Conda already installed, skipping..."; \
    else \
        echo "Installing Miniconda..."; \
        apt-get update && apt-get install -y wget && \
        wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
        bash /tmp/miniconda.sh -b -p /opt/conda && \
        rm /tmp/miniconda.sh && \
        /opt/conda/bin/conda clean -afy && \
        echo 'export PATH=/opt/conda/bin:$PATH' >> ~/.bashrc; \
    fi

# Add conda to PATH
ENV PATH=/opt/conda/bin:$PATH

# Build yolov7
RUN if conda info --envs | grep -q yolov7; then \
        echo "Environment already exists"; \
    else \
        echo "Cloning base env to yolov7..."; \
        conda create -n yolov7 --clone base -y; \
    fi

# 安裝套件
COPY requirements.txt .

RUN conda run -n yolov7 pip install --no-cache-dir -r requirements.txt

# 把 yolo，丟到容器
COPY . .

# 開 8000 port
EXPOSE 8000


CMD ["bash", "-lc", "conda run -n yolov7 uvicorn app.main:app --host 0.0.0.0 --port 8000"]
