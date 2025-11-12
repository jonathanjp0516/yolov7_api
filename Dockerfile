FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
LABEL authors="JY"
WORKDIR /yolov7_api

# If conda exits, skip install ,else install Conda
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

# create env
RUN if conda info --envs | grep -q yolov7_api; then \
        echo "Environment already exists"; \
    else \
        echo "auto creating environment..."; \
        conda create -n yolov7 python=3.9 -y; \
    fi

# install packages
RUN /bin/bash -c "source activate yolov7 && pip install fastapi uvicorn pandas && pip install git+https://github.com/WongKinYiu/yolov7.git"

EXPOSE 8000
CMD ["bash", "-c", "source activate yolov7 && uvicorn app.main:app --host 0.0.0.0 --port 8000"]