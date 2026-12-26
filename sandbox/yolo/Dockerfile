FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /opt/requirements.txt

# Network access is needed only at build time; inference runs offline.
WORKDIR /opt/weights
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" \
    && chmod -R a+rX /opt/weights
COPY runner.py test_contract.py /opt/
RUN mkdir /workspace && chmod a+r /opt/runner.py /opt/test_contract.py
WORKDIR /workspace
USER 65534:65534
ENTRYPOINT ["python", "-I", "/opt/runner.py"]
