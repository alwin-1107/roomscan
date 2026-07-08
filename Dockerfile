# RoomScan — production container
# Built for Hugging Face Spaces (Docker SDK), which requires the app to listen
# on port 7860. Works on any other Docker host too — just override PORT.

FROM python:3.12-slim

# glib is needed by opencv-python-headless for image codec support on slim images.
# (headless build avoids the classic "libGL.so.1 not found" crash entirely,
# so no libgl1 / X11 packages are required here.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first so this layer is cached across code-only changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project (includes yolov8n-seg.pt, templates/, static/)
COPY . .

# Safety net: if yolov8n-seg.pt ever isn't present in the build context
# (e.g. .gitignore regression, LFS issue), fetch it from Ultralytics at
# build time instead of failing at container boot.
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"

ENV PORT=7860
EXPOSE 7860

# 1 worker to avoid loading the YOLO model into memory multiple times;
# 4 threads so a Gemini VLM call (I/O-bound) doesn't block a YOLO request.
# 120s timeout covers a cold model load plus CLAHE + inference on a free CPU.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
