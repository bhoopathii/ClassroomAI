FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System libraries required by OpenCV / MediaPipe on Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch + core ML & FastAPI dependencies
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install \
      ultralytics \
      opencv-python-headless \
      mediapipe==0.10.21 \
      onnxruntime \
      xgboost \
      scikit-learn \
      numpy \
      pandas \
      pillow \
      lap \
      fastapi \
      uvicorn[standard] \
      pydantic \
      sqlalchemy \
      pyjwt \
      passlib[bcrypt] \
      bcrypt \
      python-multipart \
      psutil \
      requests \
      python-dateutil

COPY backend/ ./backend/
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
