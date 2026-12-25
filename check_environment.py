
from pathlib import Path

import bcrypt
import cv2
import fastapi
import jwt
import matplotlib
import mediapipe
import numpy
import onnxruntime
import pandas
import pydantic
import sklearn
import sqlalchemy
import torch
import ultralytics
import xgboost

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("MediaPipe:", mediapipe.__version__)
print("Ultralytics:", ultralytics.__version__)
print("NumPy:", numpy.__version__)
print("XGBoost:", xgboost.__version__)
print("ONNX Runtime:", onnxruntime.__version__)
print("FastAPI:", fastapi.__version__)
print("SQLAlchemy:", sqlalchemy.__version__)
print("Pydantic:", pydantic.__version__)
print("PyJWT:", jwt.__version__)
print("bcrypt:", bcrypt.__version__)

root = Path(__file__).resolve().parent
required_models = [
    root / "models" / "yolo" / "yolo11n.pt",
    root / "models" / "yolo" / "classroom_bytetrack.yaml",
    root / "models" / "arcface" / "det_500m.onnx",
    root / "models" / "arcface" / "w600k_mbf.onnx",
]
for mp in required_models:
    print(f"Model {'OK' if mp.exists() else 'MISSING'}: {mp.relative_to(root)}")

print("\nAll environment checks completed!")
