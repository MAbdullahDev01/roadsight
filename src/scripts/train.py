from src.config import settings

from pathlib import Path
from ultralytics import YOLO

def train() -> None:
  # Path to best model weights
  model_path = settings.model_path
  
  # Path to data.yaml
  yaml_path = settings.data_path
  
  # Check if model_path is valid
  if not Path(model_path).exists():
      print("Model weights not found. Switching to 'yolo26n.pt'")
      model_path = "yolo26n.pt"
  
  # Load YOLO model
  try:
    model = YOLO(model_path)
  except Exception as e:
    raise RuntimeError(f"Model failed to load: {e}")
  print("Model loaded")
  
  try:
      print("Starting training...")
      results = model.train(data=yaml_path, epochs=100, imgsz=640, patience=10)
  except KeyboardInterrupt:
      print("Training stopped")
  except Exception as e:
    raise RuntimeError(f"Following error occurred while training: {e}")
  
  print("Training complete")

if __name__ == "__main__":
  train()