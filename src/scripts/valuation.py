from src.config import settings

from pathlib import Path
from typing import Any
from ultralytics import YOLO

def valuation() -> dict[str, Any]:

  valuation_data: dict[str, Any] = {
    "Precison": 0.0,
    "Recall": 0.0,
    "mAP50": 0.0,
    "mAP50-95": 0.0,
    "Confusion Matrix": ""
  }
  
  # Path to best model weights
  model_path: str = settings.model_path
  
  # Check if model_path is valid
  if not Path(model_path).exists():
      raise FileNotFoundError("Model weights not found.")
  
  # Load YOLO model
  model = YOLO(model_path)
  print("Model loaded")
  
  print("Valuating...")
  try:
    metrics = model.val(
      data=settings.data_path,
      imgsz=640,
      conf=settings.conf_threshold,
      project=settings.parent_dir,
      name="valuation"
    )
    
    results_dict = metrics.results_dict
    
    valuation_data["Precison"] = round(results_dict["metrics/precision(B)"], 2)
    valuation_data["Recall"] = round(results_dict["metrics/recall(B)"], 2)
    valuation_data["mAP50"] = round(results_dict["metrics/mAP50(B)"], 2)
    valuation_data["mAP50-95"] = round(results_dict["metrics/mAP50-95(B)"], 2)
    valuation_data["Confusion Matrix"] = metrics.confusion_matrix

  except KeyboardInterrupt:
      raise KeyboardInterrupt("Valuation stopped")
  except Exception as e:
      raise RuntimeError(f"Error occurred while valuation: {e}")

  return valuation_data

if __name__ == "__main__":
  print(valuation())