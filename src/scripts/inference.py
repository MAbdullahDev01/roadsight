from src.config import settings

from pathlib import Path
from typing import Any
from ultralytics import YOLO
from ultralytics.engine.results import Results

def inference(img_path: str = "") -> dict[str, Any]:

  # Information needed from prediction
  prediction_data: dict[str, Any] = {
      "detections": [],
      "inference_time_ms": 0.0,
      "out_path" : ""
  }
  
  # Path to best model weights
  model_path: str = settings.model_path
  
  # Path to data
  path: Path = Path(f"{settings.parent_dir}/data/images/vlcsnap-2025-02-19-16h24m19s410.jpg")

  # Image name
  img: str = Path(img_path).name if img_path else path.name
  
  # Check if model_path is valid
  if not Path(model_path).exists():
      raise FileNotFoundError("Model weights not found.")
  
  # Load YOLO model
  model = YOLO(model_path)
  print("Model loaded")
  
  print("Inferring...")
  try:
      results = model.predict(
          source=img_path if img_path else path,
          conf= settings.conf_threshold,
          project= settings.parent_dir,
          name= "inference",
          save= settings.save,
          exist_ok= True
          )

      # Filter results to remove Tensors
      result = next(r for r in results if isinstance(r, Results))

      # Save inference time taken
      prediction_data["inference_time_ms"] = result.speed["inference"]

      # Get data for each box drawn and store its data
      boxes = result.boxes
      if boxes:
        for box in boxes:
            data = box.data.tolist()[0]
        
            prediction_data["detections"].append({
                "class": result.names[int(data[5])],
                "confidence": round(data[4], 2),
                "bbox": data[:4]
            })

  except KeyboardInterrupt:
      raise KeyboardInterrupt("Inference stopped")
  except Exception as e:
      raise RuntimeError(f"Error occurred while inference: {e}")
  if settings.save:
    print("Inferred image saved")

  prediction_data["out_path"] = Path(settings.parent_dir) / "inference" / img
  return prediction_data

if __name__ == "__main__":
  print(inference(input("Enter an image path: ")))