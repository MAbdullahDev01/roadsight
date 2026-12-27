from src.config import settings

from pathlib import Path
from ultralytics import YOLO

def inference(img_path: str = "") -> str:
  # Path to best model weights
  model_path = settings.model_path
  
  # Path to data
  path = f"{settings.parent_dir}/data/images/vlcsnap-2025-02-19-16h24m19s410.jpg"

  img = path.split("/") if not img_path else img_path.split("/")
  img = img[len(img) - 1]
  
  # Check if model_path is valid
  if not Path(model_path).exists():
      raise FileExistsError("Model weights not found.")
  
  # Load YOLO model
  model = YOLO(model_path)
  print("Model loaded")
  
  try:
      print("Inferring...")
      results = model.predict(
          source=img_path if img_path else path,
          conf= 0.80,
          project= settings.parent_dir,
          name= "inference",
          save= True,
          exist_ok= True
          )
      print(results)
  except KeyboardInterrupt:
      print("Inference stopped")
  except:
      print("Error occurred while inference")
  
  print("Inferred image saved")
  return rf"{settings.parent_dir}\inference\{img}"

if __name__ == "__main__":
  print(inference(input("Enter an image path: ")))