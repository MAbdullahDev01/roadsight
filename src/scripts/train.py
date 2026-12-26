from pathlib import Path
from ultralytics import YOLO

# Path to best model weights
model_path = "../best.pt"

# Path to data.yaml
yaml_path = "../../data.yaml"

# Check if model_path is valid
if not Path(model_path).exists():
    raise FileExistsError("Model weights not found.")

# Load YOLO model
model = YOLO(model_path)
print("Model loaded")

try:
    print("Starting training...")
    results = model.train(data=yaml_path, epochs=100, imgsz=640, patience=10)
except KeyboardInterrupt:
    print("Training stopped")
except:
    print("Error occurred while training")

print("Training complete")