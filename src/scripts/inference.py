from pathlib import Path
from ultralytics import YOLO

# Path to best model weights
model_path = "../best.pt"

# Path to data
path = "../../data/images/vlcsnap-2025-02-19-16h24m19s410.jpg"

# Check if model_path is valid
if not Path(model_path).exists():
    raise FileExistsError("Model weights not found.")

# Load YOLO model
model = YOLO(model_path)
print("Model loaded")

try:
    print("Inferring...")
    results = model.predict(
        source=path,
        conf= 0.80,
        project= "../../../roadsight",
        name= "inference",
        save= True
        )
    print(results)
except KeyboardInterrupt:
    print("Inference stopped")
except:
    print("Error occurred while inference")

print("Inferred image saved")