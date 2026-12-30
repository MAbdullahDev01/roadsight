from src.config import settings

from pathlib import Path
import random
import shutil

def split_data(
  img_dirP: str = "",
  labels_dirP: str = "",
  out_dirP: str = ""
) -> None:
  
  img_dir: Path = Path(f"{settings.parent_dir}/data/images") if not img_dirP else Path(img_dirP)
  labels_dir: str = f"{settings.parent_dir}/data/labels-YOLO" if not labels_dirP else labels_dirP
  out_dir: str = f"{settings.parent_dir}/data/road-yolo" if not out_dirP else out_dirP

  # Check if directories exist
  if not img_dir.exists():
    raise FileNotFoundError(f"{img_dir} doesn't exist")
  if not Path(labels_dir).exists():
    raise FileNotFoundError(f"{labels_dir} doesn't exist")
  if not Path(out_dir).exists():
    raise FileNotFoundError(f"{out_dir} doesn't exist")
  
  seed: int = settings.seed
  ratio: tuple[float, float, float] = settings.ratio # train, val, test
  pairs: list = []
  
  # Iterate over each path in data/images directory
  for img_path in img_dir.iterdir():
      file_name: str = str(img_path.stem)
      label_path: Path = Path(labels_dir + "/" + file_name + ".txt")
      
      # for debugging
      # print(file_name)
      # print(label_path)
  
      # Check if label file exists
      if label_path.is_file():
          pairs.append((img_path, label_path))
      else:
          raise FileNotFoundError(f"{label_path} doesn't exist.")
  
  # Randomise image, label pairs
  rng = random.Random(seed)
  rng.shuffle(pairs)
  
  # Split data into train, val and test
  n = len(pairs)
  train = int(n * ratio[0])
  val = int(n * ratio[1])
  
  split = {
      "train" : pairs[:train],
      "val" : pairs[train: train + val],
      "test" : pairs[train + val:]
  }
  
  # Ensure directory for output exists and copy each image and label pair
  for split_name, items in split.items():
      img_out = Path(f"{out_dir}/images/{split_name}")
      label_out = Path(f"{out_dir}/labels/{split_name}")
      img_out.mkdir(parents=True, exist_ok=True)
      label_out.mkdir(parents=True, exist_ok=True)
  
      for img_path, label_path in items:
          shutil.copy2(img_path, img_out / img_path.name)
          if label_path is not None:
              shutil.copy2(label_path, label_out / label_path.name)

if __name__ == "__main__":
  split_data()