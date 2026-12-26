from src.config import settings

from pathlib import Path
import random
import shutil

imgs_path = Path(f"{settings.parent_dir}/data/images")
labels_path = f"{settings.parent_dir}/data/labels-YOLO"
out_path = f"{settings.parent_dir}/data/road-yolo"

seed = settings.seed
ratio = settings.ratio # train, val, test
pairs = []

for img_path in imgs_path.iterdir():
    file_name = str(img_path).split("\\")[5][:-4]
    print(file_name)
    label_path = Path(str(labels_path / Path(file_name)) + ".txt")
    print(label_path)
    if label_path.is_file():
        pairs.append((img_path, label_path))
    else:
        continue

rng = random.Random(seed)
rng.shuffle(pairs)

n = len(pairs)
train = int(n * ratio[0])
val = int(n * ratio[1])

split = {
    "train" : pairs[:train],
    "val" : pairs[train: train + val],
    "test" : pairs[train + val:]
}

for split_name, items in split.items():
    img_out = Path(f"{out_path}/images/{split_name}")
    label_out = Path(f"{out_path}/labels/{split_name}")
    img_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for img_path, label_path in items:
        shutil.copy2(img_path, img_out / img_path.name)
        if label_path is not None:
            shutil.copy2(label_path, label_out / label_path.name)