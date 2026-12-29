from pydantic_settings import BaseSettings
from pathlib import Path

# Find path to root directory
parent = str(Path(__file__).resolve().parent.parent)

class Settings(BaseSettings):

    # Path to main directory
    parent_dir: str = parent

    # Path to best weights
    model_path: str = f"{parent}/src/best.pt"

    # Training count
    training_count: int = 1

    # Path to data.yaml
    data_path: str = f"{parent}/data.yaml"

    # seed for shuffling data
    seed: int = 42

    # train, val, test
    ratio: tuple[float, float, float] = (0.70, 0.20, 0.10)

    # Confidence Threshold
    conf_threshold: float = 0.60

    # Save inferred images or no
    save: bool = True

settings = Settings()