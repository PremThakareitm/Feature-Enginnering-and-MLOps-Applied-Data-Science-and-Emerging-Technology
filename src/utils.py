"""Shared helpers: config loading, seeding, project paths."""
import os, random
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[1]

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(ROOT / path) as f:
        return yaml.safe_load(f)

def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
