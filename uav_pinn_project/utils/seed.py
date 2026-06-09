import random
import numpy as np
import torch
import os
import yaml

def set_seed(seed: int = 42):
    """
    Set seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility in some operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def load_config(config_path: str = "configs/default.yaml"):
    """
    Load configuration from YAML file.
    """
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config