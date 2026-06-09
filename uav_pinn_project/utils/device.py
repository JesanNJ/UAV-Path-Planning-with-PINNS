import torch

def get_device():
    """
    Get the available device (cuda or cpu).
    """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')