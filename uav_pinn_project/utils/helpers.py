import numpy as np
import torch

def softplus(x, beta=1):
    """
    Softplus function: (1/beta) * log(1 + exp(beta * x))
    """
    return (1/beta) * torch.log1p(torch.exp(beta * x))

def numpy_to_tensor(x, device=None):
    """
    Convert numpy array to torch tensor.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.from_numpy(x).float().to(device)

def tensor_to_numpy(x):
    """
    Convert torch tensor to numpy array.
    """
    return x.detach().cpu().numpy()

def clip_tensor(tensor, min_val, max_val):
    """
    Clip tensor values to [min_val, max_val].
    """
    return torch.clamp(tensor, min_val, max_val)