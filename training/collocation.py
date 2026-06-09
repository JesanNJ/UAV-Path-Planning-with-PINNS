import torch
import numpy as np

def random_sampling(batch_size, t_min=0.0, t_max=1.0, device='cpu'):
    """
    Sample collocation points randomly in time.
    Args:
        batch_size: number of points to sample
        t_min: minimum time
        t_max: maximum time
        device: device to place the tensor
    Returns:
        t: tensor of shape (batch_size, 1) with requires_grad=True
    """
    t = torch.rand(batch_size, 1, device=device) * (t_max - t_min) + t_min
    t.requires_grad_(True)
    return t

def uniform_sampling(batch_size, t_min=0.0, t_max=1.0, device='cpu'):
    """
    Sample collocation points uniformly in time.
    Args:
        batch_size: number of points to sample
        t_min: minimum time
        t_max: maximum time
        device: device to place the tensor
    Returns:
        t: tensor of shape (batch_size, 1) with requires_grad=True
    """
    t = torch.linspace(t_min, t_max, batch_size, device=device).unsqueeze(1)
    t.requires_grad_(True)
    return t