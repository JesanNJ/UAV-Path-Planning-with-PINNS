import torch
import numpy as np
from .pinn import PINN

def predict_trajectory(model: PINN, t: torch.Tensor) -> dict:
    """
    Predict trajectory using the trained PINN.
    Args:
        model: trained PINN model
        t: tensor of time points of shape (N, 1) (should be on the same device as model)
    Returns:
        dictionary containing:
            't': time points (N, 1)
            'x': x positions (N, 1)
            'y': y positions (N, 1)
            'vx': x velocities (N, 1)
            'vy': y velocities (N, 1)
            'ux': x controls (N, 1)
            'uy': y controls (N, 1)
    """
    model.eval()
    with torch.no_grad():
        # Ensure t is on the same device as the model
        device = next(model.parameters()).device
        t = t.to(device)
        # Forward pass
        output = model(t)  # shape (N, 6)
        # Split the output
        x = output[:, 0:1]
        y = output[:, 1:2]
        vx = output[:, 2:3]
        vy = output[:, 3:4]
        ux = output[:, 4:5]
        uy = output[:, 5:6]
    return {
        't': t.cpu(),
        'x': x.cpu(),
        'y': y.cpu(),
        'vx': vx.cpu(),
        'vy': vy.cpu(),
        'ux': ux.cpu(),
        'uy': uy.cpu()
    }