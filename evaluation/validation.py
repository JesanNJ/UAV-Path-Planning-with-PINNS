import torch
import numpy as np
import os
from typing import Dict, Tuple

def validate_trajectory(model, obstacle_params, device, num_points=100):
    """
    Validate the trajectory by checking obstacle constraints and smoothness.

    Args:
        model (torch.nn.Module): The trained PINN model.
        obstacle_params (dict): Dictionary with keys 'centers' and 'radii' for obstacles.
        device (torch.device): Device to run validation on.
        num_points (int): Number of points to sample for validation.

    Returns:
        dict: Dictionary of validation metrics.
    """
    model.eval()
    with torch.no_grad():
        # Generate trajectory from t=0 to t=1
        t = torch.linspace(0, 1, num_points).unsqueeze(1).to(device)
        pred = model(t)
        x = pred[:, 0]
        y = pred[:, 1]
        vx = pred[:, 2]
        vy = pred[:, 3]
        ux = pred[:, 4]
        uy = pred[:, 5]

        # Check obstacle constraints: distance to each obstacle should be >= radius
        min_distance = float('inf')
        if obstacle_params is not None and 'centers' in obstacle_params and 'radii' in obstacle_params:
            centers = torch.tensor(obstacle_params['centers'], dtype=torch.float32, device=device)
            radii = torch.tensor(obstacle_params['radii'], dtype=torch.float32, device=device)
            # For each point, compute distance to each obstacle center
            points_xy = torch.stack([x, y], dim=1)  # [num_points, 2]
            # Use broadcasting: [num_points, 1, 2] - [1, num_obstacles, 2] -> [num_points, num_obstacles, 2]
            distances = torch.norm(points_xy.unsqueeze(1) - centers.unsqueeze(0), dim=2)  # [num_points, num_obstacles]
            # For each point, find the minimum distance to any obstacle
            min_dist_per_point = torch.min(distances, dim=1)[0]  # [num_points]
            # The overall minimum distance is the minimum over all points
            min_distance = torch.min(min_dist_per_point).item()
            # Check if any point violates the obstacle constraint (distance < radius)
            # We consider a violation if distance < radius (we can also use a safety margin)
            violations = torch.any(distances < radii.unsqueeze(0))  # [num_points, num_obstacles] -> bool
            violation_count = torch.sum(violations).item()
        else:
            violation_count = 0
            min_distance = float('inf')

        # Compute smoothness: mean squared jerk (derivative of acceleration)
        # We need to compute the derivative of ux and uy w.r.t. t
        t.requires_grad_(True)
        pred = model(t)
        ux = pred[:, 4:5]
        uy = pred[:, 5:6]

        dux_dt = torch.autograd.grad(
            outputs=ux,
            inputs=t,
            grad_outputs=torch.ones_like(ux),
            create_graph=False,
            retain_graph=True,
            only_inputs=True
        )[0]

        duy_dt = torch.autograd.grad(
            outputs=uy,
            inputs=t,
            grad_outputs=torch.ones_like(uy),
            create_graph=False,
            retain_graph=True,
            only_inputs=True
        )[0]

        jerk_x = dux_dt.cpu().numpy().flatten()
        jerk_y = duy_dt.cpu().numpy().flatten()
        smoothness = np.mean(jerk_x**2 + jerk_y**2)

        # Compute energy: integral of control squared
        dt = t[1] - t[0]
        energy = np.sum((ux.cpu().numpy().flatten()**2 + uy.cpu().numpy().flatten()**2)) * dt.item()

        # Check boundary conditions (if we have them, but we don't pass them here, so skip)
        # We could compute the error at initial and final conditions if we had the targets.

        validation_metrics = {
            'obstacle_violation_count': violation_count,
            'min_obstacle_distance': min_distance,
            'smoothness': smoothness,
            'energy': energy
        }

    model.train()
    return validation_metrics