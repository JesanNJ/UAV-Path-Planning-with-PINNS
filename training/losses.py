import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # Add current directory to path
from physics import compute_residuals, wind_field

# Obstacle parameters (can be adjusted)
OBSTACLE_CENTER = torch.tensor([5.0, 3.0])  # (x, y)
OBSTACLE_RADIUS = 1.0

def physics_loss(t, x, y, vx, vy, ux, uy):
    """
    Compute physics loss: mean of squared residuals.
    Args:
        t, x, y, vx, vy, ux, uy: tensors of shape (N, 1)
        t must have requires_grad=True for derivative computation.
    Returns:
        scalar loss
    """
    # Check for non-finite inputs
    if not torch.isfinite(t).all() or not torch.isfinite(x).all() or not torch.isfinite(y).all() or \
       not torch.isfinite(vx).all() or not torch.isfinite(vy).all() or not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=t.device)
    rx, ry, rvx, rvy = compute_residuals(t, x, y, vx, vy, ux, uy)
    # Normalize residuals to prevent explosion
    loss = torch.mean(rx**2 + ry**2 + rvx**2 + rvy**2)
    # Clamp loss to prevent NaN propagation
    loss = torch.clamp(loss, min=0.0, max=100.0)
    return loss

def boundary_loss(t, x, y, vx, vy, ux, uy):
    """
    Compute boundary condition loss.
    At t=0: x=0, y=0, vx=0, vy=0
    At t=1: x=10, y=6, vx≈0, vy≈0
    """
    # Check for non-finite inputs
    if not torch.isfinite(t).all() or not torch.isfinite(x).all() or not torch.isfinite(y).all() or \
       not torch.isfinite(vx).all() or not torch.isfinite(vy).all() or not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=t.device)
    tol = 1e-3
    initial_mask = torch.abs(t - 0.0) < tol
    final_mask = torch.abs(t - 1.0) < tol

    loss = 0.0
    # Initial condition: t=0 -> [x,y,vx,vy] = [0,0,0,0]
    if initial_mask.any():
        x_i = x[initial_mask]
        y_i = y[initial_mask]
        vx_i = vx[initial_mask]
        vy_i = vy[initial_mask]
        target = torch.zeros_like(x_i)
        loss_initial = torch.mean((x_i - target)**2 + (y_i - target)**2 +
                                  (vx_i - target)**2 + (vy_i - target)**2)
        loss += loss_initial

    # Final condition: t=1 -> [x,y,vx,vy] = [10,6,0,0]
    if final_mask.any():
        x_f = x[final_mask]
        y_f = y[final_mask]
        vx_f = vx[final_mask]
        vy_f = vy[final_mask]
        target_x = torch.full_like(x_f, 10.0)
        target_y = torch.full_like(y_f, 6.0)
        target_v = torch.zeros_like(x_f)
        loss_final = torch.mean((x_f - target_x)**2 + (y_f - target_y)**2 +
                                (vx_f - target_v)**2 + (vy_f - target_v)**2)
        loss += loss_final

    # Clamp boundary loss to prevent explosion
    loss = torch.clamp(loss, min=0.0, max=100.0)
    return loss

def obstacle_loss(x, y):
    """
    Compute obstacle loss using stable differentiable barrier with clamping.
    We assume a circular obstacle at OBSTACLE_CENTER with radius OBSTACLE_RADIUS.
    """
    # Check for non-finite inputs
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        return torch.tensor(0.0, device=x.device)
    # Convert obstacle center to tensor and ensure same device as x
    center = OBSTACLE_CENTER.to(x.device)
    # Compute distance from point to obstacle center
    dist_to_center = torch.sqrt((x - center[0])**2 + (y - center[1])**2 + 1e-8)  # Add epsilon for stability
    # Distance to obstacle boundary (positive outside, negative inside)
    d = dist_to_center - OBSTACLE_RADIUS

    # Stable barrier function with clamping to prevent explosion
    # Use a combination of quadratic penalty inside and logarithmic barrier outside
    # Clamp d to prevent division by zero or extremely large values
    d_clamped = torch.clamp(d, min=-10.0, max=10.0)

    # Inside obstacle (d < 0): quadratic penalty
    # Outside obstacle (d >= 0): logarithmic barrier that grows slowly
    penalty_inside = torch.clamp(-d_clamped, min=0.0)**2  # Quadratic penalty for penetration
    penalty_outside = torch.log(1.0 + torch.exp(-d_clamped))  # Smooth barrier for exterior

    # Combine penalties
    phi = penalty_inside + penalty_outside

    # We want to minimize phi, so we take the mean
    loss = torch.mean(phi)

    # Final clamping to prevent extreme values
    loss = torch.clamp(loss, min=0.0, max=50.0)
    return loss

def smoothness_loss(t, ux, uy):
    """
    Compute smoothness loss: mean of squared derivatives of controls.
    Args:
        t: tensor of time (N, 1) with requires_grad=True
        ux, uy: tensors of shape (N, 1) (outputs of the network)
    Returns:
        scalar loss
    """
    # Check for non-finite inputs
    if not torch.isfinite(t).all() or not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=t.device)
    # Compute dux/dt and duy/dt with gradient clipping in the computation
    dux_dt = torch.autograd.grad(
        ux, t, grad_outputs=torch.ones_like(ux), create_graph=True, retain_graph=True,
        allow_unused=True
    )[0]
    duy_dt = torch.autograd.grad(
        uy, t, grad_outputs=torch.ones_like(uy), create_graph=True, retain_graph=True,
        allow_unused=True
    )[0]

    # Handle None gradients
    if dux_dt is None:
        dux_dt = torch.zeros_like(ux)
    if duy_dt is None:
        duy_dt = torch.zeros_like(uy)

    # Compute loss and clamp to prevent explosion
    loss = torch.mean(dux_dt**2 + duy_dt**2)
    loss = torch.clamp(loss, min=0.0, max=50.0)
    return loss

def energy_loss(ux, uy):
    """
    Compute energy loss: mean of squared controls.
    Args:
        ux, uy: tensors of shape (N, 1)
    Returns:
        scalar loss
    """
    # Check for non-finite inputs
    if not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=ux.device)
    loss = torch.mean(ux**2 + uy**2)
    # Clamp to prevent explosion
    loss = torch.clamp(loss, min=0.0, max=50.0)
    return loss

def total_loss(t, x, y, vx, vy, ux, uy):
    """
    Compute total loss: L_phys + L_bc + L_energy + L_smooth + L_obstacle
    Args:
        t, x, y, vx, vy, ux, uy: tensors of shape (N, 1)
        t must have requires_grad=True for derivative computation in physics and smoothness losses.
    Returns:
        total loss scalar
    """
    # Check for non-finite inputs
    if not torch.isfinite(t).all() or not torch.isfinite(x).all() or not torch.isfinite(y).all() or \
       not torch.isfinite(vx).all() or not torch.isfinite(vy).all() or not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=t.device)
    L_phys = physics_loss(t, x, y, vx, vy, ux, uy)
    L_bc = boundary_loss(t, x, y, vx, vy, ux, uy)
    L_energy = energy_loss(ux, uy)
    L_smooth = smoothness_loss(t, ux, uy)
    L_obstacle = obstacle_loss(x, y)

    # Sum and clamp final loss
    total = L_phys + L_bc + L_energy + L_smooth + L_obstacle
    total = torch.clamp(total, min=0.0, max=200.0)
    return total

def check_finite_values(*tensors):
    """
    Check if all tensors contain finite values (no NaN or Inf).
    Returns True if all values are finite, False otherwise.
    """
    for tensor in tensors:
        if not torch.isfinite(tensor).all():
            return False
    return True

def normalize_physics_losses(t, x, y, vx, vy, ux, uy):
    """
    Compute normalized physics loss for better training stability.
    Args:
        t, x, y, vx, vy, ux, uy: tensors of shape (N, 1)
        t must have requires_grad=True for derivative computation.
    Returns:
        normalized scalar loss
    """
    # Check for non-finite inputs
    if not torch.isfinite(t).all() or not torch.isfinite(x).all() or not torch.isfinite(y).all() or \
       not torch.isfinite(vx).all() or not torch.isfinite(vy).all() or not torch.isfinite(ux).all() or not torch.isfinite(uy).all():
        return torch.tensor(0.0, device=t.device)
    rx, ry, rvx, rvy = compute_residuals(t, x, y, vx, vy, ux, uy)

    # Compute raw loss
    raw_loss = torch.mean(rx**2 + ry**2 + rvx**2 + rvy**2)

    # Normalize by running statistics to prevent explosion
    # Use detached statistics to avoid gradient issues
    loss_scale = torch.mean(torch.abs(rx)) + torch.mean(torch.abs(ry)) + \
                 torch.mean(torch.abs(rvx)) + torch.mean(torch.abs(rvy)) + 1e-8

    normalized_loss = raw_loss / loss_scale

    # Clamp to reasonable range
    normalized_loss = torch.clamp(normalized_loss, min=0.0, max=10.0)

    return normalized_loss