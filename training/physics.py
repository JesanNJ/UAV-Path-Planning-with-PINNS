import torch
import numpy as np

# Constants
CD = 0.1
A = 0.5
OMEGA = 2 * np.pi
LX = 10.0
LY = 10.0

# Scales for normalization (based on expected magnitudes)
POSITION_SCALE = 10.0   # meters
VELOCITY_SCALE = 10.0   # m/s
ACCELERATION_SCALE = 10.0 # m/s^2

def wind_field(x, y, t):
    """
    Compute wind field at given positions and time.
    Args:
        x: tensor of x positions (N, 1)
        y: tensor of y positions (N, 1)
        t: tensor of time (N, 1)
    Returns:
        Wx, Wy: wind components (each N, 1)
    """
    Wx = A * torch.sin(np.pi * y / LY) * torch.cos(OMEGA * t)
    Wy = A * torch.cos(np.pi * x / LX) * torch.sin(OMEGA * t)
    return Wx, Wy

def compute_residuals(t, x, y, vx, vy, ux, uy):
    """
    Compute physics residuals with normalization for stability.
    We assume that t requires_grad=True and that x, y, vx, vy, ux, uy are
    outputs of the network (thus functions of t). We compute the derivatives
    of x, y, vx, vy with respect to t using autograd.
    Args:
        t: tensor of time (N, 1) with requires_grad=True
        x, y, vx, vy, ux, uy: tensors of shape (N, 1) (outputs of the network)
    Returns:
        rx, ry, rvx, rvy: residuals (each N, 1)
    """
    # Compute dx/dt, dy/dt
    dx_dt = torch.autograd.grad(
        x, t, grad_outputs=torch.ones_like(x), create_graph=True, retain_graph=True
    )[0]
    dy_dt = torch.autograd.grad(
        y, t, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]

    # Compute dvx/dt, dvy/dt
    dvx_dt = torch.autograd.grad(
        vx, t, grad_outputs=torch.ones_like(vx), create_graph=True, retain_graph=True
    )[0]
    dvy_dt = torch.autograd.grad(
        vy, t, grad_outputs=torch.ones_like(vy), create_graph=True, retain_graph=True
    )[0]

    # Handle None gradients (can happen with disconnected graphs)
    if dx_dt is None:
        dx_dt = torch.zeros_like(x)
    if dy_dt is None:
        dy_dt = torch.zeros_like(y)
    if dvx_dt is None:
        dvx_dt = torch.zeros_like(vx)
    if dvy_dt is None:
        dvy_dt = torch.zeros_like(vy)

    # Compute wind field at (x, y, t)
    Wx, Wy = wind_field(x, y, t)

    # Compute raw residuals
    rx_raw = dx_dt - vx
    ry_raw = dy_dt - vy
    rvx_raw = dvx_dt - (ux - CD * vx + Wx)
    rvy_raw = dvy_dt - (uy - CD * vy + Wy)

    # Normalize by characteristic scales to improve training stability
    rx = rx_raw / VELOCITY_SCALE
    ry = ry_raw / VELOCITY_SCALE
    rvx = rvx_raw / ACCELERATION_SCALE
    rvy = rvy_raw / ACCELERATION_SCALE

    # Check for non-finite values and replace with zeros to prevent NaN propagation
    if not torch.isfinite(rx).all() or not torch.isfinite(ry).all() or \
       not torch.isfinite(rvx).all() or not torch.isfinite(rvy).all():
        # If any non-finite values detected, return zero residuals for this batch
        rx = torch.zeros_like(rx)
        ry = torch.zeros_like(ry)
        rvx = torch.zeros_like(rvx)
        rvy = torch.zeros_like(rvy)

    return rx, ry, rvx, rvy

def check_finite_values(*tensors):
    """
    Check if all tensors contain finite values (no NaN or Inf).
    Returns True if all values are finite, False otherwise.
    """
    for tensor in tensors:
        if not torch.isfinite(tensor).all():
            return False
    return True