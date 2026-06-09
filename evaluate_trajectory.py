import numpy as np
import torch
import pandas as pd
import sys
import os

# Add the project root to path so we can import training.physics
sys.path.append(os.path.dirname(__file__))

from training.physics import wind_field, compute_residuals

def load_trajectory_from_csv(filepath):
    """Load trajectory data from CSV file."""
    df = pd.read_csv(filepath)
    # Convert to tensors with proper shape
    t = torch.tensor(df['t'].values, dtype=torch.float32).unsqueeze(1)
    x = torch.tensor(df['x'].values, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(df['y'].values, dtype=torch.float32).unsqueeze(1)
    vx = torch.tensor(df['vx'].values, dtype=torch.float32).unsqueeze(1)
    vy = torch.tensor(df['vy'].values, dtype=torch.float32).unsqueeze(1)
    ux = torch.tensor(df['ux'].values, dtype=torch.float32).unsqueeze(1)
    uy = torch.tensor(df['uy'].values, dtype=torch.float32).unsqueeze(1)

    return t, x, y, vx, vy, ux, uy, df

def check_boundary_conditions(t, x, y, vx, vy):
    """Check boundary conditions at t=0 and t=1."""
    # Find indices closest to t=0 and t=1
    t_np = t.squeeze().numpy()
    idx_t0 = np.argmin(np.abs(t_np - 0.0))
    idx_t1 = np.argmin(np.abs(t_np - 1.0))

    print("=== BOUNDARY CONDITIONS CHECK ===")
    print(f"At t=0 (index {idx_t0}, t={t_np[idx_t0]:.6f}):")
    print(f"  x = {x[idx_t0].item():.6f} (expected ~ 0)")
    print(f"  y = {y[idx_t0].item():.6f} (expected ~ 0)")
    print(f"  vx = {vx[idx_t0].item():.6f} (expected ~ 0)")
    print(f"  vy = {vy[idx_t0].item():.6f} (expected ~ 0)")
    print()
    print(f"At t=1 (index {idx_t1}, t={t_np[idx_t1]:.6f}):")
    print(f"  x = {x[idx_t1].item():.6f} (expected ~ 10)")
    print(f"  y = {y[idx_t1].item():.6f} (expected ~ 6)")
    print(f"  vx = {vx[idx_t1].item():.6f} (expected ~ 0)")
    print(f"  vy = {vy[idx_t1].item():.6f} (expected ~ 0)")
    print()

    # Calculate errors
    error_t0 = np.sqrt((x[idx_t0].item() - 0)**2 + (y[idx_t0].item() - 0)**2 +
                       (vx[idx_t0].item() - 0)**2 + (vy[idx_t0].item() - 0)**2)
    error_t1 = np.sqrt((x[idx_t1].item() - 10)**2 + (y[idx_t1].item() - 6)**2 +
                       (vx[idx_t1].item() - 0)**2 + (vy[idx_t1].item() - 0)**2)

    print(f"Boundary condition error at t=0: {error_t0:.6f}")
    print(f"Boundary condition error at t=1: {error_t1:.6f}")
    print()

    return error_t0, error_t1

def check_physics_residuals(t, x, y, vx, vy, ux, uy):
    """Check physics residuals."""
    print("=== PHYSICS RESIDUALS CHECK ===")

    # Create a copy of t with requires_grad=True for gradient computation
    t_grad = t.clone().detach().requires_grad_(True)
    # Use the original values for x, y, vx, vy, ux, uy (no gradients needed for these inputs)
    x_val = x.clone().detach()
    y_val = y.clone().detach()
    vx_val = vx.clone().detach()
    vy_val = vy.clone().detach()
    ux_val = ux.clone().detach()
    uy_val = uy.clone().detach()

    # Compute residuals
    rx, ry, rvx, rvy = compute_residuals(t_grad, x_val, y_val, vx_val, vy_val, ux_val, uy_val)

    print(f"Physics residuals statistics:")
    print(f"  rx: mean={rx.mean().item():.6f}, std={rx.std().item():.6f}, max abs={torch.max(torch.abs(rx)).item():.6f}")
    print(f"  ry: mean={ry.mean().item():.6f}, std={ry.std().item():.6f}, max abs={torch.max(torch.abs(ry)).item():.6f}")
    print(f"  rvx: mean={rvx.mean().item():.6f}, std={rvx.std().item():.6f}, max abs={torch.max(torch.abs(rvx)).item():.6f}")
    print(f"  rvy: mean={rvy.mean().item():.6f}, std={rvy.std().item():.6f}, max abs={torch.max(torch.abs(rvy)).item():.6f}")
    print()

    # Check for NaN values
    has_nan = torch.isnan(rx).any() or torch.isnan(ry).any() or torch.isnan(rvx).any() or torch.isnan(rvy).any()
    print(f"Contains NaN values: {has_nan.item()}")
    print()

    return rx, ry, rvx, rvy

def compute_trajectory_metrics(df):
    """Compute trajectory quality metrics."""
    print("=== TRAJECTORY QUALITY METRICS ===")

    # Extract values
    t = df['t'].values
    x = df['x'].values
    y = df['y'].values
    vx = df['vx'].values
    vy = df['vy'].values
    ux = df['ux'].values
    uy = df['uy'].values

    # Path length
    dx = np.diff(x)
    dy = np.diff(y)
    path_length = np.sum(np.sqrt(dx**2 + dy**2))

    # Flight time (assuming t goes from 0 to 1)
    flight_time = t[-1] - t[0]

    # Energy: integral of ux^2 + uy^2 dt
    # Using trapezoidal rule
    energy_integrand = ux**2 + uy**2
    energy = np.trapz(energy_integrand, t)

    # Smoothness: integral of (dux/dt)^2 + (duy/dt)^2 dt
    # Approximate derivatives using finite differences
    if len(t) > 1:
        dux_dt = np.gradient(ux, t)
        duy_dt = np.gradient(uy, t)  # Corrected: gradient of uy, not vy
        smoothness_integrand = dux_dt**2 + duy_dt**2
        smoothness = np.trapz(smoothness_integrand, t)
    else:
        smoothness = 0.0

    # Curvature: |dx/dt * d2y/dt2 - dy/dt * d2x/dt2| / (dx/dt^2 + dy/dt^2)^(3/2)
    if len(t) > 2:
        dx_dt = np.gradient(x, t)
        dy_dt = np.gradient(y, t)
        d2x_dt2 = np.gradient(dx_dt, t)
        d2y_dt2 = np.gradient(dy_dt, t)

        numerator = np.abs(dx_dt * d2y_dt2 - dy_dt * d2x_dt2)
        denominator = (dx_dt**2 + dy_dt**2)**(1.5)
        # Avoid division by zero
        denominator = np.where(denominator == 0, 1e-10, denominator)
        curvature = numerator / denominator
        avg_curvature = np.mean(curvature)
        max_curvature = np.max(curvature)
    else:
        avg_curvature = 0.0
        max_curvature = 0.0

    print(f"Path length: {path_length:.6f} m")
    print(f"Flight time: {flight_time:.6f} s")
    print(f"Energy index: {energy:.6f}")
    print(f"Smoothness index: {smoothness:.6f}")
    print(f"Average curvature: {avg_curvature:.6f}")
    print(f"Maximum curvature: {max_curvature:.6f}")
    print()

    return {
        'path_length': path_length,
        'flight_time': flight_time,
        'energy': energy,
        'smoothness': smoothness,
        'avg_curvature': avg_curvature,
        'max_curvature': max_curvature
    }

def main():
    print("Evaluating UAV PINN trajectory from checkpoint...")
    print("=" * 60)

    # Load trajectory from checkpoint
    traj_file = 'evaluation/trajectory_from_checkpoint.csv'
    t, x, y, vx, vy, ux, uy, df = load_trajectory_from_csv(traj_file)

    print(f"Loaded trajectory with shape: {t.shape}")
    print(f"Time range: [{t.min().item():.6f}, {t.max().item():.6f}]")
    print()

    # Check boundary conditions
    error_t0, error_t1 = check_boundary_conditions(t, x, y, vx, vy)

    # Check physics residuals
    rx, ry, rvx, rvy = check_physics_residuals(t, x, y, vx, vy, ux, uy)

    # Compute trajectory metrics
    metrics = compute_trajectory_metrics(df)

    # Summary
    print("=== SUMMARY ===")
    print(f"Boundary condition error (t=0): {error_t0:.6f}")
    print(f"Boundary condition error (t=1): {error_t1:.6f}")
    print(f"Physics residuals max abs: {max(torch.max(torch.abs(rx)), torch.max(torch.abs(ry)), torch.max(torch.abs(rvx)), torch.max(torch.abs(rvy))).item():.6f}")
    print(f"Path length: {metrics['path_length']:.6f} m")
    print(f"Flight time: {metrics['flight_time']:.6f} s")


if __name__ == "__main__":
    main()