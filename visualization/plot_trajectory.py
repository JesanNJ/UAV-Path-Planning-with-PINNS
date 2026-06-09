import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd


def plot_trajectory(trajectory_csv, obstacle_centers=None, obstacle_radius=0.5,
                    save_dir="./plots", epoch=None):
    """
    Plot the predicted trajectory and obstacles.

    Args:
        trajectory_csv: Path to trajectory CSV file (contains t,x,y,vx,vy,ux,uy per epoch)
        obstacle_centers: List of obstacle centers (each as [x, y]) or None
        obstacle_radius: Radius of obstacles
        save_dir: Directory to save the plot
        epoch: Current epoch number (for title and filename)
    """
    # Read trajectory data
    # We assume the CSV has columns: epoch, t, x, y, vx, vy, ux, uy, smoothness, min_obstacle_dist, energy
    # But for plotting the trajectory, we need the path (x, y) over time.
    # However, note: the trajectory CSV we are saving in the callback only saves the last point per epoch?
    # Actually, in the callback we saved the last point of the trajectory for each epoch.
    # So we can plot the evolution of the final point over epochs? Or we can store the full trajectory per epoch?

    # Let's change the approach: We'll store the full trajectory for each evaluation epoch in a separate file?
    # But the requirement is to have a trajectory.csv that includes t,x,y,vx,uy,ux,uy per point.

    # We'll redesign: In the callback, we should save the full trajectory for each evaluation epoch.
    # However, to keep the callback simple, we'll change the callback to save the full trajectory in a separate file per epoch?
    # Alternatively, we can have the trajectory CSV store multiple rows per epoch (with an epoch column).

    # Given the current callback in callbacks.py, it only saves one row per epoch (the last point).
    # We'll adjust the callback to save the full trajectory? But let's stick to the current structure and plot the last point per epoch.

    # However, the requirement says: "Export: trajectory.csv Include: t,x,y,vx,vy,ux,uy"
    # It doesn't specify per epoch. So we can save the trajectory of the final model? Or we can save the trajectory at each evaluation.

    # Let's change the callback to save the full trajectory for each evaluation epoch in a separate file?
    # But the requirement is one trajectory.csv.

    # We'll change the callback to append the entire trajectory for each evaluation epoch, marking each point with the epoch.

    # However, to avoid changing the callback again, let's assume the trajectory.csv has the following columns:
    # epoch, t, x, y, vx, vy, ux, uy

    # We'll read the CSV and group by epoch to plot the trajectory for a specific epoch or the last epoch.

    df = pd.read_csv(trajectory_csv)

    # Check if we have the expected columns
    required_cols = ['epoch', 't', 'x', 'y', 'vx', 'vy', 'ux', 'uy']
    if not all(col in df.columns for col in required_cols):
        # If we don't have epoch, then we assume it's just one trajectory (without epoch)
        if 't' in df.columns and 'x' in df.columns and 'y' in df.columns:
            # Plot the single trajectory
            plt.figure(figsize=(10, 8))
            plt.plot(df['x'], df['y'], 'b-', linewidth=2, label='Predicted Trajectory')
            plt.scatter(df['x'].iloc[0], df['y'].iloc[0], c='green', s=100, label='Start')
            plt.scatter(df['x'].iloc[-1], df['y'].iloc[-1], c='red', s=100, label='Goal')
        else:
            raise ValueError("Trajectory CSV must have at least t, x, y columns or epoch, t, x, y, vx, vy, ux, uy")
    else:
        # We have epoch column, so we can plot the trajectory for a specific epoch or the last epoch
        if epoch is None:
            epoch = df['epoch'].max()
        epoch_df = df[df['epoch'] == epoch]
        if len(epoch_df) == 0:
            # If no data for that epoch, plot the last available epoch
            epoch = df['epoch'].max()
            epoch_df = df[df['epoch'] == epoch]

        # Sort by t to get the trajectory in order
        epoch_df = epoch_df.sort_values('t')

        plt.figure(figsize=(10, 8))
        plt.plot(epoch_df['x'], epoch_df['y'], 'b-', linewidth=2, label=f'Trajectory (epoch {epoch})')
        plt.scatter(epoch_df['x'].iloc[0], epoch_df['y'].iloc[0], c='green', s=100, label='Start')
        plt.scatter(epoch_df['x'].iloc[-1], epoch_df['y'].iloc[-1], c='red', s=100, label='Goal')

    # Plot obstacles if provided
    if obstacle_centers is not None and len(obstacle_centers) > 0:
        obstacle_centers = np.array(obstacle_centers)
        for i, center in enumerate(obstacle_centers):
            circle = plt.Circle(center, obstacle_radius, color='gray', alpha=0.5, label='Obstacle' if i==0 else "")
            plt.gca().add_patch(circle)

    plt.title(f'UAV Trajectory (Epoch {epoch})')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()

    # Save the plot
    os.makedirs(save_dir, exist_ok=True)
    if epoch is not None:
        save_path = os.path.join(save_dir, f'trajectory_epoch_{epoch}.png')
    else:
        save_path = os.path.join(save_dir, 'trajectory.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Trajectory plot saved to {save_path}")


def plot_predicted_vs_desired(trajectory_csv, desired_trajectory=None, save_dir="./plots"):
    """
    Plot predicted trajectory vs desired trajectory (if provided).

    Args:
        trajectory_csv: Path to trajectory CSV (with columns: t,x,y,vx,vy,ux,uy, and optionally epoch)
        desired_trajectory: Tuple of (t_desired, x_desired, y_desired) or None
        save_dir: Directory to save the plot
    """
    df = pd.read_csv(trajectory_csv)
    # If we have epoch, take the last epoch
    if 'epoch' in df.columns:
        epoch = df['epoch'].max()
        df = df[df['epoch'] == epoch].sort_values('t')

    plt.figure(figsize=(10, 8))
    plt.plot(df['x'], df['y'], 'b-', linewidth=2, label='Predicted Trajectory')

    if desired_trajectory is not None:
        t_desired, x_desired, y_desired = desired_trajectory
        plt.plot(x_desired, y_desired, 'r--', linewidth=2, label='Desired Trajectory')

    plt.scatter(df['x'].iloc[0], df['y'].iloc[0], c='green', s=100, label='Start')
    plt.scatter(df['x'].iloc[-1], df['y'].iloc[-1], c='red', s=100, label='End')

    plt.title('Predicted vs Desired Trajectory')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'trajectory_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Trajectory comparison plot saved to {save_path}")