import numpy as np
import pandas as pd
import os

def export_trajectory_to_csv(trajectory_data, save_path):
    """
    Export trajectory data to CSV file.

    Args:
        trajectory_data (np.ndarray): Array of shape (n_points, 7) with columns [t, x, y, vx, vy, ux, uy].
        save_path (str): Path to save the CSV file.
    """
    # Create a DataFrame with appropriate column names
    df = pd.DataFrame(trajectory_data, columns=['t', 'x', 'y', 'vx', 'vy', 'ux', 'uy'])

    # Ensure the directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Save to CSV
    df.to_csv(save_path, index=False)

    print(f"Trajectory exported to {save_path}")

def load_latest_trajectory(temp_dir='evaluation/temp'):
    """
    Load the latest trajectory data from the temporary directory.

    Args:
        temp_dir (str): Directory where trajectory data is saved as .npy files.

    Returns:
        np.ndarray: The latest trajectory data, or None if no data found.
    """
    if not os.path.exists(temp_dir):
        return None

    # List all .npy files in the temp directory
    files = [f for f in os.listdir(temp_dir) if f.endswith('.npy')]
    if not files:
        return None

    # Sort by epoch number (assuming format: trajectory_epoch_{epoch}.npy)
    files.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    latest_file = os.path.join(temp_dir, files[-1])

    # Load the data
    trajectory_data = np.load(latest_file)
    return trajectory_data