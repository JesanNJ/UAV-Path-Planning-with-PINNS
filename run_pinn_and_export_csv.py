import torch
import numpy as np
import pandas as pd
import os
from models.pinn import PINN

def load_latest_checkpoint(model, checkpoint_dir='training/training/logs'):
    """
    Load the latest checkpoint from the directory.
    """
    latest_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    if os.path.exists(latest_path):
        print(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path, map_location='cpu')
        # The checkpoint might have different structure; we assume it has 'model_state_dict'
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # If the checkpoint is the entire model (like in some cases)
            model.load_state_dict(checkpoint)
        print("Checkpoint loaded.")
    else:
        print("No checkpoint found. Using randomly initialized model.")
    return model

def generate_and_export_csv():
    """
    Generate trajectory data from the PINN model (with optional checkpoint) and export to CSV
    """
    print("Generating trajectory data from PINN model...")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize model
    model = PINN().to(device)

    # Load latest checkpoint if available
    model = load_latest_checkpoint(model)

    # Generate trajectory
    model.eval()
    with torch.no_grad():
        # Generate trajectory from t=0 to t=1 (normalized time)
        t_eval = torch.linspace(0, 1, 100).unsqueeze(1).to(device)
        pred = model(t_eval)
        x = pred[:, 0].cpu().numpy()
        y = pred[:, 1].cpu().numpy()
        vx = pred[:, 2].cpu().numpy()
        vy = pred[:, 3].cpu().numpy()
        ux = pred[:, 4].cpu().numpy()
        uy = pred[:, 5].cpu().numpy()
        t = t_eval[:, 0].cpu().numpy()

    # Create trajectory data array: [t, x, y, vx, vy, ux, uy]
    trajectory_data = np.column_stack([
        t, x, y, vx, vy, ux, uy
    ])

    # Create DataFrame with appropriate column names
    df = pd.DataFrame(trajectory_data, columns=[
        't', 'x', 'y', 'vx', 'vy', 'ux', 'uy'
    ])

    # Ensure the directory exists
    os.makedirs('evaluation', exist_ok=True)

    # Save to CSV
    save_path = 'evaluation/trajectory.csv'
    df.to_csv(save_path, index=False)

    print(f"Trajectory exported to {save_path}")
    print(f"Data shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    return save_path

if __name__ == "__main__":
    generate_and_export_csv()