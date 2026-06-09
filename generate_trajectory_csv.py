import torch
import numpy as np
import pandas as pd
import os
from training.trainer import PINNTrainer
from training.curriculum import CurriculumScheduler
from training.logger import PINNLogger
from models.pinn import PINN

def generate_and_export_csv():
    """
    Generate trajectory data from the PINN model and export to CSV
    without running the full training process.
    """
    print("Generating trajectory data from PINN model...")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize model
    model = PINN().to(device)

    # Initialize optimizer and scheduler (needed for trainer)
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)

    # Initialize curriculum scheduler and logger
    curriculum_scheduler = CurriculumScheduler(total_epochs=1)  # Just need it for initialization
    logger = PINNLogger('training/logs')

    # Initialize trainer
    trainer = PINNTrainer(model, optimizer, scheduler, curriculum_scheduler, logger, device)

    # Generate trajectory (similar to evaluate_trajectory but without training)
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