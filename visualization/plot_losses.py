import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np


def plot_losses(csv_path, save_dir="./plots"):
    """
    Plot loss curves from training log CSV.

    Args:
        csv_path: Path to training log CSV
        save_dir: Directory to save plots
    """
    # Read CSV
    df = pd.read_csv(csv_path)

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Plot individual loss components
    plt.figure(figsize=(15, 10))

    # Total loss
    plt.subplot(2, 3, 1)
    plt.plot(df['epoch'], df['total_loss'], 'b-', linewidth=2)
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    # Physics loss
    plt.subplot(2, 3, 2)
    plt.plot(df['epoch'], df['physics_loss'], 'r-', linewidth=2)
    plt.title('Physics Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    # Boundary loss
    plt.subplot(2, 3, 3)
    plt.plot(df['epoch'], df['boundary_loss'], 'g-', linewidth=2)
    plt.title('Boundary Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    # Obstacle loss
    plt.subplot(2, 3, 4)
    plt.plot(df['epoch'], df['obstacle_loss'], 'm-', linewidth=2)
    plt.title('Obstacle Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    # Smoothness loss
    plt.subplot(2, 3, 5)
    plt.plot(df['epoch'], df['smoothness_loss'], 'c-', linewidth=2)
    plt.title('Smoothness Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    # Energy loss
    plt.subplot(2, 3, 6)
    plt.plot(df['epoch'], df['energy_loss'], 'y-', linewidth=2)
    plt.title('Energy Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.yscale('log')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Create a combined plot with all losses
    plt.figure(figsize=(12, 8))
    plt.plot(df['epoch'], df['total_loss'], label='Total Loss', linewidth=2)
    plt.plot(df['epoch'], df['physics_loss'], label='Physics Loss', linewidth=2)
    plt.plot(df['epoch'], df['boundary_loss'], label='Boundary Loss', linewidth=2)
    plt.plot(df['epoch'], df['obstacle_loss'], label='Obstacle Loss', linewidth=2)
    plt.plot(df['epoch'], df['smoothness_loss'], label='Smoothness Loss', linewidth=2)
    plt.plot(df['epoch'], df['energy_loss'], label='Energy Loss', linewidth=2)
    plt.title('All Loss Components')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.savefig(os.path.join(save_dir, 'all_losses.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Loss plots saved to {save_dir}")


def plot_live_losses(csv_path, save_dir="./plots", update_interval=100):
    """
    Update loss plots live during training (called periodically).

    Args:
        csv_path: Path to training log CSV
        save_dir: Directory to save plots
        update_interval: Update every N epochs
    """
    # This function is designed to be called from a callback during training
    # It reads the current CSV and updates the plots
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    if len(df) < 2:
        return

    # Only update if we have new data since last call
    # In practice, this would be managed by a callback that tracks last epoch plotted
    plot_losses(csv_path, save_dir)