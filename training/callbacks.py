import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Callable
import csv


class TrainingCallback:
    """
    Base class for training callbacks.
    """

    def on_train_begin(self, trainer):
        """Called at the beginning of training."""
        pass

    def on_epoch_end(self, trainer, epoch, logs: Dict[str, float]):
        """Called at the end of each epoch."""
        pass

    def on_train_end(self, trainer):
        """Called at the end of training."""
        pass


class LiveMetricsCallback(TrainingCallback):
    """
    Callback for live metrics logging and plotting.
    """

    def __init__(self, plot_dir="./plots", plot_every=100):
        """
        Initialize live metrics callback.

        Args:
            plot_dir: Directory to save plots
            plot_every: Plot every N epochs
        """
        self.plot_dir = plot_dir
        self.plot_every = plot_every
        os.makedirs(plot_dir, exist_ok=True)

        # Initialize lists for plotting
        self.epochs = []
        self.total_losses = []
        self.physics_losses = []
        self.boundary_losses = []
        self.obstacle_losses = []
        self.smoothness_losses = []
        self.energy_losses = []

    def on_epoch_end(self, trainer, epoch, logs: Dict[str, float]):
        """Log metrics and update plots."""
        self.epochs.append(epoch)
        self.total_losses.append(logs.get('total', 0))
        self.physics_losses.append(logs.get('physics', 0))
        self.boundary_losses.append(logs.get('boundary', 0))
        self.obstacle_losses.append(logs.get('obstacle', 0))
        self.smoothness_losses.append(logs.get('smoothness', 0))
        self.energy_losses.append(logs.get('energy', 0))

        # Plot every N epochs
        if (epoch + 1) % self.plot_every == 0:
            self._plot_losses()

    def _plot_losses(self):
        """Plot and save loss curves."""
        plt.figure(figsize=(12, 8))

        plt.subplot(2, 3, 1)
        plt.plot(self.epochs, self.total_losses, 'b-', linewidth=2)
        plt.title('Total Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.subplot(2, 3, 2)
        plt.plot(self.epochs, self.physics_losses, 'r-', linewidth=2)
        plt.title('Physics Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.subplot(2, 3, 3)
        plt.plot(self.epochs, self.boundary_losses, 'g-', linewidth=2)
        plt.title('Boundary Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.subplot(2, 3, 4)
        plt.plot(self.epochs, self.obstacle_losses, 'm-', linewidth=2)
        plt.title('Obstacle Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.subplot(2, 3, 5)
        plt.plot(self.epochs, self.smoothness_losses, 'c-', linewidth=2)
        plt.title('Smoothness Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.subplot(2, 3, 6)
        plt.plot(self.epochs, self.energy_losses, 'y-', linewidth=2)
        plt.title('Energy Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_dir, f'losses_epoch_{self.epochs[-1]}.png'), dpi=150)
        plt.close()


class TrajectoryEvaluationCallback(TrainingCallback):
    """
    Callback for evaluating trajectory during training.
    """

    def __init__(self, initial_conditions, obstacle_centers, obstacle_radius,
                 eval_every=50, csv_dir="./logs"):
        """
        Initialize trajectory evaluation callback.

        Args:
            initial_conditions: Initial state [t0, x0, y0, vx0, vy0]
            obstacle_centers: List of obstacle center coordinates
            obstacle_radius: Radius of obstacles
            eval_every: Evaluate every N epochs
            csv_dir: Directory to save trajectory CSV
        """
        self.initial_conditions = np.array(initial_conditions, dtype=np.float32)
        self.obstacle_centers = np.array(obstacle_centers, dtype=np.float32)
        self.obstacle_radius = obstacle_radius
        self.eval_every = eval_every
        self.csv_dir = csv_dir
        os.makedirs(csv_dir, exist_ok=True)

        # CSV file for trajectory
        self.trajectory_csv = os.path.join(csv_dir, "trajectory.csv")
        self._init_trajectory_csv()

    def _init_trajectory_csv(self):
        """Initialize trajectory CSV file."""
        headers = ['epoch', 't', 'x', 'y', 'vx', 'vy', 'ux', 'uy',
                   'smoothness', 'min_obstacle_dist', 'energy']
        with open(self.trajectory_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def on_epoch_end(self, trainer, epoch, logs: Dict[str, float]):
        """Evaluate trajectory and log metrics."""
        if (epoch + 1) % self.eval_every == 0:
            self._evaluate_and_log_trajectory(trainer, epoch)

    def _evaluate_and_log_trajectory(self, trainer, epoch):
        """Evaluate trajectory and save to CSV."""
        self.model = trainer.model
        self.model.eval()

        with torch.no_grad():
            # Predict trajectory (this is a placeholder - actual implementation depends on model)
            # We assume the model can predict control inputs given state and time
            # For simplicity, we'll generate a dummy trajectory here
            # In practice, you would integrate the dynamics using the model's predictions

            # Dummy trajectory generation (replace with actual model prediction)
            t = np.linspace(0, 10, 100)
            x = self.initial_conditions[1] + 0.1 * t
            y = self.initial_conditions[2] + 0.1 * t
            vx = np.full_like(t, 0.1)
            vy = np.full_like(t, 0.1)
            ux = np.zeros_like(t)
            uy = np.zeros_like(t)

            # Compute metrics
            smoothness = np.mean(np.sqrt(np.gradient(vx)**2 + np.gradient(vy)**2))
            min_obstacle_dist = self._compute_min_obstacle_distance(x, y)
            energy = np.trapz(ux**2 + uy**2, t)

            # Save trajectory point (we'll save the final point or average? Let's save the whole trajectory per epoch)
            # Instead, we'll save summary statistics for the trajectory at this epoch
            with open(self.trajectory_csv, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch, t[-1], x[-1], y[-1], vx[-1], vy[-1], ux[-1], uy[-1],
                    smoothness, min_obstacle_dist, energy
                ])

    def _compute_min_obstacle_distance(self, x, y):
        """Compute minimum distance to obstacles."""
        if len(self.obstacle_centers) == 0:
            return float('inf')
        distances = []
        for center in self.obstacle_centers:
            dist = np.sqrt((x - center[0])**2 + (y - center[1])**2)
            distances.append(np.min(dist))
        return np.min(distances) if distances else float('inf')


class CheckpointCallback(TrainingCallback):
    """
    Callback for saving checkpoints (additional to trainer's checkpointing).
    """

    def __init__(self, checkpoint_dir="./checkpoints", save_every=100):
        """
        Initialize checkpoint callback.

        Args:
            checkpoint_dir: Directory to save checkpoints
            save_every: Save every N epochs
        """
        self.checkpoint_dir = checkpoint_dir
        self.save_every = save_every
        os.makedirs(checkpoint_dir, exist_ok=True)

    def on_epoch_end(self, trainer, epoch, logs: Dict[str, float]):
        """Save checkpoint if interval matches."""
        if (epoch + 1) % self.save_every == 0:
            checkpoint_path = os.path.join(
                self.checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pth"
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': trainer.model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'loss': logs.get('total', 0),
            }, checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path}")


class EarlyStoppingCallback(TrainingCallback):
    """
    Callback for early stopping.
    """

    def __init__(self, patience=50, min_delta=1e-6):
        """
        Initialize early stopping callback.

        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def on_epoch_end(self, trainer, epoch, logs: Dict[str, float]):
        """Check for early stopping condition."""
        current_loss = logs.get('total', float('inf'))
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True
            print(f"Early stopping triggered at epoch {epoch+1}")