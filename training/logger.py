import csv
import os
import torch
import numpy as np
from datetime import datetime

class PINNLogger:
    """
    Logging system for PINN training.
    Handles CSV logging, checkpoint saving, and metrics tracking.
    """

    def __init__(self, log_dir="./logs"):
        """
        Initialize logger.

        Args:
            log_dir: Directory to save logs and checkpoints
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Initialize CSV log file
        self.csv_path = os.path.join(log_dir, "training_log.csv")
        self._init_csv()

        # Track best loss for checkpointing
        self.best_loss = float('inf')

    def _init_csv(self):
        """Initialize CSV file with headers."""
        headers = ['epoch', 'total_loss', 'physics_loss', 'boundary_loss',
                  'obstacle_loss', 'smoothness_loss', 'energy_loss', 'learning_rate']

        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def log_epoch(self, epoch, losses, lr=1e-3):
        """
        Log epoch metrics to CSV.

        Args:
            epoch: Current epoch number
            losses: Dictionary of loss components
            lr: Current learning rate
        """
        row = [
            epoch,
            losses.get('total', 0.0),
            losses.get('physics', 0.0),
            losses.get('boundary', 0.0),
            losses.get('obstacle', 0.0),
            losses.get('smoothness', 0.0),
            losses.get('energy', 0.0),
            lr
        ]

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def save_checkpoint(self, model, optimizer, epoch, loss, is_best=False):
        """
        Save model checkpoint.

        Args:
            model: PINN model
            optimizer: Optimizer
            epoch: Current epoch
            loss: Current loss value
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
        }

        # Save latest checkpoint
        latest_path = os.path.join(self.log_dir, "latest_checkpoint.pth")
        torch.save(checkpoint, latest_path)

        # Save best checkpoint if applicable
        if is_best or loss < self.best_loss:
            self.best_loss = loss
            best_path = os.path.join(self.log_dir, "best_checkpoint.pth")
            torch.save(checkpoint, best_path)
            print(f"New best model saved at epoch {epoch} with loss {loss:.6f}")

    def load_checkpoint(self, model, optimizer, checkpoint_path):
        """
        Load model checkpoint.

        Args:
            model: PINN model
            optimizer: Optimizer
            checkpoint_path: Path to checkpoint file

        Returns:
            tuple: (model, optimizer, start_epoch, best_loss)
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        self.best_loss = checkpoint.get('loss', float('inf'))

        print(f"Loaded checkpoint from epoch {start_epoch}")
        return model, optimizer, start_epoch, self.best_loss

    def get_latest_epoch(self):
        """
        Get the latest epoch from CSV log.

        Returns:
            int: Latest epoch number, or 0 if no log exists
        """
        if not os.path.exists(self.csv_path):
            return 0

        try:
            with open(self.csv_path, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                rows = list(reader)
                if rows:
                    last_row = rows[-1]
                    return int(last_row[0]) + 1  # Next epoch to train
                return 0
        except Exception:
            return 0