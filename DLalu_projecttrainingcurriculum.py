import torch
import numpy as np

class CurriculumScheduler:
    """
    Curriculum Scheduler for dynamically adjusting loss weights during PINN training.
    """
    def __init__(self, total_epochs, boundary_weight_start=2.0, boundary_weight_end=0.5,
                 physics_weight_start=0.5, physics_weight_end=2.0,
                 obstacle_weight_start=0.5, obstacle_weight_end=2.0,
                 smoothness_weight_start=0.1, smoothness_weight_end=0.1,
                 energy_weight_start=0.1, energy_weight_end=0.1):
        """
        Initialize the curriculum scheduler.

        Args:
            total_epochs (int): Total number of training epochs.
            boundary_weight_start (float): Initial weight for boundary loss.
            boundary_weight_end (float): Final weight for boundary loss.
            physics_weight_start (float): Initial weight for physics loss.
            physics_weight_end (float): Final weight for physics loss.
            obstacle_weight_start (float): Initial weight for obstacle loss.
            obstacle_weight_end (float): Final weight for obstacle loss.
            smoothness_weight_start (float): Initial weight for smoothness loss.
            smoothness_weight_end (float): Final weight for smoothness loss.
            energy_weight_start (float): Initial weight for energy loss.
            energy_weight_end (float): Final weight for energy loss.
        """
        self.total_epochs = total_epochs
        self.boundary_weight_start = boundary_weight_start
        self.boundary_weight_end = boundary_weight_end
        self.physics_weight_start = physics_weight_start
        self.physics_weight_end = physics_weight_end
        self.obstacle_weight_start = obstacle_weight_start
        self.obstacle_weight_end = obstacle_weight_end
        self.smoothness_weight_start = smoothness_weight_start
        self.smoothness_weight_end = smoothness_weight_end
        self.energy_weight_start = energy_weight_start
        self.energy_weight_end = energy_weight_end

    def get_weights(self, epoch):
        """
        Compute loss weights for the current epoch using linear scheduling.

        Args:
            epoch (int): Current epoch index (0-based).

        Returns:
            dict: Dictionary of weights for each loss component.
        """
        # Clamp epoch to [0, total_epochs]
        epoch = max(0, min(epoch, self.total_epochs))
        progress = epoch / self.total_epochs

        # Linear interpolation for each weight
        boundary_weight = self.boundary_weight_start + progress * (self.boundary_weight_end - self.boundary_weight_start)
        physics_weight = self.physics_weight_start + progress * (self.physics_weight_end - self.physics_weight_start)
        obstacle_weight = self.obstacle_weight_start + progress * (self.obstacle_weight_end - self.obstacle_weight_start)
        smoothness_weight = self.smoothness_weight_start + progress * (self.smoothness_weight_end - self.smoothness_weight_start)
        energy_weight = self.energy_weight_start + progress * (self.energy_weight_end - self.energy_weight_start)

        return {
            'boundary_weight': boundary_weight,
            'physics_weight': physics_weight,
            'obstacle_weight': obstacle_weight,
            'smoothness_weight': smoothness_weight,
            'energy_weight': energy_weight
        }
