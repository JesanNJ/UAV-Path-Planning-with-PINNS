import torch
import numpy as np

class CurriculumScheduler:
    """
    Curriculum Scheduler for dynamically adjusting loss weights during PINN training.
    Enhanced with adaptive weighting options and improved scheduling strategies.
    """
    def __init__(self, total_epochs, boundary_weight_start=5.0, boundary_weight_end=0.5,
                 physics_weight_start=0.5, physics_weight_end=3.0,
                 obstacle_weight_start=0.5, obstacle_weight_end=2.0,
                 smoothness_weight_start=0.05, smoothness_weight_end=0.05,
                 energy_weight_start=0.01, energy_weight_end=0.01,
                 schedule_type='linear', adaptive=False):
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
            schedule_type (str): Type of scheduling ('linear', 'cosine', 'step').
            adaptive (bool): Whether to use adaptive weighting based on loss magnitudes.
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
        self.schedule_type = schedule_type
        self.adaptive = adaptive

        # For adaptive weighting, track loss history
        if self.adaptive:
            self.loss_history = {
                'boundary': [],
                'physics': [],
                'obstacle': [],
                'smoothness': [],
                'energy': []
            }
            self.target_loss_ratio = {
                'boundary': 1.0,
                'physics': 1.0,
                'obstacle': 1.0,
                'smoothness': 1.0,
                'energy': 1.0
            }

    def get_weights(self, epoch):
        """
        Compute loss weights for the current epoch using specified scheduling.

        Args:
            epoch (int): Current epoch index (0-based).

        Returns:
            dict: Dictionary of weights for each loss component.
        """
        # Clamp epoch to [0, total_epochs]
        epoch = max(0, min(epoch, self.total_epochs))
        progress = epoch / self.total_epochs

        # Compute base weights based on schedule type
        if self.schedule_type == 'linear':
            boundary_weight = self._linear_interpolation(progress, self.boundary_weight_start, self.boundary_weight_end)
            physics_weight = self._linear_interpolation(progress, self.physics_weight_start, self.physics_weight_end)
            obstacle_weight = self._linear_interpolation(progress, self.obstacle_weight_start, self.obstacle_weight_end)
            smoothness_weight = self._linear_interpolation(progress, self.smoothness_weight_start, self.smoothness_weight_end)
            energy_weight = self._linear_interpolation(progress, self.energy_weight_start, self.energy_weight_end)

        elif self.schedule_type == 'cosine':
            boundary_weight = self._cosine_interpolation(progress, self.boundary_weight_start, self.boundary_weight_end)
            physics_weight = self._cosine_interpolation(progress, self.physics_weight_start, self.physics_weight_end)
            obstacle_weight = self._cosine_interpolation(progress, self.obstacle_weight_start, self.obstacle_weight_end)
            smoothness_weight = self._cosine_interpolation(progress, self.smoothness_weight_start, self.smoothness_weight_end)
            energy_weight = self._cosine_interpolation(progress, self.energy_weight_start, self.energy_weight_end)

        elif self.schedule_type == 'step':
            # Step decay: change weights at specific epochs
            boundary_weight = self._step_interpolation(epoch, self.boundary_weight_start, self.boundary_weight_end)
            physics_weight = self._step_interpolation(epoch, self.physics_weight_start, self.physics_weight_end)
            obstacle_weight = self._step_interpolation(epoch, self.obstacle_weight_start, self.obstacle_weight_end)
            smoothness_weight = self._step_interpolation(epoch, self.smoothness_weight_start, self.smoothness_weight_end)
            energy_weight = self._step_interpolation(epoch, self.energy_weight_start, self.energy_weight_end)
        else:
            # Default to linear
            boundary_weight = self._linear_interpolation(progress, self.boundary_weight_start, self.boundary_weight_end)
            physics_weight = self._linear_interpolation(progress, self.physics_weight_start, self.physics_weight_end)
            obstacle_weight = self._linear_interpolation(progress, self.obstacle_weight_start, self.obstacle_weight_end)
            smoothness_weight = self._linear_interpolation(progress, self.smoothness_weight_start, self.smoothness_weight_end)
            energy_weight = self._linear_interpolation(progress, self.energy_weight_start, self.energy_weight_end)

        # Apply adaptive weighting if enabled
        if self.adaptive and len(self.loss_history['boundary']) > 10:
            boundary_weight, physics_weight, obstacle_weight, smoothness_weight, energy_weight = \
                self._compute_adaptive_weights(boundary_weight, physics_weight, obstacle_weight,
                                             smoothness_weight, energy_weight)

        return {
            'boundary': boundary_weight,
            'physics': physics_weight,
            'obstacle': obstacle_weight,
            'smoothness': smoothness_weight,
            'energy': energy_weight
        }

    def _linear_interpolation(self, progress, start_val, end_val):
        """Linear interpolation between start and end values."""
        return start_val + progress * (end_val - start_val)

    def _cosine_interpolation(self, progress, start_val, end_val):
        """Cosine interpolation between start and end values."""
        return start_val + (end_val - start_val) * 0.5 * (1 - np.cos(np.pi * progress))

    def _step_interpolation(self, epoch, start_val, end_val):
        """Step function interpolation with decay at mid and late training."""
        if epoch < self.total_epochs * 0.3:
            return start_val
        elif epoch < self.total_epochs * 0.7:
            # Linear transition in middle phase
            progress_mid = (epoch - self.total_epochs * 0.3) / (self.total_epochs * 0.4)
            return start_val + progress_mid * (end_val - start_val)
        else:
            return end_val

    def _compute_adaptive_weights(self, boundary_weight, physics_weight, obstacle_weight,
                                smoothness_weight, energy_weight):
        """
        Compute adaptive weights based on recent loss history to balance loss magnitudes.
        """
        # Get recent average losses (last 10 epochs)
        recent_losses = {}
        for key in ['boundary', 'physics', 'obstacle', 'smoothness', 'energy']:
            if len(self.loss_history[key]) >= 10:
                recent_losses[key] = np.mean(self.loss_history[key][-10:])
            else:
                recent_losses[key] = 1.0  # Default if not enough history

        # Compute weight adjustments to balance losses
        # If a loss is too high, decrease its weight; if too low, increase its weight
        avg_loss = np.mean(list(recent_losses.values()))
        if avg_loss > 0:
            loss_ratios = {key: recent_losses[key] / avg_loss for key in recent_losses}

            # Adjust weights inversely proportional to loss ratios
            # Clamp adjustments to prevent extreme values
            adjustment_factor = 0.1  # Conservative adjustment
            boundary_weight *= np.clip(1.0 / (loss_ratios['boundary'] + 1e-8),
                                     1.0 - adjustment_factor, 1.0 + adjustment_factor)
            physics_weight *= np.clip(1.0 / (loss_ratios['physics'] + 1e-8),
                                    1.0 - adjustment_factor, 1.0 + adjustment_factor)
            obstacle_weight *= np.clip(1.0 / (loss_ratios['obstacle'] + 1e-8),
                                     1.0 - adjustment_factor, 1.0 + adjustment_factor)
            smoothness_weight *= np.clip(1.0 / (loss_ratios['smoothness'] + 1e-8),
                                       1.0 - adjustment_factor, 1.0 + adjustment_factor)
            energy_weight *= np.clip(1.0 / (loss_ratios['energy'] + 1e-8),
                                   1.0 - adjustment_factor, 1.0 + adjustment_factor)

        return boundary_weight, physics_weight, obstacle_weight, smoothness_weight, energy_weight

    def update_loss_history(self, losses):
        """
        Update loss history for adaptive weighting.

        Args:
            losses (dict): Dictionary of loss components from current epoch.
        """
        if self.adaptive:
            for key in ['boundary', 'physics', 'obstacle', 'smoothness', 'energy']:
                if key in losses:
                    self.loss_history[key].append(losses[key])
                    # Keep history limited to prevent memory growth
                    if len(self.loss_history[key]) > 100:
                        self.loss_history[key] = self.loss_history[key][-100:]