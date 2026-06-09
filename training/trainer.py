import torch
import torch.nn as nn
import numpy as np
import os
import time
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # Add current directory to path
from typing import Dict, List, Tuple, Optional
from logger import PINNLogger
from curriculum import CurriculumScheduler
from losses import check_finite_values, normalize_physics_losses

class PINNTrainer:
    """
    Trainer for Physics-Informed Neural Network (PINN) for UAV trajectory optimization.
    """
    def __init__(self, model, optimizer, scheduler, curriculum_scheduler, logger, device,
                 gradient_clip_val=1.0, early_stopping_patience=50, nan_tolerance=5):
        """
        Initialize the PINN trainer.

        Args:
            model (torch.nn.Module): The PINN model.
            optimizer (torch.optim.Optimizer): The optimizer.
            scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
            curriculum_scheduler (CurriculumScheduler): Curriculum scheduler for loss weights.
            logger (PINNLogger): Logger for training metrics.
            device (torch.device): Device to run training on.
            gradient_clip_val (float): Maximum gradient norm for gradient clipping.
            early_stopping_patience (int): Number of epochs to wait for improvement before stopping.
            nan_tolerance (int): Number of consecutive NaN occurrences before stopping.
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.curriculum_scheduler = curriculum_scheduler
        self.logger = logger
        self.device = device
        self.gradient_clip_val = gradient_clip_val
        self.early_stopping_patience = early_stopping_patience
        self.nan_tolerance = nan_tolerance
        self.nan_count = 0
        self.best_loss = float('inf')
        self.patience_counter = 0

        self.model.to(device)

    def compute_losses(self, collocation_points, boundary_conditions, obstacle_params):
        """
        Compute all loss components for the PINN.

        Args:
            collocation_points (torch.Tensor): Collocation points for physics loss.
            boundary_conditions (dict): Boundary conditions for boundary loss.
            obstacle_params (dict): Obstacle parameters for obstacle loss.

        Returns:
            dict: Dictionary of loss components.
        """
        # Ensure model is in training mode for gradient computation
        self.model.train()

        # Forward pass for collocation points
        pred = self.model(collocation_points)
        t = collocation_points[:, 0:1]
        x = pred[:, 0:1]
        y = pred[:, 1:1]
        vx = pred[:, 2:1]
        vy = pred[:, 3:1]
        ux = pred[:, 4:1]
        uy = pred[:, 5:1]

        # Physics loss: dynamics equations with normalization
        # dx/dt = vx, dy/dt = vy, dvx/dt = ux, dvy/dt = uy
        # We compute derivatives using autograd

        # For x
        dx_dt = torch.autograd.grad(
            outputs=x,
            inputs=t,
            grad_outputs=torch.ones_like(x),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dx_dt is None:
            dx_dt = torch.zeros_like(x)

        # For y
        dy_dt = torch.autograd.grad(
            outputs=y,
            inputs=t,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dy_dt is None:
            dy_dt = torch.zeros_like(y)

        # For vx
        dvx_dt = torch.autograd.grad(
            outputs=vx,
            inputs=t,
            grad_outputs=torch.ones_like(vx),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dvx_dt is None:
            dvx_dt = torch.zeros_like(vx)

        # For vy
        dvy_dt = torch.autograd.grad(
            outputs=vy,
            inputs=t,
            grad_outputs=torch.ones_like(vy),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dvy_dt is None:
            dvy_dt = torch.zeros_like(vy)

        # Normalized physics loss for better stability
        physics_loss = normalize_physics_losses(t, x, y, vx, vy, ux, uy)

        # Boundary loss: initial and final conditions
        boundary_loss = torch.tensor(0.0, device=self.device)

        # Initial condition loss
        if 'initial' in boundary_conditions:
            t_initial = boundary_conditions['initial']['t']
            target_initial = boundary_conditions['initial']['target']  # [x0, y0, vx0, vy0, ux0, uy0]
            pred_initial = self.model(t_initial)
            boundary_loss_initial = torch.mean((pred_initial - target_initial)**2)
        else:
            boundary_loss_initial = torch.tensor(0.0, device=self.device)

        # Final condition loss
        if 'final' in boundary_conditions:
            t_final = boundary_conditions['final']['t']
            target_final = boundary_conditions['final']['target']
            pred_final = self.model(t_final)
            boundary_loss_final = torch.mean((pred_final - target_final)**2)
        else:
            boundary_loss_final = torch.tensor(0.0, device=self.device)

        boundary_loss = boundary_loss_initial + boundary_loss_final

        # Obstacle loss: penalty for getting too close to obstacles
        obstacle_loss = torch.tensor(0.0, device=self.device)
        if 'centers' in obstacle_params and 'radii' in obstacle_params:
            centers = obstacle_params['centers']  # [n_obstacles, 2]
            radii = obstacle_params['radii']      # [n_obstacles]

            # We have multiple collocation points, we compute for each point
            points_xy = torch.cat([x, y], dim=1)  # [n_points, 2]
            points_xy = points_xy.unsqueeze(1)    # [n_points, 1, 2]
            centers = centers.unsqueeze(0)        # [1, n_obstacles, 2]

            # Compute distances: [n_points, n_obstacles]
            distances = torch.norm(points_xy - centers, dim=2)  # [n_points, n_obstacles]

            # Compute penalty for each point and obstacle
            # We penalize when distance < radius (safety margin)
            # Use a stable barrier function with clamping
            safety_margin = 0.1  # Small safety margin
            adjusted_radii = radii + safety_margin
            penalties = torch.clamp(adjusted_radii - distances, min=0)**2  # [n_points, n_obstacles]
            obstacle_loss = torch.mean(penalties)

        # Smoothness loss: penalize high acceleration (jerk)
        # Compute derivative of ux and uy (controls) w.r.t. t
        dux_dt = torch.autograd.grad(
            outputs=ux,
            inputs=t,
            grad_outputs=torch.ones_like(ux),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dux_dt is None:
            dux_dt = torch.zeros_like(ux)

        duy_dt = torch.autograd.grad(
            outputs=uy,
            inputs=t,
            grad_outputs=torch.ones_like(uy),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if duy_dt is None:
            duy_dt = torch.zeros_like(uy)

        smoothness_loss = torch.mean(dux_dt**2 + duy_dt**2)

        # Energy loss: penalize control effort (magnitude of control)
        energy_loss = torch.mean(ux**2 + uy**2)

        losses = {
            'physics': physics_loss,
            'boundary': boundary_loss,
            'obstacle': obstacle_loss,
            'smoothness': smoothness_loss,
            'energy': energy_loss
        }

        return losses

    def train_step(self, collocation_points, boundary_conditions, obstacle_params, epoch):
        """
        Perform a single training step with gradient clipping and NaN checks.

        Args:
            collocation_points (torch.Tensor): Collocation points.
            boundary_conditions (dict): Boundary conditions.
            obstacle_params (dict): Obstacle parameters.
            epoch (int): Current epoch.

        Returns:
            dict: Loss components for the step including gradient norm.
        """
        # Get current loss weights from curriculum scheduler
        weights_dict = self.curriculum_scheduler.get_weights(epoch)
        # Convert to the format expected in compute_losses weighting
        weights = {
            'boundary_weight': weights_dict['boundary'],
            'physics_weight': weights_dict['physics'],
            'obstacle_weight': weights_dict['obstacle'],
            'smoothness_weight': weights_dict['smoothness'],
            'energy_weight': weights_dict['energy']
        }

        # Ensure collocation points require gradients for physics loss computation
        collocation_points.requires_grad_(True)

        # Compute losses
        losses = self.compute_losses(collocation_points, boundary_conditions, obstacle_params)

        # Check for NaN or infinite values in losses
        has_nan = False
        for key, value in losses.items():
            if not torch.isfinite(value):
                has_nan = True
                break

        if has_nan:
            self.nan_count += 1
            print(f"Warning: NaN detected in losses at epoch {epoch}. Nan count: {self.nan_count}")
            # Return zero losses to prevent NaN propagation
            losses = {key: torch.tensor(0.0, device=self.device) for key in losses}
            losses['total'] = 0.0
            losses['grad_norm'] = 0.0
            return losses
        else:
            # Reset NaN counter if no NaN detected
            self.nan_count = 0

        # Compute weighted total loss
        total_loss = (
            weights['boundary_weight'] * losses['boundary'] +
            weights['physics_weight'] * losses['physics'] +
            weights['obstacle_weight'] * losses['obstacle'] +
            weights['smoothness_weight'] * losses['smoothness'] +
            weights['energy_weight'] * losses['energy']
        )

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()

        # Compute gradient norm before clipping
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        losses['grad_norm'] = total_norm

        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)

        self.optimizer.step()

        # Update learning rate scheduler
        if self.scheduler is not None:
            self.scheduler.step(total_loss)

        # Add total loss to losses dict for logging
        losses['total'] = total_loss.item()

        return losses

    def train(self, train_loader, epochs, eval_every=100, save_every=1000):
        """
        Train the PINN with early stopping and stability improvements.

        Args:
            train_loader (iterable): Iterator yielding batches of collocation points, boundary conditions, obstacle params.
            epochs (int): Number of training epochs.
            eval_every (int): Evaluate trajectory every N epochs.
            save_every (int): Save checkpoint every N epochs.
        """
        start_time = time.time()
        best_loss = float('inf')

        # Get starting epoch from logger (for resuming)
        start_epoch = self.logger.get_latest_epoch()
        if start_epoch > 0:
            print(f"Resuming training from epoch {start_epoch}")
            # Load the latest checkpoint
            latest_checkpoint = os.path.join(self.logger.log_dir, "latest_checkpoint.pth")
            if os.path.exists(latest_checkpoint):
                self.model, self.optimizer, loaded_epoch, _ = self.logger.load_checkpoint(
                    self.model, self.optimizer, latest_checkpoint
                )
                # Ensure we start from the correct epoch
                start_epoch = loaded_epoch + 1

        for epoch in range(start_epoch, epochs):
            epoch_start_time = time.time()
            epoch_losses = {
                'total': 0.0,
                'physics': 0.0,
                'boundary': 0.0,
                'obstacle': 0.0,
                'smoothness': 0.0,
                'energy': 0.0,
                'grad_norm': 0.0
            }
            num_batches = 0
            batch_has_nan = False

            for batch in train_loader:
                collocation_points, boundary_conditions, obstacle_params = batch
                collocation_points = collocation_points.to(self.device)
                # Move boundary conditions and obstacle params to device if they are tensensors
                for key in boundary_conditions:
                    if isinstance(boundary_conditions[key], torch.Tensor):
                        boundary_conditions[key] = boundary_conditions[key].to(self.device)
                    elif isinstance(boundary_conditions[key], dict):
                        for subkey in boundary_conditions[key]:
                            if isinstance(boundary_conditions[key][subkey], torch.Tensor):
                                boundary_conditions[key][subkey] = boundary_conditions[key][subkey].to(self.device)
                for key in obstacle_params:
                    if isinstance(obstacle_params[key], torch.Tensor):
                        obstacle_params[key] = obstacle_params[key].to(self.device)

                losses = self.train_step(collocation_points, boundary_conditions, obstacle_params, epoch)

                # Check if batch produced NaN losses
                if losses['total'] == 0.0 and self.nan_count > 0:
                    batch_has_nan = True

                # Accumulate losses
                for key in epoch_losses:
                    if key in losses:
                        epoch_losses[key] += losses[key]
                num_batches += 1

            # If we encountered NaN in this batch, skip logging and continue
            if batch_has_nan:
                print(f"Skipping epoch {epoch} due to NaN losses")
                continue

            # Average losses over batches
            for key in epoch_losses:
                epoch_losses[key] /= max(num_batches, 1)

            # Check for NaN in averaged losses
            if not np.isfinite(epoch_losses['total']):
                print(f"Warning: Non-finite loss detected at epoch {epoch}")
                self.nan_count += 1
                if self.nan_count >= self.nan_tolerance:
                    print(f"Early stopping due to {self.nan_tolerance} consecutive NaN occurrences")
                    break
                continue
            else:
                # Reset NaN counter if loss is finite
                self.nan_count = 0

            # Log the epoch
            current_lr = self.optimizer.param_groups[0]['lr']
            self.logger.log_epoch(epoch, epoch_losses, current_lr)

            # Check for best model and early stopping
            is_best = epoch_losses['total'] < best_loss
            if is_best:
                best_loss = epoch_losses['total']
                self.patience_counter = 0  # Reset patience counter on improvement
            else:
                self.patience_counter += 1

            self.logger.save_checkpoint(
                self.model, self.optimizer, epoch, epoch_losses['total'], is_best
            )

            # Save periodic checkpoint (also handled by logger, but we can do extra if needed)
            if (epoch + 1) % save_every == 0:
                # Logger already saves latest checkpoint, so we don't need to do anything extra here
                pass

            # Evaluate trajectory every eval_every epochs
            if (epoch + 1) % eval_every == 0:
                self.evaluate_trajectory(epoch + 1)

            # Early stopping check
            if self.patience_counter >= self.early_stopping_patience:
                print(f"Early stopping triggered after {self.early_stopping_patience} epochs without improvement")
                break

            epoch_end_time = time.time()
            print(f"Epoch [{epoch+1}/{epochs}], "
                  f"Loss: {epoch_losses['total']:.6f}, "
                  f"Physics: {epoch_losses['physics']:.6f}, "
                  f"Boundary: {epoch_losses['boundary']:.6f}, "
                  f"Obstacle: {epoch_losses['obstacle']:.6f}, "
                  f"Smoothness: {epoch_losses['smoothness']:.6f}, "
                  f"Energy: {epoch_losses['energy']:.6f}, "
                  f"Grad Norm: {epoch_losses['grad_norm']:.6f}, "
                  f"LR: {current_lr:.2e}, "
                  f"Time: {epoch_end_time - epoch_start_time:.2f}s")

        total_time = time.time() - start_time
        print(f"Training completed in {total_time:.2f} seconds.")

    def evaluate_trajectory(self, epoch):
        """
        Evaluate the current trajectory by predicting a full path and computing metrics.

        Args:
            epoch (int): Current epoch.
        """
        self.model.eval()
        # Generate trajectory from t=0 to t=1 (normalized time)
        t_eval = torch.linspace(0, 1, 100).unsqueeze(1).to(self.device)
        t_eval.requires_grad_(True)
        pred = self.model(t_eval)
        x = pred[:, 0].cpu().numpy()
        y = pred[:, 1].cpu().numpy()
        vx = pred[:, 2].cpu().numpy()
        vy = pred[:, 3].cpu().numpy()
        ux = pred[:, 4].cpu().numpy()
        uy = pred[:, 5].cpu().numpy()

        # Validate initial and final conditions
        # Initial condition at t=0
        t0 = torch.tensor([[0.0]], device=self.device)
        pred0 = self.model(t0)
        x0, y0, vx0, vy0 = pred0[0, 0].item(), pred0[0, 1].item(), pred0[0, 2].item(), pred0[0, 3].item()
        # Final condition at t=1
        t1 = torch.tensor([[1.0]], device=self.device)
        pred1 = self.model(t1)
        x1, y1, vx1, vy1 = pred1[0, 0].item(), pred1[0, 1].item(), pred1[0, 2].item(), pred1[0, 3].item()

        print(f"Validation at epoch {epoch}:")
        print(f"  Initial condition: x={x0:.6f}, y={y0:.6f}, vx={vx0:.6f}, vy={vy0:.6f} (expected 0,0,0,0)")
        print(f"  Final condition: x={x1:.6f}, y={y1:.6f}, vx={vx1:.6f}, vy={vy1:.6f} (expected 10,6,0,0)")

        # Compute metrics
        # Path smoothness: mean squared jerk (derivative of acceleration)
        pred_eval = self.model(t_eval)
        ux_eval = pred_eval[:, 4:5]
        uy_eval = pred_eval[:, 5:6]

        dux_dt_eval = torch.autograd.grad(
            outputs=ux_eval,
            inputs=t_eval,
            grad_outputs=torch.ones_like(ux_eval),
            create_graph=False,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if dux_dt_eval is None:
            dux_dt_eval = torch.zeros_like(ux_eval)

        duy_dt_eval = torch.autograd.grad(
            outputs=uy_eval,
            inputs=t_eval,
            grad_outputs=torch.ones_like(uy_eval),
            create_graph=False,
            retain_graph=True,
            only_inputs=True,
            allow_unused=True
        )[0]
        if duy_dt_eval is None:
            duy_dt_eval = torch.zeros_like(uy_eval)

        jerk_x = dux_dt_eval.cpu().numpy().flatten()
        jerk_y = duy_dt_eval.cpu().numpy().flatten()
        smoothness_metric = np.mean(jerk_x**2 + jerk_y**2)

        # Minimum obstacle distance: placeholder (would need obstacle params)
        min_obstacle_distance = 0.0

        # Energy usage: integral of control squared over time
        dt = t_eval[1] - t_eval[0]
        energy_usage = np.sum(ux**2 + uy**2) * dt.item()

        # Print evaluation metrics
        print(f"  Path smoothness (jerk): {smoothness_metric:.6f}")
        print(f"  Minimum obstacle distance: {min_obstacle_distance:.6f}")
        print(f"  Energy usage: {energy_usage:.6f}")

        # Save trajectory data for CSV export
        # We'll save this data to be used by the evaluation module
        trajectory_data = np.column_stack([
            t_eval.cpu().numpy().flatten(),
            x, y, vx, vy, ux, uy
        ])
        # Save to temporary file for evaluation module to use
        os.makedirs('evaluation/temp', exist_ok=True)
        np.save(f'evaluation/temp/trajectory_epoch_{epoch}.npy', trajectory_data)

        self.model.train()