import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # Add current directory to path
from trainer import PINNTrainer
from curriculum import CurriculumScheduler
from logger import PINNLogger
from models.pinn import PINN
from losses import check_finite_values, normalize_physics_losses

# Define the PINN model using the updated PINN class
def create_pinn_model(input_dim=1, hidden_dim=128, output_dim=6, num_layers=5,
                     omega_0=30, use_siren=True, device='cpu'):
    """
    Create PINN model with option to switch between SIREN and Tanh activations.

    Args:
        input_dim (int): Dimension of input (time).
        hidden_dim (int): Number of hidden units per layer.
        output_dim (int): Dimension of output.
        num_layers (int): Number of hidden layers.
        omega_0 (int): Frequency parameter for SIREN activation.
        use_siren (bool): Whether to use SIREN activation (True) or Tanh (False).
        device (str): Device to place model on.

    Returns:
        PINN: The constructed PINN model.
    """
    model = PINN(input_dim=input_dim, hidden_dim=hidden_dim,
                 hidden_layers=num_layers, output_dim=output_dim,
                 omega_0=omega_0, use_siren=use_siren)
    return model.to(device)

def create_improved_data_loader(batch_size=1024, num_batches=50):
    """
    Create an improved data loader for training with better boundary sampling.

    Args:
        batch_size (int): Size of each batch.
        num_batches (int): Number of batches per epoch.

    Returns:
        list: A list of batches, each batch is a tuple (collocation_points, boundary_conditions, obstacle_params).
    """
    batches = []
    for _ in range(num_batches):
        # Collocation points: time t in [0, 1] with emphasis on boundary regions
        # Sample more points near t=0 and t=1 for better boundary condition enforcement
        t_rand = torch.rand(batch_size, 1)  # Random times in [0, 1]
        # Bias sampling towards boundaries
        t_biased = torch.cat([
            t_rand * 0.1,          # 10% near t=0
            t_rand * 0.8 + 0.1,    # 80% in middle
            t_rand * 0.1 + 0.9     # 10% near t=1
        ], dim=0)
        t_biased = t_biased[:batch_size]  # Ensure exact batch size

        # Boundary conditions: proper initial and final states
        # Initial condition at t=0: [x0, y0, vx0, vy0, ux0, uy0] = [0, 0, 0, 0, 0, 0]
        # Final condition at t=1: [xf, yf, vxf, vyf, uxf, uyf] = [10, 6, 0, 0, 0, 0]
        t_initial = torch.zeros(batch_size, 1)  # t=0
        t_final = torch.ones(batch_size, 1)     # t=1
        target_initial = torch.zeros(batch_size, 6)  # [x0, y0, vx0, vy0, ux0, uy0]
        target_final = torch.zeros(batch_size, 6)
        target_final[:, 0] = 10.0  # xf
        target_final[:, 1] = 6.0   # yf
        # vx, vy, ux, uy remain 0

        boundary_conditions = {
            'initial': {
                't': t_initial,
                'target': target_initial
            },
            'final': {
                't': t_final,
                'target': target_final
            }
        }

        # Obstacle parameters: single obstacle at [5.0, 3.0] with radius 1.0
        centers = torch.tensor([[5.0, 3.0]], dtype=torch.float32)  # [n_obstacles, 2]
        radii = torch.tensor([1.0], dtype=torch.float32)           # [n_obstacles]
        obstacle_params = {
            'centers': centers,
            'radii': radii
        }

        batches.append((t_biased, boundary_conditions, obstacle_params))

    return batches

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Hyperparameters - improved for stability
    learning_rate = 1e-4  # Slightly higher learning rate for faster convergence
    epochs = 20000
    batch_size = 2048

    # Model configuration
    hidden_dim = 256
    num_layers = 6
    omega_0 = 30
    use_siren = True  # Set to False to use Tanh activation for stability

    # Initialize model
    model = create_pinn_model(
        input_dim=1,
        hidden_dim=hidden_dim,
        output_dim=6,
        num_layers=num_layers,
        omega_0=omega_0,
        use_siren=use_siren,
        device=device
    )
    print(f"Model initialized with {'SIREN' if use_siren else 'Tanh'} activation")

    # Initialize optimizer with weight decay for regularization
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # Initialize learning rate scheduler with more aggressive decay
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=100, verbose=True, min_lr=1e-7
    )

    # Initialize curriculum scheduler with improved weights
    curriculum_scheduler = CurriculumScheduler(
        total_epochs=epochs,
        boundary_weight_start=20.0,   # Start with very high boundary weight to enforce initial conditions
        boundary_weight_end=0.01,     # End with very low boundary weight
        physics_weight_start=0.01,    # Start with low physics weight
        physics_weight_end=10.0,      # End with high physics weight
        obstacle_weight_start=0.01,   # Start with low obstacle weight
        obstacle_weight_end=5.0,      # End with high obstacle weight
        smoothness_weight_start=0.001, # Start with very low smoothness weight
        smoothness_weight_end=0.01,   # Increase smoothness weight for better trajectories
        energy_weight_start=0.0001,   # Start with very low energy weight
        energy_weight_end=0.001,      # Keep energy weight low
        schedule_type='cosine',       # Use cosine scheduling for smoother transitions
        adaptive=True                 # Enable adaptive weighting based on loss magnitudes
    )

    # Initialize logger
    log_dir = 'training/logs'
    model_save_dir = 'training/checkpoints'
    logger = PINNLogger(log_dir)

    # Initialize trainer with gradient clipping and early stopping
    trainer = PINNTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        curriculum_scheduler=curriculum_scheduler,
        logger=logger,
        device=device,
        gradient_clip_val=0.3,      # Strong gradient clipping
        early_stopping_patience=100, # Increased early stopping patience
        nan_tolerance=5             # Tolerance for NaN values
    )

    # Create data loader
    train_loader = create_improved_data_loader(batch_size=batch_size, num_batches=50)

    # Print training configuration
    print(f"Training configuration:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Num layers: {num_layers}")
    print(f"  Gradient clip: {trainer.gradient_clip_val}")
    print(f"  Early stopping patience: {trainer.early_stopping_patience}")
    print(f"  Adaptive weighting: {curriculum_scheduler.adaptive}")
    print(f"  Schedule type: {curriculum_scheduler.schedule_type}")

    # Start training
    trainer.train(train_loader, epochs, eval_every=50, save_every=500)

    # After training, export the final trajectory
    try:
        from evaluation.export_csv import export_trajectory_to_csv, load_latest_trajectory
        trajectory_data = load_latest_trajectory()
        if trajectory_data is not None:
            export_trajectory_to_csv(trajectory_data, 'evaluation/trajectory.csv')
            print("Trajectory exported to evaluation/trajectory.csv")
        else:
            print("No trajectory data found for export.")
    except ImportError:
        print("Evaluation module not available for trajectory export.")

if __name__ == "__main__":
    main()