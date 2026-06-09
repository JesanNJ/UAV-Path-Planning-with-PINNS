# UAV PINN Project Summary

This project implements a Physics-Informed Neural Network (PINN) for UAV trajectory optimization with the following features:

## Files Created

### Training Module (`training/`)
- `train_pinn.py`: Main training script
- `trainer.py`: PINNTrainer class implementing the training loop
- `curriculum.py`: CurriculumScheduler for dynamic loss weights
- `logger.py`: PINNLogger for CSV logging and checkpointing
- `callbacks.py`: Training callbacks (checkpoint, logging, evaluation, early stopping)

### Visualization Module (`visualization/`)
- `plot_losses.py`: Plots training losses from CSV logs
- `plot_trajectory.py`: Plots UAV trajectory with obstacles
- `live_metrics.py`: Live metrics plotting during training

### Evaluation Module (`evaluation/`)
- `export_csv.py`: Exports trajectory data to CSV
- `validation.py`: Validates trajectory against constraints

## Key Features Implemented

1. **PINN Training Loop**: Complete training with loss computation, backpropagation, and optimization
2. **Full Training Pipeline**: From model initialization to training execution and output saving
3. **Curriculum Learning**: Dynamic loss weights that change during training:
   - Early epochs: High boundary loss weight
   - Middle epochs: Increasing physics loss weight
   - Late epochs: Increasing obstacle penalty weight
4. **Logging System**: CSV logging of all loss components and learning rate
5. **Model Evaluation**: Trajectory evaluation during training (smoothness, obstacle distance, energy)
6. **CSV Export**: Trajectory data exported to CSV with columns [t, x, y, vx, vy, ux, uy]
7. **Loss Curve Plotting**: Automatic generation of loss plots during and after training
8. **Trajectory Plotting**: Trajectory visualization with obstacle marking
9. **Training Resume Support**: Checkpoint saving and loading to resume training
10. **Main Training Script**: `train_pinn.py` loads config, initializes model/trainer, starts training

## Training Specifications
- Optimizer: Adam
- Learning Rate: 1e-3
- Epochs: 6000
- Batch Size: 2048
- Device: Automatic GPU usage when available

## Loss Components
- Physics Loss: Dynamics equations (dx/dt=vx, dy/dt=vy, dvx/dt=ux, dvy/dt=uy)
- Boundary Loss: Initial and final condition satisfaction
- Obstacle Loss: Penalty for proximity to obstacles
- Smoothness Loss: Penalty on control jerk (derivative of acceleration)
- Energy Loss: Penalty on control effort magnitude

## Usage
Run the main training script:
```bash
python training/train_pinn.py
```

The script will:
1. Initialize the PINN model
2. Set up trainer with curriculum learning and logging
3. Train for 6000 epochs with evaluation every 100 epochs
4. Save checkpoints every 1000 epochs
5. Export final trajectory to CSV
6. Generate loss and trajectory plots

Outputs are saved in:
- `training/logs/`: CSV logs and checkpoints
- `evaluation/`: Exported trajectory CSV
- Visualization outputs are saved during training