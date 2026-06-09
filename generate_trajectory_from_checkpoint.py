import torch
import numpy as np
import pandas as pd
import os

class FCN(torch.nn.Module):
    """Simple fully connected network matching the checkpoint architecture."""
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=6):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, t):
        return self.net(t)

def load_latest_checkpoint(model, checkpoint_path='training/training/logs/latest_checkpoint.pth'):
    """Load checkpoint into the model with key mapping."""
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        checkpoint_state_dict = checkpoint['model_state_dict']

        # Create new state dict with keys matching the model
        # Checkpoint keys: network.0.weight, network.0.bias, network.2.weight, etc.
        # Model keys: net.0.weight, net.0.bias, net.2.weight, etc. (if model has .net attribute)
        # Or if model is the Sequential directly: 0.weight, 0.bias, 2.weight, etc.

        model_state_dict = model.state_dict()
        new_state_dict = {}

        # Try to map by checking if model expects keys with a prefix
        # We'll try two common patterns:
        # 1. Model keys are like "0.weight", "0.bias" (Sequential model)
        # 2. Model keys are like "net.0.weight", "net.0.bias" (model with .net attribute)

        # First, check if model keys start with "net."
        if any(key.startswith('net.') for key in model_state_dict.keys()):
            # Model expects keys like "net.0.weight"
            for key, value in checkpoint_state_dict.items():
                # Convert "network.0.weight" -> "net.0.weight"
                if key.startswith('network.'):
                    new_key = 'net.' + key[len('network.'):]
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value  # fallback
        else:
            # Model expects keys like "0.weight" (direct Sequential)
            for key, value in checkpoint_state_dict.items():
                # Convert "network.0.weight" -> "0.weight"
                if key.startswith('network.'):
                    new_key = key[len('network.'):]  # removes 'network.'
                    new_state_dict[new_key] = value
                else:
                    new_state_dict[key] = value  # fallback

        # Load the mapped state dict
        model.load_state_dict(new_state_dict)
        print("Checkpoint loaded successfully with key mapping.")
        print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"Checkpoint loss: {checkpoint.get('loss', 'unknown')}")
    else:
        print("No checkpoint found. Using randomly initialized model.")
    return model

def generate_and_export_csv():
    """Generate trajectory data from the loaded model and export to CSV."""
    print("Generating trajectory data from loaded checkpoint model...")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize model matching checkpoint architecture
    model = FCN(input_dim=1, hidden_dim=64, output_dim=6).to(device)

    # Load checkpoint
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
    save_path = 'evaluation/trajectory_from_checkpoint.csv'
    df.to_csv(save_path, index=False)

    print(f"Trajectory exported to {save_path}")
    print(f"Data shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    return save_path

if __name__ == "__main__":
    generate_and_export_csv()