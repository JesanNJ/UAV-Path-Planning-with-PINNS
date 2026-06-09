import torch
import os
import json
from typing import Dict, Any, Optional

def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, loss: float,
                    filepath: str, metadata: Optional[Dict[str, Any]] = None):
    """
    Save model checkpoint.
    Args:
        model: the neural network model
        optimizer: the optimizer
        epoch: current epoch number
        loss: current loss value
        filepath: path to save the checkpoint
        metadata: optional dictionary of additional metadata to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    if metadata is not None:
        checkpoint['metadata'] = metadata

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(checkpoint, filepath)

def load_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, filepath: str,
                    device: torch.device = torch.device('cpu')) -> Dict[str, Any]:
    """
    Load model checkpoint.
    Args:
        model: the neural network model to load state into
        optimizer: the optimizer to load state into
        filepath: path to the checkpoint file
        device: device to map the loaded tensors
    Returns:
        dictionary containing epoch, loss, and metadata (if any)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No checkpoint found at {filepath}")

    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)
    metadata = checkpoint.get('metadata', None)

    return {
        'epoch': epoch,
        'loss': loss,
        'metadata': metadata
    }

def resume_training(model: torch.nn.Module, optimizer: torch.optim.Optimizer, filepath: str,
                    device: torch.device = torch.device('cpu')) -> tuple:
    """
    Resume training from a checkpoint.
    Args:
        model: the neural network model
        optimizer: the optimizer
        filepath: path to the checkpoint file
        device: device to map the loaded tensors
    Returns:
        (model, optimizer, start_epoch, loss) where start_epoch is the epoch to resume from
    """
    checkpoint_data = load_checkpoint(model, optimizer, filepath, device)
    start_epoch = checkpoint_data['epoch'] + 1  # resume from next epoch
    loss = checkpoint_data['loss']
    return model, optimizer, start_epoch, loss