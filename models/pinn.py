import torch
import torch.nn as nn
from .siren import Siren
from .siren_tanh import SirenTanh
import numpy as np

class PINN(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, hidden_layers=5, output_dim=6, omega_0=30, use_siren=True):
        super().__init__()
        self.use_siren = use_siren
        if use_siren:
            self.net = Siren(input_dim, hidden_dim, hidden_layers, output_dim, omega_0)
        else:
            self.net = SirenTanh(input_dim, hidden_dim, hidden_layers, output_dim)

        # Improved initialization for better stability
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights for better training stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier initialization for better gradient flow
                nn.init.xavier_uniform_(m.weight, gain=0.5)  # Reduced gain for stability
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, t):
        """
        Forward pass of the PINN.
        Args:
            t: tensor of shape (N, 1) representing time points
        Returns:
            tensor of shape (N, 6) representing [x, y, vx, vy, ux, uy]
        """
        return self.net(t)