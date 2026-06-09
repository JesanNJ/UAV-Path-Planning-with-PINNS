import torch
import torch.nn as nn
import numpy as np

class Sine(nn.Module):
    def __init__(self, omega=30):
        super().__init__()
        self.omega = omega
    def forward(self, x):
        return torch.sin(self.omega * x)

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, omega=30, is_first=False):
        super().__init__()
        self.omega = omega
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega,
                                             np.sqrt(6 / self.in_features) / self.omega)

    def forward(self, input):
        return torch.sin(self.omega * self.linear(input))

class TanhLayer(nn.Module):
    def __init__(self, in_features, out_features, is_first=False):
        super().__init__()
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features), np.sqrt(6 / self.in_features))

    def forward(self, input):
        return torch.tanh(self.linear(input))

class Siren(nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, omega_0=30):
        super().__init__()
        self.net = []
        self.net.append(SirenLayer(in_features, hidden_features, omega_0, is_first=True))

        for i in range(hidden_layers):
            self.net.append(SirenLayer(hidden_features, hidden_features, omega_0, is_first=False))

        self.net.append(nn.Linear(hidden_features, out_features))
        self.net = nn.ModuleList(self.net)

        # Initialize final layer weights
        self._initialize_final_layer()

    def _initialize_final_layer(self):
        """Initialize final layer with small weights for stability"""
        with torch.no_grad():
            # Smaller initialization for final layer
            self.net[-1].weight.uniform_(-np.sqrt(6 / self.hidden_features) / self.omega_0 * 0.1,
                                          np.sqrt(6 / self.hidden_features) / self.omega_0 * 0.1)
            if self.net[-1].bias is not None:
                nn.init.zeros_(self.net[-1].bias)

    def forward(self, coords):
        # coords: (N, 1) tensor requiring grad for derivative computation
        output = coords
        for layer in self.net:
            output = layer(output)
        return output

class SirenTanh(nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features):
        super().__init__()
        self.net = []
        self.net.append(TanhLayer(in_features, hidden_features, is_first=True))

        for i in range(hidden_layers):
            self.net.append(TanhLayer(hidden_features, hidden_features, is_first=False))

        self.net.append(nn.Linear(hidden_features, out_features))
        self.net = nn.ModuleList(self.net)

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

    def forward(self, coords):
        # coords: (N, 1) tensor requiring grad for derivative computation
        output = coords
        for layer in self.net:
            output = layer(output)
        return output