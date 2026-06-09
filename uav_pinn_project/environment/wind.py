import numpy as np
import torch

class WindField:
    def __init__(self, amplitude=0.5, omega=2*np.pi, Lx=10.0, Ly=10.0):
        """
        Initialize oscillatory wind field.
        Wx(x,y,t) = A * sin(pi*y/Ly) * cos(omega*t)
        Wy(x,y,t) = A * cos(pi*x/Lx) * sin(omega*t)
        """
        self.A = amplitude
        self.omega = omega
        self.Lx = Lx
        self.Ly = Ly

    def compute_wind(self, x, y, t):
        """
        Compute wind vector at position (x, y) and time t.
        x, y: can be scalars or numpy arrays/torch tensors of same shape
        t: scalar time
        Returns: (Wx, Wy) as numpy arrays or torch tensors (same type as input)
        """
        # Check if input is torch tensor
        if isinstance(x, torch.Tensor):
            # Use torch operations
            Wx = self.A * torch.sin(np.pi * y / self.Ly) * torch.cos(self.omega * t)
            Wy = self.A * torch.cos(np.pi * x / self.Lx) * torch.sin(self.omega * t)
            return Wx, Wy
        else:
            # Use numpy operations
            Wx = self.A * np.sin(np.pi * y / self.Ly) * np.cos(self.omega * t)
            Wy = self.A * np.cos(np.pi * x / self.Lx) * np.sin(self.omega * t)
            return Wx, Wy

    def compute_wind_field_grid(self, x_range, y_range, t, density=20):
        """
        Compute wind field over a grid for visualization.
        x_range: [x_min, x_max]
        y_range: [y_min, y_max]
        t: time scalar
        density: number of grid points in each direction
        Returns: X, Y, Wx, Wy (numpy arrays)
        """
        x = np.linspace(x_range[0], x_range[1], density)
        y = np.linspace(y_range[0], y_range[1], density)
        X, Y = np.meshgrid(x, y)
        Wx, Wy = self.compute_wind(X, Y, t)
        return X, Y, Wx, Wy