import numpy as np
import torch

class UAV_Dynamics:
    def __init__(self, cd=0.1):
        """
        Initialize UAV dynamics.
        dx/dt = vx
        dy/dt = vy
        dvx/dt = ux - cd*vx + Wx
        dvy/dt = uy - cd*vy + Wy
        """
        self.cd = cd

    def compute_derivatives(self, state, control, wind_x, wind_y):
        """
        Compute derivatives of state [x, y, vx, vy].
        state: [x, y, vx, vy]
        control: [ux, uy]
        wind_x, wind_y: wind components at current position and time
        Returns: derivatives [dx/dt, dy/dt, dvx/dt, dvy/dt]
        """
        x, y, vx, vy = state
        ux, uy = control

        dxdt = vx
        dydt = vy
        dvxdt = ux - self.cd * vx + wind_x
        dvydt = uy - self.cd * vy + wind_y

        return np.array([dxdt, dydt, dvxdt, dvydt])

    def compute_derivatives_torch(self, state, control, wind_x, wind_y):
        """
        Compute derivatives using PyTorch tensors.
        """
        x, y, vx, vy = state[0], state[1], state[2], state[3]
        ux, uy = control[0], control[1]

        dxdt = vx
        dydt = vy
        dvxdt = ux - self.cd * vx + wind_x
        dvydt = uy - self.cd * vy + wind_y

        return torch.stack([dxdt, dydt, dvxdt, dvydt])