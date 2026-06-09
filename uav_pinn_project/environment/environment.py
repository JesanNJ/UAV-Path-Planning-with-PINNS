import numpy as np
import torch
from .obstacles import Obstacles
from .wind import WindField
from .dynamics import UAV_Dynamics

class Environment:
    def __init__(self, obstacle_list, wind_field=None, dt=0.1):
        """
        Initialize environment with obstacles, wind field, and dynamics.
        obstacle_list: list of dictionaries with 'center' and 'radius'
        wind_field: WindField instance (if None, no wind)
        dt: time step for simulation
        """
        self.obstacles = Obstacles(obstacle_list)
        self.wind_field = wind_field if wind_field is not None else WindField()
        self.dynamics = UAV_Dynamics()
        self.dt = dt

    def step(self, state, control, t):
        """
        Perform one simulation step.
        state: [x, y, vx, vy]
        control: [ux, uy]
        t: current time
        Returns: next_state, wind_x, wind_y
        """
        # Get wind at current position and time
        x, y = state[0], state[1]
        wind_x, wind_y = self.wind_field.compute_wind(x, y, t)

        # Compute derivatives
        derivatives = self.dynamics.compute_derivatives(state, control, wind_x, wind_y)

        # Euler integration
        next_state = state + derivatives * self.dt

        return next_state, wind_x, wind_y

    def step_torch(self, state, control, t):
        """
        Perform one simulation step using PyTorch.
        """
        x, y = state[0], state[1]
        wind_x, wind_y = self.wind_field.compute_wind(x, y, t)

        derivatives = self.dynamics.compute_derivatives_torch(state, control, wind_x, wind_y)

        next_state = state + derivatives * self.dt

        return next_state, wind_x, wind_y

    def is_collision(self, point, safety_margin=0.0):
        """
        Check if point is in collision with obstacles.
        """
        return self.obstacles.collision_check(point, safety_margin)

    def barrier_value(self, point, epsilon=0.1, alpha=10.0):
        """
        Compute barrier function value for obstacle avoidance.
        """
        return self.obstacles.barrier_function(point, epsilon, alpha)

    def get_obstacles(self):
        """
        Return the obstacle object.
        """
        return self.obstacles

    def get_wind_field(self):
        """
        Return the wind field object.
        """
        return self.wind_field