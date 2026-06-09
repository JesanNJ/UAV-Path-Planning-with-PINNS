import numpy as np
from .environment import Environment
from .wind import WindField
from .dynamics import UAV_Dynamics

def create_validation_environment(dt=0.1):
    """
    Create a validation environment with more obstacles than the original.
    This environment is more difficult than the original.
    """
    # Obstacles for validation environment (more numerous and/or strategically placed)
    obstacle_list = [
        {'center': [2.0, 2.0], 'radius': 0.7},
        {'center': [4.0, 1.0], 'radius': 0.9},
        {'center': [6.0, 3.0], 'radius': 0.8},
        {'center': [8.0, 2.0], 'radius': 1.0},
        {'center': [5.0, 5.0], 'radius': 0.6},
        {'center': [3.0, 7.0], 'radius': 0.5},
        {'center': [7.0, 8.0], 'radius': 0.7}
    ]

    wind_field = WindField()
    dynamics = UAV_Dynamics()

    env = Environment(obstacle_list, wind_field, dt)
    return env

if __name__ == "__main__":
    # Test the validation environment
    env = create_validation_environment()
    print("Validation environment created successfully")
    print(f"Number of obstacles: {len(env.get_obstacles().obstacles)}")