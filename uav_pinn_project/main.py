import yaml
import numpy as np
import matplotlib.pyplot as plt
import os
from utils.seed import set_seed, load_config
from environment.environment import Environment
from environment.wind import WindField
from visualization.plot_environment import plot_environment
from visualization.plot_wind import plot_wind_field
from visualization.styles import set_publication_style

def main():
    # Load configuration
    config = load_config("configs/default.yaml")

    # Set seed for reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)

    # Extract parameters from config
    start = config['environment']['start']
    goal = config['environment']['goal']
    obstacle_list = config['environment']['obstacles']
    wind_params = config['wind']
    dynamics_params = config['dynamics']
    viz_params = config['visualization']
    output_dirs = config['output']

    # Create output directories if they don't exist
    for dir_path in output_dirs.values():
        os.makedirs(dir_path, exist_ok=True)

    # Initialize wind field
    wind_field = WindField(
        amplitude=wind_params['amplitude'],
        omega=wind_params['omega'],
        Lx=wind_params['Lx'],
        Ly=wind_params['Ly']
    )

    # Initialize environment
    env = Environment(
        obstacle_list=obstacle_list,
        wind_field=wind_field,
        dt=0.1  # default time step, can be made configurable
    )

    # Set publication style for plots
    set_publication_style()

    # Plot environment
    fig_env, ax_env = plot_environment(
        obstacles=obstacle_list,
        start=start,
        goal=goal,
        bounds=[0.0, 10.0, 0.0, 10.0],  # from paper
        safety_margin=0.0,
        show_barrier=False,  # set to True to see barrier contours
        epsilon=0.1,
        alpha=10.0,
        figsize=viz_params['figsize'],
        dpi=viz_params['dpi'],
        save_path=os.path.join(output_dirs['figures'], 'environment.png')
    )

    # Plot wind field at time t=0
    fig_wind, ax_wind = plot_wind_field(
        wind_field=wind_field,
        time=0.0,
        bounds=[0.0, 10.0, 0.0, 10.0],
        density=viz_params['vector_density'],
        figsize=viz_params['figsize'],
        dpi=viz_params['dpi'],
        save_path=os.path.join(output_dirs['figures'], 'wind_field_t0.png')
    )

    # Plot wind field at time t=pi/2 (example)
    fig_wind_t2, ax_wind_t2 = plot_wind_field(
        wind_field=wind_field,
        time=np.pi/2,
        bounds=[0.0, 10.0, 0.0, 10.0],
        density=viz_params['vector_density'],
        figsize=viz_params['figsize'],
        dpi=viz_params['dpi'],
        save_path=os.path.join(output_dirs['figures'], 'wind_field_t_pi_over_2.png')
    )

    print("Environment and wind field plots saved to:", output_dirs['figures'])

if __name__ == "__main__":
    main()