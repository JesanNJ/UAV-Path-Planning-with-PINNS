import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
import os

def plot_trajectory_comparison(results: Dict[str, Dict],
                              obstacle_map: np.ndarray,
                              wind_field: Tuple[np.ndarray, np.ndarray],
                              start: Tuple[float, float, float, float],
                              goal: Tuple[float, float, float, float],
                              resolution: float = 1.0,
                              save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot trajectory comparison between different methods.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        start: (x, y, vx, vy) start state
        goal: (x, y, vx, vy) goal state
        resolution: Grid resolution in meters
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Plot obstacle map
    obstacle_extent = [0, obstacle_map.shape[1] * resolution,
                      0, obstacle_map.shape[0] * resolution]
    ax.imshow(obstacle_map.T, origin='lower', extent=obstacle_extent,
              cmap='gray', alpha=0.7, alpha_min=0.3)

    # Define colors for different methods
    colors = {
        'PINN': 'blue',
        'A*': 'red',
        'Kino-RRT*': 'green'
    }

    # Plot trajectories
    for method, data in results.items():
        if data['trajectory'] is not None:
            trajectory = data['trajectory']
            # Extract x, y positions
            if len(trajectory[0]) >= 4:  # (x, y, vx, vy) format
                x_vals = [state[0] for state in trajectory]
                y_vals = [state[1] for state in trajectory]
            else:  # (x, y) format
                x_vals = [point[0] for point in trajectory]
                y_vals = [point[1] for point in trajectory]

            ax.plot(x_vals, y_vals, '-o', label=method,
                   color=colors.get(method, 'black'),
                   linewidth=2, markersize=4)

    # Plot start and goal
    ax.plot(start[0], start[1], 'gs', markersize=12, label='Start')
    ax.plot(goal[0], goal[1], 'rs', markersize=12, label='Goal')

    # Add wind field visualization (quiver plot every N points)
    skip = max(1, obstacle_map.shape[0] // 15, obstacle_map.shape[1] // 15)
    x_wind = np.arange(0, obstacle_map.shape[1], skip) * resolution
    y_wind = np.arange(0, obstacle_map.shape[0], skip) * resolution
    X_wind, Y_wind = np.meshgrid(x_wind, y_wind)
    Wx_sub = wind_field[0][::skip, ::skip]
    Wy_sub = wind_field[1][::skip, ::skip]
    ax.quiver(X_wind, Y_wind, Wx_sub, Wy_sub, alpha=0.5, color='yellow', scale=50)

    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title('Trajectory Comparison: PINN vs A* vs Kino-RRT*')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig

def plot_metrics_comparison(results: Dict[str, Dict],
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot metrics comparison between different methods.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    # Extract metrics for methods that have valid trajectories
    methods = []
    path_lengths = []
    flight_times = []
    energy_indices = []
    smoothness_indices = []
    safety_margins = []

    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            methods.append(method)
            metrics = data['metrics']
            path_lengths.append(metrics.get('path_length', 0))
            flight_times.append(metrics.get('flight_time', 0))
            energy_indices.append(metrics.get('energy_index', 0))
            smoothness_indices.append(metrics.get('smoothness_index', 0))
            safety_margins.append(metrics.get('minimum_safety_margin', 0))

    if not methods:
        # Create empty plot if no valid results
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.text(0.5, 0.5, 'No valid trajectories to compare',
               ha='center', va='center', transform=ax.transAxes)
        return fig

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    # Plot each metric
    metrics_data = [
        ('Path Length (m)', path_lengths),
        ('Flight Time (s)', flight_times),
        ('Energy Index', energy_indices),
        ('Smoothness Index', smoothness_indices),
        ('Minimum Safety Margin (m)', safety_margins)
    ]

    for idx, (metric_name, values) in enumerate(metrics_data):
        if idx < len(axes):
            bars = axes[idx].bar(methods, values, color=['blue', 'red', 'green'][:len(methods)])
            axes[idx].set_title(metric_name)
            axes[idx].set_ylabel(metric_name.split('(')[0].strip())
            axes[idx].tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                              f'{value:.2f}', ha='center', va='bottom')

    # Remove empty subplot
    if len(metrics_data) < len(axes):
        fig.delaxes(axes[-1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig

def plot_trajectory_evolution(trajectory: List[Tuple[float, float, float, float]],
                             obstacle_map: np.ndarray,
                             wind_field: Tuple[np.ndarray, np.ndarray],
                             method_name: str,
                             resolution: float = 1.0,
                             save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot trajectory evolution over time for a single method.

    Args:
        trajectory: List of (x, y, vx, vy) states
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        method_name: Name of the method
        resolution: Grid resolution in meters
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Trajectory path
    obstacle_extent = [0, obstacle_map.shape[1] * resolution,
                      0, obstacle_map.shape[0] * resolution]
    ax1.imshow(obstacle_map.T, origin='lower', extent=obstacle_extent,
               cmap='gray', alpha=0.7)

    if len(trajectory) > 0:
        x_vals = [state[0] for state in trajectory]
        y_vals = [state[1] for state in trajectory]
        ax1.plot(x_vals, y_vals, '-o', linewidth=2, markersize=3)
        ax1.plot(x_vals[0], y_vals[0], 'gs', markersize=10, label='Start')
        ax1.plot(x_vals[-1], y_vals[-1], 'rs', markersize=10, label='Goal')

    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.set_title(f'{method_name} - Trajectory Path')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')

    # Plot 2: Velocity profiles
    if len(trajectory) > 0:
        times = np.arange(len(trajectory)) * 0.1  # Assuming dt=0.1s
        vx_vals = [state[2] for state in trajectory]
        vy_vals = [state[3] for state in trajectory]
        speed_vals = [np.sqrt(vx**2 + vy**2) for vx, vy in zip(vx_vals, vy_vals)]

        ax2.plot(times, vx_vals, label='Vx', color='blue')
        ax2.plot(times, vy_vals, label='Vy', color='red')
        ax2.plot(times, speed_vals, label='Speed', color='green', linewidth=2)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.set_title(f'{method_name} - Velocity Profile')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    return fig