import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
import os

def plot_validation_environment(obstacle_map: np.ndarray,
                               wind_field: Tuple[np.ndarray, np.ndarray],
                               start: Tuple[float, float, float, float],
                               goal: Tuple[float, float, float, float],
                               resolution: float = 1.0,
                               save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot the validation environment with obstacles and wind field.

    Args:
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
              cmap='gray', alpha=0.8)

    # Plot start and goal
    ax.plot(start[0], start[1], 'gs', markersize=15, label='Start', markeredgewidth=2)
    ax.plot(goal[0], goal[1], 'rs', markersize=15, label='Goal', markeredgewidth=2)

    # Add wind field visualization (quiver plot)
    skip = max(1, obstacle_map.shape[0] // 20, obstacle_map.shape[1] // 20)
    x_wind = np.arange(0, obstacle_map.shape[1], skip) * resolution
    y_wind = np.arange(0, obstacle_map.shape[0], skip) * resolution
    X_wind, Y_wind = np.meshgrid(x_wind, y_wind)
    Wx_sub = wind_field[0][::skip, ::skip]
    Wy_sub = wind_field[1][::skip, ::skip]
    ax.quiver(X_wind, Y_wind, Wx_sub, Wy_sub, alpha=0.7, color='cyan', scale=30, width=0.005)

    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.set_title('Validation Environment: Obstacles and Wind Field', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Validation environment figure saved to {save_path}")

    return fig

def plot_method_performance_radar(results: Dict[str, Dict],
                                 save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a radar chart comparing method performance across multiple metrics.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    # Extract metrics for methods that have valid trajectories
    methods = []
    metrics_data = {
        'Path Length': [],
        'Flight Time': [],
        'Energy Index': [],
        'Smoothness Index': [],
        'Safety Margin': []  # Note: higher is better
    }

    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            methods.append(method)
            metrics = data['metrics']
            metrics_data['Path Length'].append(metrics.get('path_length', 0))
            metrics_data['Flight Time'].append(metrics.get('flight_time', 0))
            metrics_data['Energy Index'].append(metrics.get('energy_index', 0))
            metrics_data['Smoothness Index'].append(metrics.get('smoothness_index', 0))
            metrics_data['Safety Margin'].append(metrics.get('minimum_safety_margin', 0))

    if not methods:
        # Create empty plot if no valid results
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.text(0.5, 0.5, 'No valid trajectories for radar chart',
               ha='center', va='center', transform=ax.transAxes)
        return fig

    # Number of variables
    categories = list(metrics_data.keys())
    N = len(categories)

    # Compute angle for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle

    # Create radar chart
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    # Colors for each method
    colors = ['blue', 'red', 'green', 'orange', 'purple']

    # Plot each method
    for idx, method in enumerate(methods):
        values = []
        for category in categories:
            val = metrics_data[category][idx]
            # Normalize values for radar chart (0-1 scale)
            # For safety margin, higher is better, so we keep as is
            # For others, lower is better, so we invert after normalization
            if category == 'Safety Margin':
                # Normalize safety margin (higher is better)
                max_val = max(metrics_data[category]) if max(metrics_data[category]) > 0 else 1
                normalized_val = val / max_val
            else:
                # For other metrics, lower is better
                max_val = max(metrics_data[category]) if max(metrics_data[category]) > 0 else 1
                if max_val > 0:
                    normalized_val = 1.0 - (val / max_val)  # Invert so higher is better
                else:
                    normalized_val = 1.0
            values.append(normalized_val)

        values += values[:1]  # Complete the circle
        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=colors[idx % len(colors)])
        ax.fill(angles, values, alpha=0.25, color=colors[idx % len(colors)])

    # Set category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)

    # Set y-limits
    ax.set_ylim(0, 1)

    ax.set_title('Method Performance Comparison (Radar Chart)', fontsize=16, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Radar chart saved to {save_path}")

    return fig

def plot_convergence_study(iteration_results: List[Dict[str, Dict]],
                          method_name: str,
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot convergence study for a specific method.

    Args:
        iteration_results: List of result dictionaries from different iterations
        method_name: Name of the method to study
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    # Extract metrics across iterations
    iterations = list(range(len(iteration_results)))
    path_lengths = []
    flight_times = []
    energy_indices = []
    success_rates = []

    for result in iteration_results:
        if result.get(method_name) and result[method_name].get('trajectory') is not None:
            metrics = result[method_name].get('metrics', {})
            path_lengths.append(metrics.get('path_length', 0))
            flight_times.append(metrics.get('flight_time', 0))
            energy_indices.append(metrics.get('energy_index', 0))
            success_rates.append(1.0)  # Successful run
        else:
            path_lengths.append(0)
            flight_times.append(0)
            energy_indices.append(0)
            success_rates.append(0.0)  # Failed run

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    # Plot path length
    axes[0].plot(iterations, path_lengths, 'b-o', linewidth=2, markersize=4)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Path Length (m)')
    axes[0].set_title(f'{method_name} - Path Length Convergence')
    axes[0].grid(True, alpha=0.3)

    # Plot flight time
    axes[1].plot(iterations, flight_times, 'r-o', linewidth=2, markersize=4)
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Flight Time (s)')
    axes[1].set_title(f'{method_name} - Flight Time Convergence')
    axes[1].grid(True, alpha=0.3)

    # Plot energy index
    axes[2].plot(iterations, energy_indices, 'g-o', linewidth=2, markersize=4)
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Energy Index')
    axes[2].set_title(f'{method_name} - Energy Index Convergence')
    axes[2].grid(True, alpha=0.3)

    # Plot success rate
    axes[3].plot(iterations, success_rates, 'k-o', linewidth=2, markersize=4)
    axes[3].set_xlabel('Iteration')
    axes[3].set_ylabel('Success Rate')
    axes[3].set_title(f'{method_name} - Success Rate')
    axes[3].set_ylim(0, 1.1)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Convergence study saved to {save_path}")

    return fig