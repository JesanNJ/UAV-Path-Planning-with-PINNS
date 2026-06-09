import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from environment.obstacles import Obstacles
from visualization.styles import set_publication_style

def plot_environment(obstacles, start, goal, bounds=None, safety_margin=0.0,
                     show_barrier=False, epsilon=0.1, alpha=10.0,
                     figsize=(10, 8), dpi=300, save_path=None):
    """
    Plot the environment with obstacles, start, and goal points.
    Optionally plot the barrier function.
    """
    set_publication_style()
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Set bounds if provided, otherwise use obstacle bounds with some padding
    if bounds is None:
        # Compute bounds from obstacles
        all_centers = np.array([obs['center'] for obs in obstacles])
        all_radii = np.array([obs['radius'] for obs in obstacles])
        x_min = np.min(all_centers[:, 0] - all_radii) - 1.0
        x_max = np.max(all_centers[:, 0] + all_radii) + 1.0
        y_min = np.min(all_centers[:, 1] - all_radii) - 1.0
        y_max = np.max(all_centers[:, 1] + all_radii) + 1.0
        bounds = [x_min, x_max, y_min, y_max]
    else:
        x_min, x_max, y_min, y_max = bounds

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Environment with Obstacles')
    ax.grid(True, linestyle='--', alpha=0.7)

    # Plot obstacles
    for obs in obstacles:
        center = obs['center']
        radius = obs['radius']
        circle = plt.Circle(center, radius, color='red', alpha=0.7)
        ax.add_patch(circle)
        # Optionally plot safety margin
        if safety_margin > 0:
            safety_circle = plt.Circle(center, radius + safety_margin,
                                       color='red', fill=False, linestyle='--', alpha=0.5)
            ax.add_patch(safety_circle)

    # Plot start and goal
    ax.plot(start[0], start[1], 'go', markersize=10, label='Start')
    ax.plot(goal[0], goal[1], 'mo', markersize=10, label='Goal')

    # Optionally plot barrier function as a contour
    if show_barrier:
        # Create a grid for barrier function values
        x = np.linspace(x_min, x_max, 100)
        y = np.linspace(y_min, y_max, 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        obstacle_obj = Obstacles(obstacles)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                point = np.array([X[i, j], Y[i, j]])
                Z[i, j] = obstacle_obj.barrier_function(point, epsilon, alpha)
        # Plot contour
        contour = ax.contour(X, Y, Z, levels=20, colors='black', alpha=0.5)
        ax.clabel(contour, inline=True, fontsize=8)
        # Add a colorbar for barrier values
        # Note: We are using contour, not contourf, so we don't have a colorbar for the contour lines.
        # Instead, we can use a separate contourf for the colorbar if desired, but for simplicity we skip.

    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

    return fig, ax