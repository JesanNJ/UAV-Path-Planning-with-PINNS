import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from environment.wind import WindField
from visualization.styles import set_publication_style

def plot_wind_field(wind_field, time=0.0, bounds=None, density=20,
                    figsize=(10, 8), dpi=300, save_path=None):
    """
    Plot the wind field as a vector field (quiver plot) at a given time.
    """
    set_publication_style()
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Set bounds if provided, otherwise use default [0,10]x[0,10]
    if bounds is None:
        x_min, x_max, y_min, y_max = 0.0, 10.0, 0.0, 10.0
    else:
        x_min, x_max, y_min, y_max = bounds

    # Compute wind field on a grid
    X, Y, Wx, Wy = wind_field.compute_wind_field_grid(
        [x_min, x_max], [y_min, y_max], time, density=density
    )

    # Plot the vector field
    ax.quiver(X, Y, Wx, Wy, color='blue', alpha=0.7, scale=30, scale_units='inches')

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'Wind Field at t = {time:.2f}')
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

    return fig, ax