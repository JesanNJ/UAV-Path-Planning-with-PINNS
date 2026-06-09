import numpy as np
from typing import List, Tuple, Optional
import math

def compute_path_length(trajectory: List[Tuple[float, float]]) -> float:
    """
    Compute the total path length of a trajectory.

    Args:
        trajectory: List of (x, y) waypoints

    Returns:
        Total path length
    """
    if len(trajectory) < 2:
        return 0.0

    length = 0.0
    for i in range(1, len(trajectory)):
        dx = trajectory[i][0] - trajectory[i-1][0]
        dy = trajectory[i][1] - trajectory[i-1][1]
        length += np.sqrt(dx*dx + dy*dy)
    return length

def compute_flight_time(trajectory: List[Tuple[float, float, float, float]],
                       dt: float = 0.1) -> float:
    """
    Compute the flight time of a trajectory.

    Args:
        trajectory: List of (x, y, vx, vy) states
        dt: Time step between states

    Returns:
        Total flight time
    """
    if len(trajectory) < 2:
        return 0.0
    return (len(trajectory) - 1) * dt

def compute_energy_index(trajectory: List[Tuple[float, float, float, float]],
                        dt: float = 0.1) -> float:
    """
    Compute the energy index of a trajectory.
    Energy = integral(ux^2 + uy^2) dt

    Args:
        trajectory: List of (x, y, vx, vy, ux, uy) states or (x, y, vx, vy) with estimated controls
        dt: Time step between states

    Returns:
        Energy index
    """
    if len(trajectory) < 2:
        return 0.0

    energy = 0.0
    for i in range(len(trajectory)):
        # If we have control inputs (ux, uy) in the state
        if len(trajectory[i]) >= 6:
            ux = trajectory[i][4]
            uy = trajectory[i][5]
        else:
            # Estimate control inputs from velocity changes
            if i == 0:
                # Forward difference for first point
                if len(trajectory) > 1:
                    ux = (trajectory[i+1][2] - trajectory[i][2]) / dt
                    uy = (trajectory[i+1][3] - trajectory[i][3]) / dt
                else:
                    ux = 0.0
                    uy = 0.0
            elif i == len(trajectory) - 1:
                # Backward difference for last point
                ux = (trajectory[i][2] - trajectory[i-1][2]) / dt
                uy = (trajectory[i][3] - trajectory[i-1][3]) / dt
            else:
                # Central difference for interior points
                ux = (trajectory[i+1][2] - trajectory[i-1][2]) / (2 * dt)
                uy = (trajectory[i+1][3] - trajectory[i-1][3]) / (2 * dt)

        energy += (ux*ux + uy*uy) * dt
    return energy

def compute_smoothness_index(trajectory: List[Tuple[float, float, float, float]],
                            dt: float = 0.1) -> float:
    """
    Compute the smoothness index of a trajectory.
    Smoothness = integral(dux_dt^2 + duy_dt^2) dt

    Args:
        trajectory: List of (x, y, vx, vy) states
        dt: Time step between states

    Returns:
        Smoothness index
    """
    if len(trajectory) < 3:
        return 0.0

    smoothness = 0.0
    for i in range(1, len(trajectory)-1):
        # Compute acceleration using central difference
        ax = (trajectory[i+1][2] - trajectory[i-1][2]) / (2 * dt)
        ay = (trajectory[i+1][3] - trajectory[i-1][3]) / (2 * dt)
        smoothness += (ax*ax + ay*ay) * dt
    return smoothness

def compute_minimum_safety_margin(trajectory: List[Tuple[float, float]],
                                 obstacle_map: np.ndarray,
                                 resolution: float = 1.0) -> float:
    """
    Compute the minimum safety margin (distance to closest obstacle).

    Args:
        trajectory: List of (x, y) waypoints
        obstacle_map: 2D boolean array where True indicates obstacle
        resolution: Grid resolution in meters

    Returns:
        Minimum distance to obstacles
    """
    if len(trajectory) == 0:
        return float('inf')

    min_dist = float('inf')
    height, width = obstacle_map.shape

    for point in trajectory:
        x, y = point
        gx = int(x / resolution)
        gy = int(y / resolution)

        # Check if point is within bounds
        if gx < 0 or gx >= width or gy < 0 or gy >= height:
            return 0.0  # Out of bounds means collision

        # Find distance to nearest obstacle
        for i in range(height):
            for j in range(width):
                if obstacle_map[i, j]:
                    dist = np.sqrt((j - gx)**2 + (i - gy)**2) * resolution
                    if dist < min_dist:
                        min_dist = dist

    return min_dist

def compute_trajectory_metrics(trajectory: List[Tuple[float, float, float, float]],
                              obstacle_map: np.ndarray,
                              resolution: float = 1.0,
                              dt: float = 0.1) -> dict:
    """
    Compute all trajectory metrics.

    Args:
        trajectory: List of (x, y, vx, vy) states
        obstacle_map: 2D boolean array where True indicates obstacle
        resolution: Grid resolution in meters
        dt: Time step between states

    Returns:
        Dictionary containing all metrics
    """
    # Extract position trajectory for path length and safety margin
    pos_trajectory = [(state[0], state[1]) for state in trajectory]

    metrics = {
        'path_length': compute_path_length(pos_trajectory),
        'flight_time': compute_flight_time(trajectory, dt),
        'energy_index': compute_energy_index(trajectory, dt),
        'smoothness_index': compute_smoothness_index(trajectory, dt),
        'minimum_safety_margin': compute_minimum_safety_margin(pos_trajectory, obstacle_map, resolution)
    }
    return metrics

def normalize_metrics(metrics_list: List[dict]) -> List[dict]:
    """
    Normalize metrics across multiple trajectories for comparison.
    Each metric is normalized to [0, 1] where 0 is best and 1 is worst.

    Args:
        metrics_list: List of metric dictionaries

    Returns:
        List of normalized metric dictionaries
    """
    if not metrics_list:
        return []

    # Extract all metric values
    metric_names = ['path_length', 'flight_time', 'energy_index', 'smoothness_index', 'minimum_safety_margin']
    values = {name: [] for name in metric_names}

    for metrics in metrics_list:
        for name in metric_names:
            if name in metrics:
                values[name].append(metrics[name])

    # Compute min and max for each metric
    min_max = {}
    for name in metric_names:
        if values[name]:
            min_val = min(values[name])
            max_val = max(values[name])
            # For safety margin, higher is better, so we invert the normalization
            if name == 'minimum_safety_margin':
                min_max[name] = (min_val, max_val)
            else:
                min_max[name] = (min_val, max_val)

    # Normalize each metric
    normalized_list = []
    for metrics in metrics_list:
        normalized_metrics = {}
        for name in metric_names:
            if name in metrics and name in min_max:
                min_val, max_val = min_max[name]
                if max_val > min_val:
                    if name == 'minimum_safety_margin':
                        # For safety margin: higher value is better, so we invert
                        normalized = 1.0 - (metrics[name] - min_val) / (max_val - min_val)
                    else:
                        # For other metrics: lower value is better
                        normalized = (metrics[name] - min_val) / (max_val - min_val)
                else:
                    normalized = 0.0  # All values are the same
                normalized_metrics[name] = normalized
            else:
                normalized_metrics[name] = 0.0
        normalized_list.append(normalized_metrics)

    return normalized_list