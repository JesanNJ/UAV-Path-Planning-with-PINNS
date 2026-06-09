import numpy as np
from typing import List, Tuple, Optional

try:
    from scipy.interpolate import splprep, splev
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    # Fallback: simple moving average smoothing
    def _moving_average_smooth(path: List[Tuple[float, float]],
                              window_size: int = 3) -> List[Tuple[float, float]]:
        if len(path) < window_size:
            return path
        smoothed = []
        half_window = window_size // 2
        for i in range(len(path)):
            start = max(0, i - half_window)
            end = min(len(path), i + half_window + 1)
            window = path[start:end]
            avg_x = sum(p[0] for p in window) / len(window)
            avg_y = sum(p[1] for p in window) / len(window)
            smoothed.append((avg_x, avg_y))
        return smoothed

def spline_smooth(path: List[Tuple[float, float]],
                 obstacle_map: Optional[np.ndarray] = None,
                 resolution: float = 1.0,
                 smoothing_factor: float = 0.1,
                 num_points: int = 50) -> List[Tuple[float, float]]:
    """
    Smooth a path using cubic spline interpolation.

    Args:
        path: List of (x, y) waypoints
        obstacle_map: Obstacle map for collision checking (not used in smoothing, kept for interface)
        resolution: Grid resolution in meters
        smoothing_factor: Smoothing factor (0 for interpolation, >0 for smoothing)
        num_points: Number of points in the smoothed path

    Returns:
        Smoothed list of (x, y) waypoints
    """
    if len(path) < 3:
        return path

    if SCIPY_AVAILABLE:
        return _spline_smooth_scipy(path, smoothing_factor, num_points)
    else:
        return _moving_average_smooth(path, window_size=5)

def _spline_smooth_scipy(path: List[Tuple[float, float]],
                        smoothing_factor: float,
                        num_points: int) -> List[Tuple[float, float]]:
    """Smooth using scipy's splprep and splev."""
    path_np = np.array(path)
    x = path_np[:, 0]
    y = path_np[:, 1]

    # Compute cumulative chord length for parameterization
    diffs = np.diff(path_np, axis=0)
    seg_lengths = np.sqrt(np.sum(diffs**2, axis=1))
    cum_length = np.concatenate([[0], np.cumsum(seg_lengths)])
    # Normalize to [0,1] for splprep parameter u
    if cum_length[-1] > 0:
        u = cum_length / cum_length[-1]
    else:
        u = np.linspace(0, 1, len(path))

    # Create spline representation
    try:
        tck, u = splprep([x, y], u=u, s=smoothing_factor * len(path), per=False)
        # Evaluate spline
        u_fine = np.linspace(0, 1, num_points)
        x_fine, y_fine = splev(u_fine, tck)
        smoothed_path = list(zip(x_fine, y_fine))
        return smoothed_path
    except Exception:
        # Fallback to original path if spline fails
        return path

def _simple_smooth(path: List[Tuple[float, float]],
                  window_size: int = 3) -> List[Tuple[float, float]]:
    """Simple moving average smoothing as fallback."""
    if len(path) < window_size:
        return path
    smoothed = []
    half_window = window_size // 2
    for i in range(len(path)):
        start = max(0, i - half_window)
        end = min(len(path), i + half_window + 1)
        window = path[start:end]
        avg_x = sum(p[0] for p in window) / len(window)
        avg_y = sum(p[1] for p in window) / len(window)
        smoothed.append((avg_x, avg_y))
    return smoothed