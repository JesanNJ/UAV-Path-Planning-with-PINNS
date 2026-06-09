import numpy as np
from typing import List, Tuple, Optional

class Node:
    def __init__(self, position: Tuple[float, float], state: Optional[Tuple[float, float, float, float]] = None,
                 parent: Optional['Node'] = None, cost: float = 0.0):
        self.position = position  # (x, y) in grid or world coordinates
        self.state = state        # (x, y, vx, vy) for kinodynamic planners
        self.parent = parent
        self.cost = cost          # Cost to reach this node
        self.g = 0.0              # Cost from start to this node (for A*)
        self.h = 0.0              # Heuristic cost to goal (for A*)
        self.f = 0.0              # Total cost (g + h)
        self.wind_cost = 0.0      # Wind cost component (for A*)

def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Euclidean distance heuristic."""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

def collision_check(pos: Tuple[float, float], obstacle_map: np.ndarray,
                    resolution: float, safety_distance: float) -> bool:
    """
    Check if position is in collision with obstacles considering safety distance.

    Args:
        pos: (x, y) position in world coordinates
        obstacle_map: 2D boolean array where True indicates obstacle
        resolution: Grid resolution in meters
        safety_distance: Minimum distance to obstacles for collision

    Returns:
        True if in collision, False otherwise
    """
    x, y = pos
    gx = int(x / resolution)
    gy = int(y / resolution)
    if gx < 0 or gx >= obstacle_map.shape[1] or gy < 0 or gy >= obstacle_map.shape[0]:
        return True  # Out of bounds
    if obstacle_map[gy, gx]:
        return True  # In obstacle

    # Check safety distance
    if safety_distance <= 0:
        return False

    # Convert safety distance to grid cells
    safety_cells = int(safety_distance / resolution) + 1
    x_min = max(0, gx - safety_cells)
    x_max = min(obstacle_map.shape[1], gx + safety_cells + 1)
    y_min = max(0, gy - safety_cells)
    y_max = min(obstacle_map.shape[0], gy + safety_cells + 1)

    for i in range(x_min, x_max):
        for j in range(y_min, y_max):
            if obstacle_map[j, i]:
                dist = np.sqrt((i - gx)**2 + (j - gy)**2) * resolution
                if dist < safety_distance:
                    return True
    return False