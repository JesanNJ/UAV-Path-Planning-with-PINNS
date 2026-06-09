import numpy as np
import heapq
from typing import List, Tuple, Optional
from planners.planner_utils import Node, collision_check, heuristic
from planners.spline_smoothing import spline_smooth

class WindAwareAStar:
    def __init__(self, grid_size: Tuple[int, int], obstacle_map: np.ndarray,
                 wind_field: Tuple[np.ndarray, np.ndarray],
                 resolution: float = 1.0,
                 safety_distance: float = 1.0,
                 wind_penalty_weight: float = 1.0,
                 obstacle_penalty_weight: float = 1.0):
        """
        Initialize Wind-Aware A* planner.

        Args:
            grid_size: (width, height) of the grid
            obstacle_map: 2D boolean array where True indicates obstacle
            wind_field: Tuple (Wx, Wy) of wind components as 2D arrays
            resolution: Grid resolution in meters
            safety_distance: Minimum distance to obstacles for penalty
            wind_penalty_weight: Weight for wind penalty term
            obstacle_penalty_weight: Weight for obstacle proximity penalty
        """
        self.width, self.height = grid_size
        self.obstacle_map = obstacle_map
        self.Wx, self.Wy = wind_field
        self.resolution = resolution
        self.safety_distance = safety_distance
        self.wind_penalty_weight = wind_penalty_weight
        self.obstacle_penalty_weight = obstacle_penalty_weight

        # 8-connected movements (dx, dy)
        self.movements = [
            (1, 0), (-1, 0), (0, 1), (0, -1),   # 4-connected
            (1, 1), (-1, -1), (1, -1), (-1, 1)  # 4-diagonal
        ]

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        """
        Plan path using Wind-Aware A*.

        Args:
            start: (x, y) start position in world coordinates
            goal: (x, y) goal position in world coordinates

        Returns:
            List of waypoints [(x, y), ...] or None if no path found
        """
        # Convert world coordinates to grid coordinates
        start_grid = (int(start[0] / self.resolution), int(start[1] / self.resolution))
        goal_grid = (int(goal[0] / self.resolution), int(goal[1] / self.resolution))

        # Check if start or goal is in obstacle
        if self._is_obstacle(start_grid) or self._is_obstacle(goal_grid):
            return None

        # Initialize open and closed lists
        open_list = []
        closed_set = set()

        # Create start node
        start_node = Node(
            position=start_grid,
            parent=None,
            g=0.0,
            h=heuristic(start_grid, goal_grid),
            wind_cost=0.0
        )
        start_node.f = start_node.g + start_node.h

        heapq.heappush(open_list, (start_node.f, start_node))

        while open_list:
            # Get node with lowest f cost
            _, current_node = heapq.heappop(open_list)

            # Check if goal reached
            if current_node.position == goal_grid:
                # Reconstruct path
                path = []
                while current_node:
                    path.append(current_node.position)
                    current_node = current_node.parent
                path.reverse()

                # Convert grid path to world coordinates
                world_path = [
                    (x * self.resolution, y * self.resolution)
                    for x, y in path
                ]

                # Apply spline smoothing
                smoothed_path = spline_smooth(world_path, obstacle_map=self.obstacle_map,
                                            resolution=self.resolution)
                return smoothed_path

            # Add to closed set
            closed_set.add(current_node.position)

            # Explore neighbors
            for dx, dy in self.movements:
                neighbor_pos = (current_node.position[0] + dx, current_node.position[1] + dy)

                # Check bounds
                if not (0 <= neighbor_pos[0] < self.width and 0 <= neighbor_pos[1] < self.height):
                    continue

                # Skip if in closed set
                if neighbor_pos in closed_set:
                    continue

                # Check collision
                if self._is_obstacle(neighbor_pos):
                    continue

                # Calculate movement cost
                move_cost = np.sqrt(dx*dx + dy*dy) * self.resolution

                # Calculate wind penalty at current position
                wx = self.Wx[current_node.position[1], current_node.position[0]]
                wy = self.Wy[current_node.position[1], current_node.position[0]]

                # Wind penalty: dot product of movement vector and wind vector
                move_vec = np.array([dx, dy]) * self.resolution
                wind_vec = np.array([wx, wy])
                wind_penalty = -np.dot(move_vec, wind_vec) / (np.linalg.norm(move_vec) * np.linalg.norm(wind_vec) + 1e-8)
                wind_penalty = max(0, wind_penalty)  # Only penalize headwind

                # Calculate obstacle proximity penalty
                obstacle_penalty = self._obstacle_proximity_penalty(neighbor_pos)

                # Total cost for this step
                step_cost = move_cost + \
                           self.wind_penalty_weight * wind_penalty + \
                           self.obstacle_penalty_weight * obstacle_penalty

                # Create neighbor node
                neighbor_g = current_node.g + step_cost
                neighbor_h = heuristic(neighbor_pos, goal_grid)
                neighbor_node = Node(
                    position=neighbor_pos,
                    parent=current_node,
                    g=neighbor_g,
                    h=neighbor_h,
                    wind_cost=wind_penalty
                )
                neighbor_node.f = neighbor_g + neighbor_h

                # Check if neighbor is in open list with better g
                found_in_open = False
                for i, (f, node) in enumerate(open_list):
                    if node.position == neighbor_pos:
                        if neighbor_g < node.g:
                            # Update node
                            open_list[i] = (neighbor_node.f, neighbor_node)
                            heapq.heapify(open_list)
                        found_in_open = True
                        break

                if not found_in_open:
                    heapq.heappush(open_list, (neighbor_node.f, neighbor_node))

        # No path found
        return None

    def _is_obstacle(self, pos: Tuple[int, int]) -> bool:
        """Check if grid position is obstacle."""
        x, y = pos
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.obstacle_map[y, x]
        return True  # Out of bounds treated as obstacle

    def _obstacle_proximity_penalty(self, pos: Tuple[int, int]) -> float:
        """
        Calculate penalty based on proximity to obstacles.
        Returns higher penalty when closer to obstacles.
        """
        x, y = pos
        min_dist = float('inf')

        # Search in a local window for efficiency
        window_size = int(self.safety_distance / self.resolution) + 2
        x_min = max(0, x - window_size)
        x_max = min(self.width, x + window_size + 1)
        y_min = max(0, y - window_size)
        y_max = min(self.height, y + window_size + 1)

        for i in range(x_min, x_max):
            for j in range(y_min, y_max):
                if self.obstacle_map[j, i]:
                    dist = np.sqrt((i - x)**2 + (j - y)**2) * self.resolution
                    if dist < min_dist:
                        min_dist = dist

        if min_dist == float('inf'):
            return 0.0  # No obstacles found

        # Penalty inversely proportional to distance
        if min_dist < self.safety_distance:
            return (self.safety_distance - min_dist) / self.safety_distance
        return 0.0

def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Euclidean distance heuristic."""
    return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)