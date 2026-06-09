import numpy as np
from typing import List, Tuple, Optional
from planners.planner_utils import Node, collision_check
import math

class KinodynamicRRTStar:
    def __init__(self, start: Tuple[float, float, float, float],
                 goal: Tuple[float, float, float, float],
                 obstacle_map: np.ndarray,
                 wind_field: Tuple[np.ndarray, np.ndarray],
                 dt: float = 0.1,
                 max_time: float = 30.0,
                 goal_sample_rate: float = 0.05,
                 max_iter: int = 1000,
                 rewire_radius: float = 2.0,
                 cd: float = 0.1,
                 resolution: float = 1.0,
                 safety_distance: float = 1.0,
                 max_ux: float = 1.0,
                 max_uy: float = 1.0):
        """
        Initialize Kinodynamic RRT* planner.

        Args:
            start: (x, y, vx, vy) start state
            goal: (x, y, vx, vy) goal state
            obstacle_map: 2D boolean array where True indicates obstacle
            wind_field: Tuple (Wx, Wy) of wind components as 2D arrays
            dt: Time step for integration
            max_time: Maximum simulation time per step
            goal_sample_rate: Probability of sampling goal
            max_iter: Maximum number of iterations
            rewire_radius: Radius for rewiring
            cd: Drag coefficient
            resolution: Grid resolution in meters
            safety_distance: Minimum distance to obstacles for collision
            max_ux, max_uy: Maximum control inputs
        """
        self.start_node = Node(position=start[:2], state=start, parent=None, cost=0.0)
        self.goal_node = Node(position=goal[:2], state=goal, parent=None, cost=0.0)
        self.obstacle_map = obstacle_map
        self.Wx, self.Wy = wind_field
        self.dt = dt
        self.max_time = max_time
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.rewire_radius = rewire_radius
        self.cd = cd
        self.resolution = resolution
        self.safety_distance = safety_distance
        self.max_ux = max_ux
        self.max_uy = max_uy

        self.nodes = [self.start_node]
        self.path = None

        # Get dimensions of obstacle map and wind field
        self.height, self.width = obstacle_map.shape
        assert self.Wx.shape == (self.height, self.width)
        assert self.Wy.shape == (self.height, self.width)

    def plan(self) -> Optional[List[Tuple[float, float, float, float]]]:
        """
        Run Kinodynamic RRT* planning.

        Returns:
            List of states [(x, y, vx, vy), ...] or None if no path found
        """
        for i in range(self.max_iter):
            # Sample random state
            if np.random.random() < self.goal_sample_rate:
                sample_state = self.goal_node.state
            else:
                sample_state = self._sample_state()

            # Find nearest node
            nearest_node = self._nearest_node(sample_state[:2])

            # Propagate from nearest node towards sample
            new_state = self._propagate(nearest_node.state, sample_state)

            # Check if new state is valid (collision free)
            if not self._is_state_valid(new_state):
                continue

            # Create new node
            new_node = Node(
                position=new_state[:2],
                state=new_state,
                parent=nearest_node,
                cost=nearest_node.cost + self._compute_cost(nearest_node.state, new_state)
            )

            # Find nodes in rewiring radius
            near_nodes = self._find_near_nodes(new_node.position)

            # Choose parent with minimum cost
            self._choose_parent(new_node, near_nodes)

            # Add new node to the tree
            self.nodes.append(new_node)

            # Rewire the tree
            self._rewire(new_node, near_nodes)

            # Check if goal is reached
            if self._is_goal_reached(new_node.state):
                self.goal_node.parent = new_node.parent
                self.goal_node.cost = new_node.cost + self._compute_cost(new_node.state, self.goal_node.state)
                self.goal_node.state = self.goal_node.state
                self.path = self._extract_path(self.goal_node)
                return self.path

        # If no path found after max_iter, try to connect to goal from the closest node
        if self.path is None:
            closest_node = self._nearest_node(self.goal_node.position)
            if self._is_state_valid(self.goal_node.state) and self._is_valid_transition(closest_node.state, self.goal_node.state):
                self.goal_node.parent = closest_node
                self.goal_node.cost = closest_node.cost + self._compute_cost(closest_node.state, self.goal_node.state)
                self.path = self._extract_path(self.goal_node)
                return self.path

        return None

    def _sample_state(self) -> Tuple[float, float, float, float]:
        """Sample a random state within the environment bounds."""
        x = np.random.uniform(0, self.width * self.resolution)
        y = np.random.uniform(0, self.height * self.resolution)
        vx = np.random.uniform(-self.max_ux, self.max_ux)
        vy = np.random.uniform(-self.max_uy, self.max_uy)
        return (x, y, vx, vy)

    def _nearest_node(self, position: Tuple[float, float]) -> Node:
        """Find the nearest node in the tree to the given position."""
        min_dist = float('inf')
        nearest_node = None
        for node in self.nodes:
            dist = np.linalg.norm(np.array(node.position) - np.array(position))
            if dist < min_dist:
                min_dist = dist
                nearest_node = node
        return nearest_node

    def _propagate(self, from_state: Tuple[float, float, float, float],
                   to_state: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """
        Propagate from_state towards to_state using sampled controls and forward integration.

        Returns:
            New state after applying controls for time dt.
        """
        # Sample control inputs
        ux = np.random.uniform(-self.max_ux, self.max_ux)
        uy = np.random.uniform(-self.max_uy, self.max_uy)

        # Current state
        x, y, vx, vy = from_state

        # Get wind at current position (grid index)
        gx = int(x / self.resolution)
        gy = int(y / self.resolution)
        gx = max(0, min(self.width - 1, gx))
        gy = max(0, min(self.height - 1, gy))
        wx = self.Wx[gy, gx]
        wy = self.Wy[gy, gx]

        # Integrate forward using Euler method
        dx = vx * self.dt
        dy = vy * self.dt
        dvx = (ux - self.cd * vx + wx) * self.dt
        dvy = (uy - self.cd * vy + wy) * self.dt

        new_x = x + dx
        new_y = y + dy
        new_vx = vx + dvx
        new_vy = vy + dvy

        return (new_x, new_y, new_vx, new_vy)

    def _is_state_valid(self, state: Tuple[float, float, float, float]) -> bool:
        """Check if state is within bounds and not in collision."""
        x, y, _, _ = state
        # Check bounds
        if x < 0 or x >= self.width * self.resolution or y < 0 or y >= self.height * self.resolution:
            return False
        # Check collision
        gx = int(x / self.resolution)
        gy = int(y / self.resolution)
        if self.obstacle_map[gy, gx]:
            return False
        # Optional: check safety distance to obstacles
        return True

    def _is_valid_transition(self, from_state: Tuple[float, float, float, float],
                             to_state: Tuple[float, float, float, float]) -> bool:
        """Check if the transition between two states is valid (collision free)."""
        # Simple approach: check midpoint and endpoints
        states = [from_state, to_state]
        mid_state = (
            (from_state[0] + to_state[0]) / 2,
            (from_state[1] + to_state[1]) / 2,
            (from_state[2] + to_state[2]) / 2,
            (from_state[3] + to_state[3]) / 2
        )
        states.append(mid_state)
        for state in states:
            if not self._is_state_valid(state):
                return False
        return True

    def _compute_cost(self, from_state: Tuple[float, float, float, float],
                      to_state: Tuple[float, float, float, float]) -> float:
        """Compute cost of transition (time + control effort)."""
        # Time cost
        dt = self.dt
        # Control effort cost
        dux = (to_state[2] - from_state[2]) / dt + self.cd * from_state[2] - self.Wx[
            int(from_state[1] / self.resolution), int(from_state[0] / self.resolution)
        ]
        duy = (to_state[3] - from_state[3]) / dt + self.cd * from_state[3] - self.Wy[
            int(from_state[1] / self.resolution), int(from_state[0] / self.resolution)
        ]
        control_cost = dux**2 + duy**2
        return dt + 0.1 * control_cost  # Weight for control effort

    def _find_near_nodes(self, position: Tuple[float, float]) -> List[Node]:
        """Find nodes within rewiring radius."""
        near_nodes = []
        for node in self.nodes:
            dist = np.linalg.norm(np.array(node.position) - np.array(position))
            if dist <= self.rewire_radius:
                near_nodes.append(node)
        return near_nodes

    def _choose_parent(self, new_node: Node, near_nodes: List[Node]) -> None:
        """Choose the parent that gives the lowest cost to the new node."""
        min_cost = new_node.cost
        best_parent = new_node.parent
        for node in near_nodes:
            if self._is_valid_transition(node.state, new_node.state):
                cost = node.cost + self._compute_cost(node.state, new_node.state)
                if cost < min_cost:
                    min_cost = cost
                    best_parent = node
        new_node.parent = best_parent
        new_node.cost = min_cost

    def _rewire(self, new_node: Node, near_nodes: List[Node]) -> None:
        """Rewire the tree to improve paths."""
        for node in near_nodes:
            if node == new_node.parent:
                continue
            if self._is_valid_transition(new_node.state, node.state):
                cost = new_node.cost + self._compute_cost(new_node.state, node.state)
                if cost < node.cost:
                    node.parent = new_node
                    node.cost = cost

    def _is_goal_reached(self, state: Tuple[float, float, float, float]) -> bool:
        """Check if the state is close enough to the goal."""
        dx = state[0] - self.goal_node.state[0]
        dy = state[1] - self.goal_node.state[1]
        dvx = state[2] - self.goal_node.state[2]
        dvy = state[3] - self.goal_node.state[3]
        pos_threshold = 0.5 * self.resolution
        vel_threshold = 0.5
        return (abs(dx) < pos_threshold and abs(dy) < pos_threshold and
                abs(dvx) < vel_threshold and abs(dvy) < vel_threshold)

    def _extract_path(self, goal_node: Node) -> List[Tuple[float, float, float, float]]:
        """Extract path from start to goal."""
        path = []
        node = goal_node
        while node:
            path.append(node.state)
            node = node.parent
        path.reverse()
        return path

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