import numpy as np
import time
from typing import List, Tuple, Optional, Dict
import sys
import os

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from planners.astar import WindAwareAStar
from planners.kino_rrt import KinodynamicRRTStar
from evaluation.metrics import compute_trajectory_metrics, normalize_metrics
import matplotlib.pyplot as plt

def load_trained_pinn_model(model_path: str):
    """
    Load a trained PINN model.
    This is a placeholder function - in practice, you would load your actual trained model.

    Args:
        model_path: Path to the trained model

    Returns:
        A function that takes (x, y, t) and returns (ux, uy) control inputs
    """
    # Placeholder implementation
    def pinn_controller(x, y, t):
        # Simple proportional controller towards goal as placeholder
        goal_x, goal_y = 90.0, 90.0  # Example goal
        ux = 0.1 * (goal_x - x)
        uy = 0.1 * (goal_y - y)
        # Clip controls
        ux = np.clip(ux, -1.0, 1.0)
        uy = np.clip(uy, -1.0, 1.0)
        return ux, uy

    return pinn_controller

def run_pinn_planner(start: Tuple[float, float, float, float],
                    goal: Tuple[float, float, float, float],
                    obstacle_map: np.ndarray,
                    wind_field: Tuple[np.ndarray, np.ndarray],
                    model_path: str,
                    dt: float = 0.1,
                    max_time: float = 30.0) -> Optional[List[Tuple[float, float, float, float]]]:
    """
    Run PINN-based trajectory planning.

    Args:
        start: (x, y, vx, vy) start state
        goal: (x, y, vx, vy) goal state
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        model_path: Path to trained PINN model
        dt: Time step
        max_time: Maximum simulation time

    Returns:
        Trajectory as list of states or None if failed
    """
    # Load the PINN model
    pinn_controller = load_trained_pinn_model(model_path)

    # Simulate trajectory using PINN controller
    trajectory = []
    current_state = start
    trajectory.append(current_state)

    # Get dimensions
    height, width = obstacle_map.shape
    resolution = 1.0  # Assuming 1m resolution

    Wx, Wy = wind_field

    for t in np.arange(0, max_time, dt):
        x, y, vx, vy = current_state

        # Check if goal reached
        dist_to_goal = np.sqrt((x - goal[0])**2 + (y - goal[1])**2)
        if dist_to_goal < 0.5:  # Within 0.5m of goal
            break

        # Get PINN control
        ux, uy = pinn_controller(x, y, t)

        # Get wind at current position
        gx = int(x / resolution)
        gy = int(y / resolution)
        gx = max(0, min(width - 1, gx))
        gy = max(0, min(height - 1, gy))
        wx = Wx[gy, gx]
        wy = Wy[gy, gx]

        # Simple drag coefficient
        cd = 0.1

        # Integrate forward
        dx = vx * dt
        dy = vy * dt
        dvx = (ux - cd * vx + wx) * dt
        dvy = (uy - cd * vy + wy) * dt

        new_x = x + dx
        new_y = y + dy
        new_vx = vx + dvx
        new_vy = vy + dvy

        new_state = (new_x, new_y, new_vx, new_vy)

        # Check for collision
        if not collision_check((new_x, new_y), obstacle_map, resolution, safety_distance=0.5):
            break

        trajectory.append(new_state)
        current_state = new_state

        # Check if we've exceeded max time
        if t >= max_time:
            break

    return trajectory if len(trajectory) > 1 else None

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

def run_comparison(start: Tuple[float, float, float, float],
                  goal: Tuple[float, float, float, float],
                  obstacle_map: np.ndarray,
                  wind_field: Tuple[np.ndarray, np.ndarray],
                  model_path: str,
                  resolution: float = 1.0,
                  dt: float = 0.1) -> Dict[str, Dict]:
    """
    Run comparison between PINN, A*, and Kino-RRT* planners.

    Args:
        start: (x, y, vx, vy) start state
        goal: (x, y, vx, vy) goal state
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        model_path: Path to trained PINN model
        resolution: Grid resolution in meters
        dt: Time step

    Returns:
        Dictionary containing trajectories and metrics for each method
    """
    results = {}

    # Run PINN planner
    print("Running PINN planner...")
    start_time = time.time()
    pinn_trajectory = run_pinn_planner(start, goal, obstacle_map, wind_field, model_path, dt)
    pinn_time = time.time() - start_time

    if pinn_trajectory is not None:
        pinn_metrics = compute_trajectory_metrics(pinn_trajectory, obstacle_map, resolution, dt)
        pinn_metrics['planning_time'] = pinn_time
        results['PINN'] = {
            'trajectory': pinn_trajectory,
            'metrics': pinn_metrics
        }
    else:
        print("PINN planner failed to find a path")
        results['PINN'] = {
            'trajectory': None,
            'metrics': None
        }

    # Run A* planner
    print("Running A* planner...")
    start_time = time.time()
    # Convert start and goal to position only for A*
    start_pos = (start[0], start[1])
    goal_pos = (goal[0], goal[1])
    astar_planner = WindAwareAStar(
        grid_size=(obstacle_map.shape[1], obstacle_map.shape[0]),
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        resolution=resolution
    )
    astar_path = astar_planner.plan(start_pos, goal_pos)
    astar_time = time.time() - start_time

    if astar_path is not None:
        # Convert path to trajectory format (add velocity estimates)
        astar_trajectory = []
        for i, (x, y) in enumerate(astar_path):
            # Estimate velocities based on path direction
            if i == 0:
                if len(astar_path) > 1:
                    vx = (astar_path[i+1][0] - astar_path[i][0]) / dt
                    vy = (astar_path[i+1][1] - astar_path[i][1]) / dt
                else:
                    vx = 0.0
                    vy = 0.0
            elif i == len(astar_path) - 1:
                vx = (astar_path[i][0] - astar_path[i-1][0]) / dt
                vy = (astar_path[i][1] - astar_path[i-1][1]) / dt
            else:
                vx = (astar_path[i+1][0] - astar_path[i-1][0]) / (2 * dt)
                vy = (astar_path[i+1][1] - astar_path[i-1][1]) / (2 * dt)
            astar_trajectory.append((x, y, vx, vy))

        astar_metrics = compute_trajectory_metrics(astar_trajectory, obstacle_map, resolution, dt)
        astar_metrics['planning_time'] = astar_time
        results['A*'] = {
            'trajectory': astar_trajectory,
            'metrics': astar_metrics
        }
    else:
        print("A* planner failed to find a path")
        results['A*'] = {
            'trajectory': None,
            'metrics': None
        }

    # Run Kino-RRT* planner
    print("Running Kino-RRT* planner...")
    start_time = time.time()
    kino_rrt_planner = KinodynamicRRTStar(
        start=start,
        goal=goal,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        dt=dt,
        max_time=30.0,
        goal_sample_rate=0.05,
        max_iter=1000,
        rewire_radius=2.0,
        resolution=resolution
    )
    kino_rrt_trajectory = kino_rrt_planner.plan()
    kino_rrt_time = time.time() - start_time

    if kino_rrt_trajectory is not None:
        kino_rrt_metrics = compute_trajectory_metrics(kino_rrt_trajectory, obstacle_map, resolution, dt)
        kino_rrt_metrics['planning_time'] = kino_rrt_time
        results['Kino-RRT*'] = {
            'trajectory': kino_rrt_trajectory,
            'metrics': kino_rrt_metrics
        }
    else:
        print("Kino-RRT* planner failed to find a path")
        results['Kino-RRT*'] = {
            'trajectory': None,
            'metrics': None
        }

    return results

def export_results_to_csv(results: Dict[str, Dict], filename: str):
    """
    Export comparison results to CSV file.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        filename: Output CSV filename
    """
    import csv

    # Prepare data for CSV
    rows = []
    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            metrics = data['metrics']
            row = {
                'Method': method,
                'Path_Length': metrics.get('path_length', 0),
                'Flight_Time': metrics.get('flight_time', 0),
                'Energy_Index': metrics.get('energy_index', 0),
                'Smoothness_Index': metrics.get('smoothness_index', 0),
                'Minimum_Safety_Margin': metrics.get('minimum_safety_margin', 0),
                'Planning_Time': metrics.get('planning_time', 0)
            }
            rows.append(row)

    # Write to CSV
    if rows:
        fieldnames = ['Method', 'Path_Length', 'Flight_Time', 'Energy_Index',
                     'Smoothness_Index', 'Minimum_Safety_Margin', 'Planning_Time']
        with open(filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

if __name__ == "__main__":
    # Example usage
    print("Benchmark script for UAV trajectory planning comparison")
    print("This script compares PINN, A*, and Kino-RRT* planners")