"""
Comparison script for UAV trajectory planning methods.
This script loads a trained PINN, runs A* and Kino-RRT* planners,
computes metrics, generates figures, exports CSV, and creates GIF animations.
"""

import numpy as np
import time
import os
import sys
import argparse
from typing import List, Tuple, Optional, Dict

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from planners.astar import WindAwareAStar
from planners.kino_rrt import KinodynamicRRTStar
from evaluation.metrics import compute_trajectory_metrics, normalize_metrics
from evaluation.benchmark import load_trained_pinn_model, run_pinn_planner, export_results_to_csv
from visualization.plot_comparison import plot_trajectory_comparison, plot_metrics_comparison
from visualization.plot_validation import plot_validation_environment
from visualization.unified_bar_chart import create_paper_style_bar_chart
from visualization.animate_trajectory import create_trajectory_gif, create_comparison_gif
import matplotlib.pyplot as plt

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

def main():
    """Main comparison function."""
    parser = argparse.ArgumentParser(description='Compare UAV trajectory planning methods')
    parser.add_argument('--start', type=float, nargs=4, default=[0.0, 0.0, 0.0, 0.0],
                       help='Start state [x, y, vx, vy]')
    parser.add_argument('--goal', type=float, nargs=4, default=[90.0, 90.0, 0.0, 0.0],
                       help='Goal state [x, y, vx, vy]')
    parser.add_argument('--width', type=int, default=100,
                       help='Environment width')
    parser.add_argument('--height', type=int, default=100,
                       help='Environment height')
    parser.add_argument('--model_path', type=str, default='./models/trained_pinn_model.pth',
                       help='Path to trained PINN model')
    parser.add_argument('--output_dir', type=str, default='./comparison_results',
                       help='Directory to save results')
    parser.add_argument('--wind_pattern', type=str, default='shear',
                       choices=['constant', 'shear', 'vortex', 'turbulent'],
                       help='Wind field pattern')
    parser.add_argument('--dt', type=float, default=0.1,
                       help='Time step for simulation')
    parser.add_argument('--max_time', type=float, default=30.0,
                       help='Maximum simulation time')
    parser.add_argument('--create_gifs', action='store_true',
                       help='Create GIF animations')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save plots to files')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("UAV Trajectory Planning Methods Comparison")
    print("=" * 60)
    print(f"Start: {args.start[:2]}")
    print(f"Goal: {args.goal[:2]}")
    print(f"Environment: {args.width} x {args.height}")
    print(f"Wind Pattern: {args.wind_pattern}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 60)

    start_time = time.time()

    # Create environment
    print("Creating environment...")
    obstacle_map = np.zeros((args.height, args.width), dtype=bool)

    # Add some obstacles
    # Vertical wall
    obstacle_map[20:80, 40:42] = True
    # Horizontal wall
    obstacle_map[48:52, 20:80] = True
    # Rectangle obstacle
    obstacle_map[30:40, 70:80] = True
    obstacle_map[60:70, 70:80] = True

    # Create wind field
    print(f"Creating {args.wind_pattern} wind field...")
    if args.wind_pattern == "constant":
        Wx = np.full((args.height, args.width), 2.0)
        Wy = np.full((args.height, args.width), -1.0)
    elif args.wind_pattern == "shear":
        Wx = np.zeros((args.height, args.width))
        Wy = np.zeros((args.height, args.width))
        for i in range(args.height):
            wind_strength = 2.0 * (i / args.height)
            Wx[i, :] = wind_strength
            Wy[i, :] = -0.5 * wind_strength
    elif args.wind_pattern == "vortex":
        Wx = np.zeros((args.height, args.width))
        Wy = np.zeros((args.height, args.width))
        center_x, center_y = args.width // 2, args.height // 2
        max_strength = 3.0
        for i in range(args.height):
            for j in range(args.width):
                dx = j - center_x
                dy = i - center_y
                dist = np.sqrt(dx**2 + dy**2)
                if dist > 0:
                    theta = np.arctan2(dy, dx)
                    strength = max_strength * (1 - np.exp(-dist/15)) * np.exp(-dist/30)
                    Wx[i, j] = -strength * np.sin(theta)
                    Wy[i, j] = strength * np.cos(theta)
    elif args.wind_pattern == "turbulent":
        np.random.seed(42)
        Wx = np.random.uniform(-2, 2, (args.height, args.width))
        Wy = np.random.uniform(-2, 2, (args.height, args.width))
        try:
            from scipy.ndimage import gaussian_filter
            Wx = gaussian_filter(Wx, sigma=3.0)
            Wy = gaussian_filter(Wy, sigma=3.0)
        except ImportError:
            pass
    else:
        Wx = np.full((args.height, args.width), 2.0)
        Wy = np.full((args.height, args.width), -1.0)

    wind_field = (Wx, Wy)

    # Convert start and goal to tuples
    start_state = tuple(args.start)
    goal_state = tuple(args.goal)

    # Run comparison
    print("Running trajectory planning comparison...")
    comparison_start = time.time()

    # Import and run the benchmark comparison
    from evaluation.benchmark import run_comparison

    results = run_comparison(
        start=start_state,
        goal=goal_state,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        model_path=args.model_path,
        resolution=1.0,
        dt=args.dt
    )

    comparison_time = time.time() - comparison_start
    print(f"Comparison completed in {comparison_time:.2f} seconds")

    # Export results to CSV
    print("Exporting results to CSV...")
    csv_path = os.path.join(args.output_dir, "comparison_results.csv")
    export_results_to_csv(results, csv_path)

    # Generate plots
    if args.save_plots:
        print("Generating plots...")

        # Validation environment plot
        fig_env = plot_validation_environment(
            obstacle_map, wind_field, start_state, goal_state, resolution=1.0,
            save_path=os.path.join(args.output_dir, "validation_environment.png")
        )
        plt.close(fig_env)

        # Trajectory comparison
        fig_traj = plot_trajectory_comparison(
            results, obstacle_map, wind_field, start_state, goal_state, resolution=1.0,
            save_path=os.path.join(args.output_dir, "trajectory_comparison.png")
        )
        plt.close(fig_traj)

        # Metrics comparison
        fig_metrics = plot_metrics_comparison(
            results, save_path=os.path.join(args.output_dir, "metrics_comparison.png")
        )
        plt.close(fig_metrics)

        # Unified bar chart
        fig_unified = create_paper_style_bar_chart(
            results, save_path=os.path.join(args.output_dir, "unified_bar_chart.png")
        )
        plt.close(fig_unified)

    # Create GIF animations
    if args.create_gifs:
        print("Creating GIF animations...")

        # Individual trajectory GIFs
        methods = ['PINN', 'A*', 'Kino-RRT*']
        for method in methods:
            if results.get(method) and results[method].get('trajectory') is not None:
                gif_path = os.path.join(args.output_dir, f"{method.lower()}_trajectory.gif")
                create_trajectory_gif(
                    results[method]['trajectory'], obstacle_map, wind_field, method,
                    resolution=1.0, dt=args.dt, save_path=gif_path, fps=10
                )

        # Comparison GIF
        pinn_traj = results.get('PINN', {}).get('trajectory')
        astar_traj = results.get('A*', {}).get('trajectory')
        kino_traj = results.get('Kino-RRT*', {}).get('trajectory')

        if pinn_traj is not None and astar_traj is not None and kino_traj is not None:
            comparison_gif_path = os.path.join(args.output_dir, "comparison_trajectory.gif")
            create_comparison_gif(
                pinn_traj, astar_traj, kino_traj, obstacle_map, wind_field,
                resolution=1.0, dt=args.dt, save_path=comparison_gif_path, fps=10
            )

    # Print results summary
    print("\nResults Summary:")
    print("-" * 40)
    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            metrics = data['metrics']
            print(f"{method}:")
            print(f"  Path Length: {metrics.get('path_length', 0):.2f} m")
            print(f"  Flight Time: {metrics.get('flight_time', 0):.2f} s")
            print(f"  Energy Index: {metrics.get('energy_index', 0):.2f}")
            print(f"  Smoothness Index: {metrics.get('smoothness_index', 0):.2f}")
            print(f"  Safety Margin: {metrics.get('minimum_safety_margin', 0):.2f} m")
            print(f"  Planning Time: {metrics.get('planning_time', 0):.2f} s")
        else:
            print(f"{method}: Failed to find valid path")
        print()

    total_time = time.time() - start_time
    print("=" * 60)
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()