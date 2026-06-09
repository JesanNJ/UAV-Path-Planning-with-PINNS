import numpy as np
import time
import os
import sys
from typing import List, Tuple, Optional, Dict

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from planners.astar import WindAwareAStar
from planners.kino_rrt import KinodynamicRRTStar
from evaluation.metrics import compute_trajectory_metrics
from evaluation.benchmark import run_pinn_planner, load_trained_pinn_model
from visualization.plot_validation import plot_validation_environment
from visualization.plot_comparison import plot_trajectory_comparison, plot_metrics_comparison
from visualization.unified_bar_chart import create_paper_style_bar_chart
from evaluation.statistics import compute_mean_std, compare_methods_statistically
import matplotlib.pyplot as plt

def create_denser_obstacle_env(width: int = 100, height: int = 100) -> np.ndarray:
    """
    Create a denser obstacle environment for validation.

    Args:
        width: Width of the environment grid
        height: Height of the environment grid

    Returns:
        2D boolean array where True indicates obstacle
    """
    obstacle_map = np.zeros((height, width), dtype=bool)

    # Add multiple vertical walls
    for x in range(20, 80, 15):
        obstacle_map[10:90, x:x+3] = True

    # Add multiple horizontal walls
    for y in range(30, 70, 15):
        obstacle_map[y:y+3, 20:80] = True

    # Add rectangular obstacles
    obstacle_map[20:30, 60:70] = True
    obstacle_map[40:50, 60:70] = True
    obstacle_map[60:70, 60:70] = True
    obstacle_map[30:40, 80:90] = True
    obstacle_map[50:60, 80:90] = True
    obstacle_map[70:80, 80:90] = True

    # Add circular obstacle (approximated)
    center_x, center_y = 50, 50
    radius = 12
    for i in range(height):
        for j in range(width):
            if (i - center_y)**2 + (j - center_x)**2 <= radius**2:
                obstacle_map[i, j] = True

    return obstacle_map

def create_wind_field(obstacle_map: np.ndarray,
                     wind_pattern: str = "shear") -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a wind field for the environment.

    Args:
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_pattern: Type of wind pattern ("constant", "shear", "vortex", "turbulent")

    Returns:
        Tuple of (Wx, Wy) wind components as 2D arrays
    """
    height, width = obstacle_map.shape

    if wind_pattern == "constant":
        # Constant wind field
        Wx = np.full((height, width), 3.0)  # 3 m/s in x direction
        Wy = np.full((height, width), -1.5) # -1.5 m/s in y direction

    elif wind_pattern == "shear":
        # Wind shear: increases with y position
        Wx = np.zeros((height, width))
        Wy = np.zeros((height, width))
        for i in range(height):
            # Wind increases linearly from bottom to top
            wind_strength = 2.0 * (i / height)  # 0 to 2 m/s
            Wx[i, :] = wind_strength
            Wy[i, :] = -0.5 * wind_strength     # Some cross-wind

    elif wind_pattern == "vortex":
        # Vortex wind field
        Wx = np.zeros((height, width))
        Wy = np.zeros((height, width))
        center_x, center_y = width // 2, height // 2
        max_strength = 3.0
        for i in range(height):
            for j in range(width):
                dx = j - center_x
                dy = i - center_y
                dist = np.sqrt(dx**2 + dy**2)
                if dist > 0:
                    # Tangential velocity
                    theta = np.arctan2(dy, dx)
                    strength = max_strength * (1 - np.exp(-dist/15)) * np.exp(-dist/30)
                    Wx[i, j] = -strength * np.sin(theta)
                    Wy[i, j] = strength * np.cos(theta)

    elif wind_pattern == "turbulent":
        # Turbulent wind field with random fluctuations
        np.random.seed(42)  # For reproducibility
        Wx = np.random.uniform(-2, 2, (height, width))
        Wy = np.random.uniform(-2, 2, (height, width))
        # Add some spatial correlation
        from scipy.ndimage import gaussian_filter
        try:
            Wx = gaussian_filter(Wx, sigma=3.0)
            Wy = gaussian_filter(Wy, sigma=3.0)
        except ImportError:
            # If scipy not available, use basic filtering
            pass

    else:
        # Default to constant wind
        Wx = np.full((height, width), 2.0)
        Wy = np.full((height, width), -1.0)

    return Wx, Wy

def run_validation_experiments(num_runs: int = 5,
                              output_dir: str = "./validation_results") -> Dict:
    """
    Run validation experiments in denser obstacle environment.

    Args:
        num_runs: Number of experimental runs for statistical significance
        output_dir: Directory to save results

    Returns:
        Dictionary containing all experimental results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running validation experiments with {num_runs} runs...")
    print(f"Results will be saved to: {output_dir}")

    # Create denser obstacle environment
    obstacle_map = create_denser_obstacle_env()
    print(f"Environment size: {obstacle_map.shape[1]} x {obstacle_map.shape[0]} cells")

    # Create wind field
    Wx, Wy = create_wind_field(obstacle_map, wind_pattern="shear")
    wind_field = (Wx, Wy)
    print("Wind field created with shear pattern")

    # Define start and goal states
    start = (5.0, 5.0, 0.0, 0.0)   # Bottom left corner
    goal = (95.0, 95.0, 0.0, 0.0)  # Top right corner
    print(f"Start: {start[:2]}, Goal: {goal[:2]}")

    # Dummy model path for PINN (in practice, this would be a real trained model)
    model_path = "./models/trained_pinn_model.pth"

    # Store results from all runs
    all_results = []

    for run in range(num_runs):
        print(f"\n--- Run {run + 1}/{num_runs} ---")
        start_time = time.time()

        # Import benchmark function locally to avoid circular imports
        sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'evaluation'))
        from benchmark import run_comparison

        # Run comparison between methods
        results = run_comparison(
            start=start,
            goal=goal,
            obstacle_map=obstacle_map,
            wind_field=wind_field,
            model_path=model_path,
            resolution=1.0,
            dt=0.1
        )

        all_results.append(results)
        run_time = time.time() - start_time
        print(f"Run {run + 1} completed in {run_time:.2f} seconds")

        # Save individual run results
        run_dir = os.path.join(output_dir, f"run_{run+1}")
        os.makedirs(run_dir, exist_ok=True)

        # Generate plots for this run
        from visualization.plot_comparison import plot_trajectory_comparison, plot_metrics_comparison
        from visualization.plot_validation import plot_validation_environment
        from visualization.unified_bar_chart import create_paper_style_bar_chart

        # Validation environment plot
        fig_env = plot_validation_environment(
            obstacle_map, wind_field, start, goal, resolution=1.0,
            save_path=os.path.join(run_dir, "validation_environment.png")
        )
        plt.close(fig_env)

        # Trajectory comparison
        fig_traj = plot_trajectory_comparison(
            results, obstacle_map, wind_field, start, goal, resolution=1.0,
            save_path=os.path.join(run_dir, "trajectory_comparison.png")
        )
        plt.close(fig_traj)

        # Metrics comparison
        fig_metrics = plot_metrics_comparison(
            results, save_path=os.path.join(run_dir, "metrics_comparison.png")
        )
        plt.close(fig_metrics)

        # Unified bar chart
        fig_unified = create_paper_style_bar_chart(
            results, save_path=os.path.join(run_dir, "unified_bar_chart.png")
        )
        plt.close(fig_unified)

    # Compute statistics across runs
    print("\nComputing statistics across runs...")
    from evaluation.statistics import compare_methods_statistically, rank_methods_by_metric
    stats_results = compare_methods_statistically(all_results)

    # Save statistical results
    stats_file = os.path.join(output_dir, "statistical_results.txt")
    with open(stats_file, 'w') as f:
        f.write("Validation Experiment Statistical Results\n")
        f.write("=" * 50 + "\n\n")

        methods = ['PINN', 'A*', 'Kino-RRT*']
        metric_names = ['path_length', 'flight_time', 'energy_index', 'smoothness_index', 'minimum_safety_margin', 'planning_time']

        for method in methods:
            f.write(f"{method}:\n")
            f.write("-" * 30 + "\n")
            for metric in metric_names:
                if metric in stats_results[method]:
                    stats = stats_results[method][metric]
                    if stats['n_samples'] > 0:
                        f.write(f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                               f"[{stats['ci_95_low']:.4f}, {stats['ci_95_high']:.4f}] "
                               f"(n={stats['n_samples']})\n")
                    else:
                        f.write(f"  {metric}: No successful runs\n")
                else:
                    f.write(f"  {metric}: Not available\n")
            f.write("\n")

    # Generate summary plots across all runs
    print("Generating summary plots...")
    # Use the last run's results for visualization (or could average)
    last_results = all_results[-1] if all_results else {}

    if last_results:
        # Summary trajectory comparison
        fig_summary_traj = plot_trajectory_comparison(
            last_results, obstacle_map, wind_field, start, goal, resolution=1.0,
            save_path=os.path.join(output_dir, "summary_trajectory_comparison.png")
        )
        plt.close(fig_summary_traj)

        # Summary metrics comparison
        fig_summary_metrics = plot_metrics_comparison(
            last_results, save_path=os.path.join(output_dir, "summary_metrics_comparison.png")
        )
        plt.close(fig_summary_metrics)

        # Summary unified bar chart
        fig_summary_unified = create_paper_style_bar_chart(
            last_results, save_path=os.path.join(output_dir, "summary_unified_bar_chart.png")
        )
        plt.close(fig_summary_unified)

    print(f"\nValidation experiments complete! Results saved to {output_dir}")
    return {
        'all_results': all_results,
        'statistics': stats_results,
        'obstacle_map': obstacle_map,
        'wind_field': wind_field,
        'start': start,
        'goal': goal
    }

def quick_validation_test():
    """
    Run a quick validation test for development/testing purposes.
    """
    print("Running quick validation test...")

    # Create small test environment
    obstacle_map = create_denser_obstacle_env(width=30, height=30)
    Wx, Wy = create_wind_field(obstacle_map, wind_pattern="constant")
    wind_field = (Wx, Wy)

    start = (2.0, 2.0, 0.0, 0.0)
    goal = (28.0, 28.0, 0.0, 0.0)
    model_path = "./models/trained_pinn_model.pth"

    # Run single comparison
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'evaluation'))
    from benchmark import run_comparison

    results = run_comparison(
        start=start,
        goal=goal,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        model_path=model_path,
        resolution=1.0,
        dt=0.1
    )

    # Print results
    print("\nQuick Validation Test Results:")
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
            print(f"{method}: Failed to find path")
        print()

if __name__ == "__main__":
    # Run quick validation test by default
    quick_validation_test()

    # Uncomment to run full validation experiments
    # run_validation_experiments(num_runs=3, output_dir="./validation_results")