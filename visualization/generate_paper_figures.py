import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from typing import List, Tuple, Optional, Dict

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from visualization.plot_comparison import plot_trajectory_comparison, plot_metrics_comparison
from visualization.plot_validation import plot_validation_environment, plot_method_performance_radar
from visualization.unified_bar_chart import create_paper_style_bar_chart
from evaluation.metrics import compute_trajectory_metrics
from evaluation.benchmark import run_comparison
import time

def generate_all_paper_figures(start: Tuple[float, float, float, float],
                              goal: Tuple[float, float, float, float],
                              obstacle_map: np.ndarray,
                              wind_field: Tuple[np.ndarray, np.ndarray],
                              model_path: str,
                              output_dir: str = "./paper_figures",
                              resolution: float = 1.0,
                              dt: float = 0.1) -> None:
    """
    Generate all paper-style figures for the UAV trajectory planning comparison.

    Args:
        start: (x, y, vx, vy) start state
        goal: (x, y, vx, vy) goal state
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        model_path: Path to trained PINN model
        output_dir: Directory to save figures
        resolution: Grid resolution in meters
        dt: Time step
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    print("Generating paper-style figures...")
    print(f"Output directory: {output_dir}")

    # Run comparison to get trajectories and metrics
    print("Running trajectory planning comparison...")
    results = run_comparison(start, goal, obstacle_map, wind_field, model_path, resolution, dt)

    # 1. Plot validation environment
    print("Generating validation environment figure...")
    fig_env = plot_validation_environment(
        obstacle_map, wind_field, start, goal, resolution,
        save_path=os.path.join(output_dir, "01_validation_environment.png")
    )
    plt.close(fig_env)

    # 2. Plot trajectory comparison
    print("Generating trajectory comparison figure...")
    fig_traj = plot_trajectory_comparison(
        results, obstacle_map, wind_field, start, goal, resolution,
        save_path=os.path.join(output_dir, "02_trajectory_comparison.png")
    )
    plt.close(fig_traj)

    # 3. Plot metrics comparison
    print("Generating metrics comparison figure...")
    fig_metrics = plot_metrics_comparison(
        results, save_path=os.path.join(output_dir, "03_metrics_comparison.png")
    )
    plt.close(fig_metrics)

    # 4. Generate individual trajectory evolution plots
    methods = ['PINN', 'A*', 'Kino-RRT*']
    colors = ['blue', 'red', 'green']

    for i, method in enumerate(methods):
        if results.get(method) and results[method].get('trajectory') is not None:
            print(f"Generating {method} trajectory evolution figure...")
            fig_evo = plot_trajectory_evolution(
                results[method]['trajectory'], obstacle_map, wind_field, method, resolution,
                save_path=os.path.join(output_dir, f"04_{method.lower()}_trajectory_evolution.png")
            )
            plt.close(fig_evo)

    # 5. Generate unified bar chart
    print("Generating unified bar chart...")
    fig_unified = create_paper_style_bar_chart(
        results, save_path=os.path.join(output_dir, "05_unified_bar_chart.png")
    )
    plt.close(fig_unified)

    # 6. Generate radar chart
    print("Generating performance radar chart...")
    fig_radar = plot_method_performance_radar(
        results, save_path=os.path.join(output_dir, "06_performance_radar_chart.png")
    )
    plt.close(fig_radar)

    # 7. Generate energy comparison figure (separate)
    print("Generating energy comparison figure...")
    fig_energy, ax = plt.subplots(1, 1, figsize=(10, 6))

    methods_with_data = []
    energy_values = []

    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            methods_with_data.append(method)
            energy_values.append(data['metrics'].get('energy_index', 0))

    if methods_with_data:
        bars = ax.bar(methods_with_data, energy_values,
                     color=['blue', 'red', 'green'][:len(methods_with_data)], alpha=0.8)
        ax.set_ylabel('Energy Index')
        ax.set_title('Energy Consumption Comparison')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, value in zip(bars, energy_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "07_energy_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_energy)

    # 8. Generate smoothness comparison figure
    print("Generating smoothness comparison figure...")
    fig_smooth, ax = plt.subplots(1, 1, figsize=(10, 6))

    smoothness_values = []
    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            smoothness_values.append(data['metrics'].get('smoothness_index', 0))
        else:
            smoothness_values.append(0)

    if methods_with_data:
        bars = ax.bar(methods_with_data, smoothness_values,
                     color=['blue', 'red', 'green'][:len(methods_with_data)], alpha=0.8)
        ax.set_ylabel('Smoothness Index')
        ax.set_title('Trajectory Smoothness Comparison')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, value in zip(bars, smoothness_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "08_smoothness_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_smooth)

    # 9. Generate safety margin comparison figure
    print("Generating safety margin comparison figure...")
    fig_safety, ax = plt.subplots(1, 1, figsize=(10, 6))

    safety_values = []
    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            safety_values.append(data['metrics'].get('minimum_safety_margin', 0))
        else:
            safety_values.append(0)

    if methods_with_data:
        bars = ax.bar(methods_with_data, safety_values,
                     color=['blue', 'red', 'green'][:len(methods_with_data)], alpha=0.8)
        ax.set_ylabel('Minimum Safety Margin (m)')
        ax.set_title('Safety Margin Comparison')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, value in zip(bars, safety_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "09_safety_margin_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close(fig_safety)

    print(f"All paper-style figures generated and saved to {output_dir}")

def create_sample_environment() -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Create a sample environment for testing purposes.

    Returns:
        Tuple of (obstacle_map, wind_field)
    """
    # Create a 100x100 grid
    width, height = 100, 100
    obstacle_map = np.zeros((height, width), dtype=bool)

    # Add some obstacles
    # Vertical wall
    obstacle_map[20:80, 40:42] = True
    # Horizontal wall
    obstacle_map[48:52, 20:80] = True
    # Rectangle obstacle
    obstacle_map[30:40, 70:80] = True
    obstacle_map[60:70, 70:80] = True

    # Create wind field (simple constant wind for example)
    Wx = np.full((height, width), 2.0)  # 2 m/s wind in x direction
    Wy = np.full((height, width), -1.0) # -1 m/s wind in y direction

    return obstacle_map, (Wx, Wy)

if __name__ == "__main__":
    # Create sample environment
    obstacle_map, wind_field = create_sample_environment()

    # Define start and goal states
    start = (10.0, 10.0, 0.0, 0.0)  # (x, y, vx, vy)
    goal = (90.0, 90.0, 0.0, 0.0)   # (x, y, vx, vy)

    # Dummy model path (in practice, this would be a real trained model)
    model_path = "./models/trained_pinn_model.pth"

    # Generate all paper figures
    generate_all_paper_figures(
        start=start,
        goal=goal,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        model_path=model_path,
        output_dir="./paper_figures"
    )

    print("Paper figure generation complete!")