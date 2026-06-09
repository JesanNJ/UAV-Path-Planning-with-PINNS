import numpy as np
import time
import os
import sys
import argparse
from typing import List, Tuple, Optional, Dict

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def main():
    """
    Main experiment runner that executes the complete UAV trajectory planning comparison.
    """
    parser = argparse.ArgumentParser(description='Run UAV trajectory planning experiments')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['quick', 'validation', 'full', 'figures_only'],
                       help='Experiment mode to run')
    parser.add_argument('--num_runs', type=int, default=3,
                       help='Number of runs for statistical experiments')
    parser.add_argument('--output_dir', type=str, default='./experiment_results',
                       help='Directory to save results')
    parser.add_argument('--model_path', type=str, default='./models/trained_pinn_model.pth',
                       help='Path to trained PINN model')
    parser.add_argument('--width', type=int, default=100,
                       help='Environment width')
    parser.add_argument('--height', type=int, default=100,
                       help='Environment height')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("UAV Trajectory Planning Experiment Suite")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Number of Runs: {args.num_runs}")
    print(f"Model Path: {args.model_path}")
    print(f"Environment Size: {args.width} x {args.height}")
    print("=" * 60)

    start_time = time.time()

    if args.mode == 'quick':
        run_quick_experiment(args)
    elif args.mode == 'validation':
        run_validation_experiments(args)
    elif args.mode == 'full':
        run_full_experiment_suite(args)
    elif args.mode == 'figures_only':
        generate_figures_only(args)

    total_time = time.time() - start_time
    print("=" * 60)
    print(f"All experiments completed in {total_time:.2f} seconds")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 60)

def run_quick_experiment(args):
    """Run a quick experiment for testing and development."""
    print("Running quick experiment...")

    # Import required modules
    from evaluation.benchmark import run_comparison
    from visualization.plot_comparison import plot_trajectory_comparison, plot_metrics_comparison
    from visualization.plot_validation import plot_validation_environment
    from visualization.unified_bar_chart import create_paper_style_bar_chart
    from visualization.generate_paper_figures import create_sample_environment

    # Create sample environment
    obstacle_map, wind_field = create_sample_environment()

    # Define start and goal
    start = (10.0, 10.0, 0.0, 0.0)
    goal = (90.0, 90.0, 0.0, 0.0)

    # Run comparison
    print("Running trajectory planning comparison...")
    results = run_comparison(
        start=start,
        goal=goal,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        model_path=args.model_path,
        resolution=1.0,
        dt=0.1
    )

    # Save results
    results_file = os.path.join(args.output_dir, "quick_experiment_results.npz")
    # Note: In practice, we would save the actual results data

    # Generate plots
    print("Generating plots...")

    # Validation environment
    fig_env = plot_validation_environment(
        obstacle_map, wind_field, start, goal, resolution=1.0,
        save_path=os.path.join(args.output_dir, "validation_environment.png")
    )
    import matplotlib.pyplot as plt
    plt.close(fig_env)

    # Trajectory comparison
    fig_traj = plot_trajectory_comparison(
        results, obstacle_map, wind_field, start, goal, resolution=1.0,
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

    # Print summary
    print_results_summary(results)

def run_validation_experiments(args):
    """Run validation experiments in denser obstacle environment."""
    print("Running validation experiments...")

    # Import validation environment module
    sys.path.append(os.path.join(os.path.dirname(__file__)))
    from validation_environment import run_validation_experiments as run_val_exp

    # Run validation experiments
    val_results = run_val_exp(
        num_runs=args.num_runs,
        output_dir=os.path.join(args.output_dir, "validation")
    )

    print("Validation experiments completed.")

def run_full_experiment_suite(args):
    """Run the complete experiment suite."""
    print("Running full experiment suite...")

    # Run quick experiment first
    print("\n1. Running quick experiment...")
    run_quick_experiment(args)

    # Run validation experiments
    print("\n2. Running validation experiments...")
    run_validation_experiments(args)

    # Generate paper figures
    print("\n3. Generating paper-style figures...")
    generate_figures_only(args)

    print("\nFull experiment suite completed!")

def generate_figures_only(args):
    """Generate paper-style figures only."""
    print("Generating paper-style figures only...")

    # Import required modules
    from visualization.generate_paper_figures import generate_all_paper_figures
    from visualization.generate_paper_figures import create_sample_environment

    # Create sample environment
    obstacle_map, wind_field = create_sample_environment()

    # Define start and goal
    start = (10.0, 10.0, 0.0, 0.0)
    goal = (90.0, 90.0, 0.0, 0.0)

    # Generate all paper figures
    generate_all_paper_figures(
        start=start,
        goal=goal,
        obstacle_map=obstacle_map,
        wind_field=wind_field,
        model_path=args.model_path,
        output_dir=os.path.join(args.output_dir, "paper_figures"),
        resolution=1.0,
        dt=0.1
    )

    print("Paper-style figures generated.")

def print_results_summary(results: Dict[str, Dict]):
    """Print a summary of the experiment results."""
    print("\nExperiment Results Summary:")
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

if __name__ == "__main__":
    main()