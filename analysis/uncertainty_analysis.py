"""
Uncertainty Analysis for UAV PINN Project

This module implements uncertainty quantification and robustness analysis for
the UAV PINN path planning system under various perturbations and noise conditions.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
import torch
from scipy import stats
import itertools

# Import project modules
try:
    from pinn_model import UAVPhysicsInformedNN
    from train_pinn import train_model
    from evaluate_pinn import evaluate_model
    from environment import UAVEnvironment
    from planners.astar import AStarPlanner
    from planners.rrt import RRTPlanner
except ImportError:
    # Fallback for when running as script
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    from pinn_model import UAVPhysicsInformedNN
    from train_pinn import train_model
    from evaluate_pinn import evaluate_model
    from environment import UAVEnvironment
    from planners.astar import AStarPlanner
    from planners.rrt import RRTPlanner


class UncertaintyAnalysis:
    """
    Class to perform uncertainty analysis on the UAV PINN model.
    """

    def __init__(self, config: Dict[str, Any], device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the uncertainty analysis.

        Args:
            config: Base configuration dictionary for the experiment.
            device: Device to run computations on.
        """
        self.config = config
        self.device = device
        self.results = {}

    def monte_carlo_trajectory_perturbation(self, model: nn.Module,
                                          num_samples: int = 100,
                                          noise_std: float = 0.1) -> Dict[str, Any]:
        """
        Perform Monte Carlo trajectory perturbation analysis.

        Args:
            model: Trained PINN model.
            num_samples: Number of Monte Carlo samples.
            noise_std: Standard deviation of Gaussian noise added to inputs.

        Returns:
            Dictionary containing uncertainty statistics.
        """
        model.eval()
        trajectory_samples = []

        with torch.no_grad():
            for _ in range(num_samples):
                # Add noise to initial conditions or intermediate waypoints
                # This is a simplified version - in practice, you'd perturb the actual trajectory
                noise = torch.randn_like(model.dummy_input) * noise_std
                perturbed_input = model.dummy_input + noise

                # Get model prediction
                output = model(perturbed_input)
                trajectory_samples.append(output.cpu().numpy())

        trajectory_samples = np.array(trajectory_samples)

        # Calculate statistics
        mean_trajectory = np.mean(trajectory_samples, axis=0)
        std_trajectory = np.std(trajectory_samples, axis=0)
        variance_trajectory = np.var(trajectory_samples, axis=0)

        # Calculate prediction intervals
        ci_lower = np.percentile(trajectory_samples, 2.5, axis=0)
        ci_upper = np.percentile(trajectory_samples, 97.5, axis=0)

        return {
            'mean_trajectory': mean_trajectory,
            'std_trajectory': std_trajectory,
            'variance_trajectory': variance_trajectory,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'trajectory_samples': trajectory_samples,
            'uncertainty_magnitude': np.mean(std_trajectory)
        }

    def wind_perturbation_robustness(self, base_config: Dict[str, Any],
                                   wind_magnitudes: List[float] = [0.0, 0.1, 0.2, 0.5, 1.0, 2.0],
                                   num_trials: int = 10) -> pd.DataFrame:
        """
        Analyze robustness to wind field perturbations.

        Args:
            base_config: Base configuration dictionary.
            wind_magnitudes: List of wind magnitudes to test.
            num_trials: Number of trials per wind magnitude.

        Returns:
            DataFrame containing robustness results.
        """
        results_list = []

        for wind_mag in wind_magnitudes:
            print(f"Testing wind magnitude: {wind_mag}")

            trial_results = []
            for trial in range(num_trials):
                # Create config with perturbed wind
                config = base_config.copy()
                config['wind_strength'] = wind_mag
                config['seed'] = base_config.get('seed', 42) + trial * 1000

                try:
                    # Train model with perturbed wind
                    model, train_history = train_model(config, device=self.device)

                    # Evaluate model
                    metrics = evaluate_model(model, config, device=self.device)

                    trial_results.append({
                        'success_rate': metrics.get('success_rate', 0.0),
                        'avg_path_length': metrics.get('avg_path_length', float('inf')),
                        'avg_energy': metrics.get('avg_energy', float('inf')),
                        'collision_rate': metrics.get('collision_rate', 1.0)
                    })

                except Exception as e:
                    print(f"Error in wind trial {trial}: {e}")
                    trial_results.append({
                        'success_rate': 0.0,
                        'avg_path_length': float('inf'),
                        'avg_energy': float('inf'),
                        'collision_rate': 1.0
                    })

            # Aggregate results
            if trial_results:
                success_rates = [r['success_rate'] for r in trial_results if r['success_rate'] != float('inf')]
                path_lengths = [r['avg_path_length'] for r in trial_results if r['avg_path_length'] != float('inf')]
                energies = [r['avg_energy'] for r in trial_results if r['avg_energy'] != float('inf')]
                collision_rates = [r['collision_rate'] for r in trial_results]

                result_entry = {
                    'wind_magnitude': wind_mag,
                    'mean_success_rate': np.mean(success_rates) if success_rates else 0.0,
                    'std_success_rate': np.std(success_rates) if len(success_rates) > 1 else 0.0,
                    'mean_path_length': np.mean(path_lengths) if path_lengths else float('inf'),
                    'std_path_length': np.std(path_lengths) if len(path_lengths) > 1 else 0.0,
                    'mean_energy': np.mean(energies) if energies else float('inf'),
                    'std_energy': np.std(energies) if len(energies) > 1 else 0.0,
                    'mean_collision_rate': np.mean(collision_rates),
                    'std_collision_rate': np.std(collision_rates) if len(collision_rates) > 1 else 0.0,
                    'num_successful_trials': len([r for r in trial_results if r['success_rate'] > 0])
                }
                results_list.append(result_entry)

        df = pd.DataFrame(results_list)
        self.results['wind_perturbation'] = df
        return df

    def obstacle_perturbation_robustness(self, base_config: Dict[str, Any],
                                       obstacle_perturbations: List[float] = [0.0, 0.05, 0.1, 0.2, 0.5],
                                       num_trials: int = 10) -> pd.DataFrame:
        """
        Analyze robustness to obstacle position perturbations.

        Args:
            base_config: Base configuration dictionary.
            obstacle_perturbations: List of obstacle perturbation magnitudes.
            num_trials: Number of trials per perturbation level.

        Returns:
            DataFrame containing robustness results.
        """
        results_list = []

        for perturb_mag in obstacle_perturbations:
            print(f"Testing obstacle perturbation magnitude: {perturb_mag}")

            trial_results = []
            for trial in range(num_trials):
                # Create config with perturbed obstacles
                config = base_config.copy()
                config['obstacle_perturbation'] = perturb_mag
                config['seed'] = base_config.get('seed', 42) + trial * 1000

                try:
                    # Train model with perturbed obstacles
                    model, train_history = train_model(config, device=self.device)

                    # Evaluate model
                    metrics = evaluate_model(model, config, device=self.device)

                    trial_results.append({
                        'success_rate': metrics.get('success_rate', 0.0),
                        'avg_path_length': metrics.get('avg_path_length', float('inf')),
                        'avg_energy': metrics.get('avg_energy', float('inf')),
                        'collision_rate': metrics.get('collision_rate', 1.0)
                    })

                except Exception as e:
                    print(f"Error in obstacle trial {trial}: {e}")
                    trial_results.append({
                        'success_rate': 0.0,
                        'avg_path_length': float('inf'),
                        'avg_energy': float('inf'),
                        'collision_rate': 1.0
                    })

            # Aggregate results
            if trial_results:
                success_rates = [r['success_rate'] for r in trial_results if r['success_rate'] != float('inf')]
                path_lengths = [r['avg_path_length'] for r in trial_results if r['avg_path_length'] != float('inf')]
                energies = [r['avg_energy'] for r in trial_results if r['avg_energy'] != float('inf')]
                collision_rates = [r['collision_rate'] for r in trial_results]

                result_entry = {
                    'obstacle_perturbation': perturb_mag,
                    'mean_success_rate': np.mean(success_rates) if success_rates else 0.0,
                    'std_success_rate': np.std(success_rates) if len(success_rates) > 1 else 0.0,
                    'mean_path_length': np.mean(path_lengths) if path_lengths else float('inf'),
                    'std_path_length': np.std(path_lengths) if len(path_lengths) > 1 else 0.0,
                    'mean_energy': np.mean(energies) if energies else float('inf'),
                    'std_energy': np.std(energies) if len(energies) > 1 else 0.0,
                    'mean_collision_rate': np.mean(collision_rates),
                    'std_collision_rate': np.std(collision_rates) if len(collision_rates) > 1 else 0.0,
                    'num_successful_trials': len([r for r in trial_results if r['success_rate'] > 0])
                }
                results_list.append(result_entry)

        df = pd.DataFrame(results_list)
        self.results['obstacle_perturbation'] = df
        return df

    def gaussian_noise_experiments(self, base_config: Dict[str, Any],
                                 noise_levels: List[float] = [0.0, 0.01, 0.05, 0.1, 0.2],
                                 num_trials: int = 10) -> pd.DataFrame:
        """
        Analyze robustness to Gaussian input noise.

        Args:
            base_config: Base configuration dictionary.
            noise_levels: List of noise standard deviations to test.
            num_trials: Number of trials per noise level.

        Returns:
            DataFrame containing noise robustness results.
        """
        results_list = []

        for noise_std in noise_levels:
            print(f"Testing noise level: {noise_std}")

            trial_results = []
            for trial in range(num_trials):
                # Create config with noise injection
                config = base_config.copy()
                config['input_noise_std'] = noise_std
                config['seed'] = base_config.get('seed', 42) + trial * 1000

                try:
                    # Train model with noise injection
                    model, train_history = train_model(config, device=self.device)

                    # Evaluate model
                    metrics = evaluate_model(model, config, device=self.device)

                    trial_results.append({
                        'success_rate': metrics.get('success_rate', 0.0),
                        'avg_path_length': metrics.get('avg_path_length', float('inf')),
                        'avg_energy': metrics.get('avg_energy', float('inf')),
                        'physics_loss': train_history.get('physics_loss', [0.0])[-1] if train_history.get('physics_loss') else 0.0
                    })

                except Exception as e:
                    print(f"Error in noise trial {trial}: {e}")
                    trial_results.append({
                        'success_rate': 0.0,
                        'avg_path_length': float('inf'),
                        'avg_energy': float('inf'),
                        'physics_loss': 0.0
                    })

            # Aggregate results
            if trial_results:
                success_rates = [r['success_rate'] for r in trial_results if r['success_rate'] != float('inf')]
                path_lengths = [r['avg_path_length'] for r in trial_results if r['avg_path_length'] != float('inf')]
                energies = [r['avg_energy'] for r in trial_results if r['avg_energy'] != float('inf')]
                physics_losses = [r['physics_loss'] for r in trial_results]

                result_entry = {
                    'noise_std': noise_std,
                    'mean_success_rate': np.mean(success_rates) if success_rates else 0.0,
                    'std_success_rate': np.std(success_rates) if len(success_rates) > 1 else 0.0,
                    'mean_path_length': np.mean(path_lengths) if path_lengths else float('inf'),
                    'std_path_length': np.std(path_lengths) if len(path_lengths) > 1 else 0.0,
                    'mean_energy': np.mean(energies) if energies else float('inf'),
                    'std_energy': np.std(energies) if len(energies) > 1 else 0.0,
                    'mean_physics_loss': np.mean(physics_losses),
                    'std_physics_loss': np.std(physics_losses) if len(physics_losses) > 1 else 0.0
                }
                results_list.append(result_entry)

        df = pd.DataFrame(results_list)
        self.results['gaussian_noise'] = df
        return df

    def save_results(self, save_dir: str):
        """
        Save uncertainty analysis results to CSV files.

        Args:
            save_dir: Directory to save results.
        """
        os.makedirs(save_dir, exist_ok=True)

        for analysis_type, df in self.results.items():
            df.to_csv(os.path.join(save_dir, f'uncertainty_{analysis_type}.csv'), index=False)

        # Create summary table
        summary_data = []
        for analysis_type, df in self.results.items():
            if len(df) > 0:
                # Find the point of maximum performance degradation
                if 'mean_success_rate' in df.columns:
                    max_degradation_idx = df['mean_success_rate'].idxmin()
                    worst_row = df.loc[max_degradation_idx]

                    summary_data.append({
                        'analysis_type': analysis_type,
                        'worst_parameter_value': worst_row.iloc[0],  # First column is the parameter
                        'worst_success_rate': worst_row['mean_success_rate'],
                        'success_rate_drop': df['mean_success_rate'].iloc[0] - worst_row['mean_success_rate'],
                        'robustness_score': 1.0 - (df['mean_success_rate'].iloc[0] - worst_row['mean_success_rate']) / df['mean_success_rate'].iloc[0] if df['mean_success_rate'].iloc[0] > 0 else 0.0
                    })

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(os.path.join(save_dir, 'uncertainty_summary.csv'), index=False)

        print(f"Uncertainty analysis results saved to {save_dir}")

    def plot_uncertainty_results(self, save_dir: str):
        """
        Generate plots for uncertainty analysis results.

        Args:
            save_dir: Directory to save plots.
        """
        os.makedirs(save_dir, exist_ok=True)

        # Set style for publication-quality plots
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")

        for analysis_type, df in self.results.items():
            if len(df) == 0:
                continue

            # Determine parameter column name (first column)
            param_col = df.columns[0]

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f'Uncertainty Analysis: {analysis_type.replace("_", " ").title()}', fontsize=16)

            # Success rate with error bars
            ax1 = axes[0, 0]
            if param_col in df.columns and 'mean_success_rate' in df.columns:
                ax1.errorbar(df[param_col], df['mean_success_rate'],
                           yerr=df['std_success_rate'], fmt='o-', linewidth=2, markersize=8, capsize=5)
                ax1.set_xlabel(param_col.replace('_', ' ').title())
                ax1.set_ylabel('Success Rate')
                ax1.grid(True, alpha=0.3)

            # Path length with error bars
            ax2 = axes[0, 1]
            if param_col in df.columns and 'mean_path_length' in df.columns:
                # Filter out infinite values for plotting
                finite_mask = df['mean_path_length'] != float('inf')
                if finite_mask.any():
                    ax2.errorbar(df.loc[finite_mask, param_col], df.loc[finite_mask, 'mean_path_length'],
                               yerr=df.loc[finite_mask, 'std_path_length'], fmt='s-', linewidth=2, markersize=8,
                               capsize=5, color='orange')
                    ax2.set_xlabel(param_col.replace('_', ' ').title())
                    ax2.set_ylabel('Avg Path Length (m)')
                    ax2.grid(True, alpha=0.3)

            # Energy with error bars
            ax3 = axes[1, 0]
            if param_col in df.columns and 'mean_energy' in df.columns:
                # Filter out infinite values for plotting
                finite_mask = df['mean_energy'] != float('inf')
                if finite_mask.any():
                    ax3.errorbar(df.loc[finite_mask, param_col], df.loc[finite_mask, 'mean_energy'],
                               yerr=df.loc[finite_mask, 'std_energy'], fmt='^-', linewidth=2, markersize=8,
                               capsize=5, color='green')
                    ax3.set_xlabel(param_col.replace('_', ' ').title())
                    ax3.set_ylabel('Avg Energy (J)')
                    ax3.grid(True, alpha=0.3)

            # Collision rate with error bars
            ax4 = axes[1, 1]
            if param_col in df.columns and 'mean_collision_rate' in df.columns:
                ax4.errorbar(df[param_col], df['mean_collision_rate'],
                           yerr=df['std_collision_rate'], fmt='d-', linewidth=2, markersize=8,
                           capsize=5, color='red')
                ax4.set_xlabel(param_col.replace('_', ' ').title())
                ax4.set_ylabel('Collision Rate')
                ax4.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'uncertainty_{analysis_type}.png'), dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(save_dir, f'uncertainty_{analysis_type}.pdf'), bbox_inches='tight')
            plt.close()

        # Create combined robustness plot
        self.plot_combined_robustness(save_dir)

    def plot_combined_robustness(self, save_dir: str):
        """
        Create a combined robustness plot showing all uncertainty analyses.

        Args:
            save_dir: Directory to save the plot.
        """
        plt.figure(figsize=(14, 10))

        colors = plt.cm.Set1(np.linspace(0, 1, len(self.results)))

        for idx, (analysis_type, df) in enumerate(self.results.items()):
            if len(df) == 0:
                continue

            param_col = df.columns[0]

            # Filter out invalid success rates
            valid_mask = (df['mean_success_rate'] != float('inf')) & (df['mean_success_rate'] >= 0)
            if not valid_mask.any():
                continue

            plt.plot(df.loc[valid_mask, param_col], df.loc[valid_mask, 'mean_success_rate'],
                   'o-', linewidth=2, markersize=6, label=analysis_type.replace('_', ' ').title(),
                   color=colors[idx])

        plt.xlabel('Perturbation Magnitude')
        plt.ylabel('Success Rate')
        plt.title('Robustness Comparison Across Uncertainty Sources')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'combined_robustness.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, 'combined_robustness.pdf'), bbox_inches='tight')
        plt.close()

    def generate_latex_table(self, save_path: str):
        """
        Generate LaTeX table for uncertainty analysis results.

        Args:
            save_path: Path to save the LaTeX table.
        """
        latex_str = "\\begin{table}[htbp]\n"
        latex_str += "\\centering\n"
        latex_str += "\\caption{Uncertainty Analysis Results}\n"
        latex_str += "\\label{tab:uncertainty}\n"
        latex_str += "\\begin{tabular}{lccccc}\n"
        latex_str += "\\toprule\n"
        latex_str += "Uncertainty Source & Parameter Range & Success Rate ($\downarrow$) & Path Length ($\uparrow$) & Collision Rate ($\uparrow$) \\\\\n"
        latex_str += "\\midrule\n"

        for analysis_type, df in self.results.items():
            if len(df) > 0:
                # Get baseline (first row, usually no perturbation)
                baseline_success = df['mean_success_rate'].iloc[0] if len(df) > 0 else 0.0
                baseline_path = df['mean_path_length'].iloc[0] if len(df) > 0 else float('inf')
                baseline_collision = df['mean_collision_rate'].iloc[0] if len(df) > 0 else 1.0

                # Get worst case (last row usually)
                worst_success = df['mean_success_rate'].iloc[-1] if len(df) > 0 else 0.0
                worst_path = df['mean_path_length'].iloc[-1] if len(df) > 0 else float('inf')
                worst_collision = df['mean_collision_rate'].iloc[-1] if len(df) > 0 else 1.0

                param_name = df.columns[0].replace('_', ' ').title()
                param_range = f"{df.iloc[0, 0]} - {df.iloc[-1, 0]}"

                latex_str += f"{analysis_type.replace('_', ' ').title()} & "
                latex_str += f"{param_range} & "
                latex_str += f"{baseline_success:.3f} $\\rightarrow$ {worst_success:.3f} & "
                latex_str += f"{baseline_path:.2f} $\\rightarrow$ {worst_path:.2f} & "
                latex_str += f"{baseline_collision:.3f} $\\rightarrow$ {worst_collision:.3f} \\\\\n"

        latex_str += "\\bottomrule\n"
        latex_str += "\\end{tabular}\n"
        latex_str += "\\end{table}\n"

        with open(save_path, 'w') as f:
            f.write(latex_str)

        print(f"LaTeX table saved to {save_path}")


def main():
    """
    Main function to run uncertainty analysis.
    """
    # Base configuration (should match the one used in training)
    config = {
        'use_physics_loss': True,
        'use_obstacle_loss': True,
        'use_smoothness_loss': True,
        'use_curriculum': True,
        'use_wind_field': True,
        'siren_depth': 4,
        'hidden_dim': 128,
        'learning_rate': 1e-3,
        'batch_size': 1024,
        'num_epochs': 1000,
        'obstacle_penalty': 10.0,
        'physics_weight': 1.0,
        'smoothness_weight': 0.1,
        'wind_strength': 0.2,  # Default wind strength
        'obstacle_density': 0.1,
        'grid_size': (50, 50, 30),
        'safety_margin': 2.0,
        # Add other necessary config parameters
    }

    # Initialize uncertainty analysis
    uncertainty_analysis = UncertaintyAnalysis(config)

    # Run different uncertainty analyses
    print("Running wind perturbation analysis...")
    wind_results = uncertainty_analysis.wind_perturbation_robustness(
        config,
        wind_magnitudes=[0.0, 0.1, 0.2, 0.5, 1.0, 2.0],
        num_trials=5
    )

    print("Running obstacle perturbation analysis...")
    obstacle_results = uncertainty_analysis.obstacle_perturbation_robustness(
        config,
        obstacle_perturbations=[0.0, 0.05, 0.1, 0.2, 0.5],
        num_trials=5
    )

    print("Running Gaussian noise experiments...")
    noise_results = uncertainty_analysis.gaussian_noise_experiments(
        config,
        noise_levels=[0.0, 0.01, 0.05, 0.1, 0.2],
        num_trials=5
    )

    # Save results
    uncertainty_analysis.save_results('results/uncertainty_analysis')

    # Generate plots
    uncertainty_analysis.plot_uncertainty_results('results/uncertainty_analysis/plots')

    # Generate LaTeX table
    uncertainty_analysis.generate_latex_table('results/uncertainty_analysis/uncertainty_table.tex')

    print("Uncertainty analysis completed!")


if __name__ == "__main__":
    main()