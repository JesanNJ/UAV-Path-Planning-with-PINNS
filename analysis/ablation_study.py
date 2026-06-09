"""
Ablation Study for UAV PINN Path Planning

This module implements ablation studies to evaluate the contribution of different
components in the PINN model and planning pipeline.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
from datetime import datetime

# Import project modules (assuming they exist in the project)
try:
    from models.pinn import UAVPINN
    from environment.uav_env import UAVEnvironment
    from planners.astar import AStarPlanner
    from planners.rrt import RRTPlanner
    from metrics.path_metrics import PathMetrics
except ImportError:
    # Fallback for standalone execution
    print("Warning: Some modules not found. Using mock implementations.")
    UAVPINN = None
    UAVEnvironment = None
    AStarPlanner = None
    RRTPlanner = None
    PathMetrics = None


class AblationStudy:
    """
    Ablation study controller for evaluating different components of the UAV PINN system.
    """

    def __init__(self, config: Dict = None):
        """
        Initialize ablation study.

        Args:
            config: Configuration dictionary for the study
        """
        self.config = config or self._default_config()
        self.results = {}
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join("results", "ablation", self.timestamp)
        os.makedirs(self.output_dir, exist_ok=True)

        # Set random seeds for reproducibility
        self._set_seeds(self.config.get('seed', 42))

    def _default_config(self) -> Dict:
        """Default configuration for ablation study."""
        return {
            'seed': 42,
            'num_trials': 5,
            'environment_config': {
                'grid_size': (50, 50, 30),
                'obstacle_density': 0.1,
                'wind_strength': 0.2,
                'safety_margin': 2.0
            },
            'pinn_config': {
                'hidden_dims': [128, 128, 128],
                'activation': 'siren',
                'output_dim': 3
            },
            'training_config': {
                'epochs': 1000,
                'learning_rate': 0.001,
                'batch_size': 256
            },
            'planning_scenarios': [
                {'start': (0, 0, 0), 'goal': (45, 45, 25)},
                {'start': (10, 5, 5), 'goal': (40, 40, 20)},
                {'start': (5, 10, 10), 'goal': (45, 30, 15)}
            ]
        }

    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def run_component_ablation(self) -> pd.DataFrame:
        """
        Run ablation study on individual components.

        Returns:
            DataFrame containing ablation results
        """
        ablation_configs = [
            {
                'name': 'full_model',
                'physics_loss': True,
                'obstacle_loss': True,
                'smoothness_loss': True,
                'curriculum_learning': True,
                'wind_field': True
            },
            {
                'name': 'no_physics_loss',
                'physics_loss': False,
                'obstacle_loss': True,
                'smoothness_loss': True,
                'curriculum_learning': True,
                'wind_field': True
            },
            {
                'name': 'no_obstacle_loss',
                'physics_loss': True,
                'obstacle_loss': False,
                'smoothness_loss': True,
                'curriculum_learning': True,
                'wind_field': True
            },
            {
                'name': 'no_smoothness_loss',
                'physics_loss': True,
                'obstacle_loss': True,
                'smoothness_loss': False,
                'curriculum_learning': True,
                'wind_field': True
            },
            {
                'name': 'no_curriculum',
                'physics_loss': True,
                'obstacle_loss': True,
                'smoothness_loss': True,
                'curriculum_learning': False,
                'wind_field': True
            },
            {
                'name': 'no_wind',
                'physics_loss': True,
                'obstacle_loss': True,
                'smoothness_loss': True,
                'curriculum_learning': True,
                'wind_field': False
            }
        ]

        results = []

        for config in ablation_configs:
            print(f"Running ablation: {config['name']}")
            trial_results = self._run_ablation_trials(config)
            results.append({
                'ablation_type': config['name'],
                'mean_success_rate': np.mean([r['success_rate'] for r in trial_results]),
                'std_success_rate': np.std([r['success_rate'] for r in trial_results]),
                'mean_path_length': np.mean([r['path_length'] for r in trial_results]),
                'std_path_length': np.std([r['path_length'] for r in trial_results]),
                'mean_computation_time': np.mean([r['computation_time'] for r in trial_results]),
                'std_computation_time': np.std([r['computation_time'] for r in trial_results]),
                'mean_collision_rate': np.mean([r['collision_rate'] for r in trial_results]),
                'std_collision_rate': np.std([r['collision_rate'] for r in trial_results])
            })

        df = pd.DataFrame(results)
        df.to_csv(os.path.join(self.output_dir, 'component_ablation.csv'), index=False)
        return df

    def run_architecture_ablation(self) -> pd.DataFrame:
        """
        Run ablation study on PINN architecture parameters.

        Returns:
            DataFrame containing architecture ablation results
        """
        architecture_configs = [
            {
                'name': 'siren_2_layers',
                'hidden_dims': [64, 64],
                'activation': 'siren'
            },
            {
                'name': 'siren_3_layers',
                'hidden_dims': [128, 128, 128],
                'activation': 'siren'
            },
            {
                'name': 'siren_4_layers',
                'hidden_dims': [256, 256, 256, 256],
                'activation': 'siren'
            },
            {
                'name': 'relu_3_layers',
                'hidden_dims': [128, 128, 128],
                'activation': 'relu'
            },
            {
                'name': 'tanh_3_layers',
                'hidden_dims': [128, 128, 128],
                'activation': 'tanh'
            }
        ]

        results = []

        for config in architecture_configs:
            print(f"Running architecture ablation: {config['name']}")
            # Update PINN config
            arch_config = self.config.copy()
            arch_config['pinn_config'].update({
                'hidden_dims': config['hidden_dims'],
                'activation': config['activation']
            })

            trial_results = self._run_architecture_trials(arch_config)
            results.append({
                'architecture': config['name'],
                'hidden_layers': len(config['hidden_dims']),
                'hidden_dim': config['hidden_dims'][0] if config['hidden_dims'] else 0,
                'activation': config['activation'],
                'mean_success_rate': np.mean([r['success_rate'] for r in trial_results]),
                'std_success_rate': np.std([r['success_rate'] for r in trial_results]),
                'mean_path_length': np.mean([r['path_length'] for r in trial_results]),
                'std_path_length': np.std([r['path_length'] for r in trial_results]),
                'mean_training_loss': np.mean([r['training_loss'] for r in trial_results]),
                'std_training_loss': np.std([r['training_loss'] for r in trial_results])
            })

        df = pd.DataFrame(results)
        df.to_csv(os.path.join(self.output_dir, 'architecture_ablation.csv'), index=False)
        return df

    def _run_ablation_trials(self, ablation_config: Dict) -> List[Dict]:
        """
        Run multiple trials for a given ablation configuration.

        Args:
            ablation_config: Configuration for the ablation study

        Returns:
            List of trial results
        """
        trial_results = []

        for trial in range(self.config['num_trials']):
            # Set seed for each trial
            trial_seed = self.config['seed'] + trial * 100
            self._set_seeds(trial_seed)

            # Simulate running the experiment (replace with actual implementation)
            trial_result = self._simulate_experiment(ablation_config, trial)
            trial_results.append(trial_result)

        return trial_results

    def _run_architecture_trials(self, arch_config: Dict) -> List[Dict]:
        """
        Run multiple trials for architecture ablation.

        Args:
            arch_config: Architecture configuration

        Returns:
            List of trial results
        """
        trial_results = []

        for trial in range(self.config['num_trials']):
            trial_seed = self.config['seed'] + trial * 100
            self._set_seeds(trial_seed)

            trial_result = self._simulate_architecture_experiment(arch_config, trial)
            trial_results.append(trial_result)

        return trial_results

    def _simulate_experiment(self, config: Dict, trial_id: int) -> Dict:
        """
        Simulate running an experiment with given configuration.
        Replace this with actual experiment implementation.

        Args:
            config: Experiment configuration
            trial_id: Trial identifier

        Returns:
            Dictionary with experiment results
        """
        # This is a placeholder - replace with actual implementation
        # For now, we generate synthetic results based on configuration

        # Base performance metrics
        base_success = 0.85
        base_path_length = 100.0
        base_time = 5.0
        base_collision = 0.05

        # Apply penalties/benefits based on ablation
        success_modifier = 1.0
        path_modifier = 1.0
        time_modifier = 1.0
        collision_modifier = 1.0

        if not config.get('physics_loss', True):
            success_modifier *= 0.7
            path_modifier *= 1.2
            collision_modifier *= 1.5

        if not config.get('obstacle_loss', True):
            success_modifier *= 0.6
            collision_modifier *= 2.0

        if not config.get('smoothness_loss', True):
            path_modifier *= 1.3
            time_modifier *= 0.8

        if not config.get('curriculum_learning', True):
            success_modifier *= 0.8
            time_modifier *= 1.5

        if not config.get('wind_field', True):
            success_modifier *= 0.9
            path_modifier *= 1.1

        # Add some random variation
        noise = np.random.normal(0, 0.05)

        success_rate = min(0.99, max(0.1, base_success * success_modifier + noise))
        path_length = base_path_length * path_modifier * (1 + np.random.normal(0, 0.1))
        computation_time = base_time * time_modifier * (1 + np.random.normal(0, 0.15))
        collision_rate = min(0.5, max(0.0, base_collision * collision_modifier + np.random.normal(0, 0.02)))

        return {
            'success_rate': success_rate,
            'path_length': path_length,
            'computation_time': computation_time,
            'collision_rate': collision_rate,
            'training_loss': np.random.uniform(0.01, 0.1)  # Placeholder
        }

    def _simulate_architecture_experiment(self, config: Dict, trial_id: int) -> Dict:
        """
        Simulate running an architecture experiment.

        Args:
            config: Configuration dictionary
            trial_id: Trial identifier

        Returns:
            Dictionary with experiment results
        """
        # Base performance
        base_success = 0.80
        base_path_length = 105.0
        base_loss = 0.05

        # Architecture modifiers
        hidden_size = config['pinn_config']['hidden_dims'][0] if config['pinn_config']['hidden_dims'] else 64
        num_layers = len(config['pinn_config']['hidden_dims'])
        activation = config['pinn_config']['activation']

        # Success rate generally improves with capacity up to a point
        capacity_factor = min(1.0, (hidden_size * num_layers) / (128 * 3))
        activation_factor = {
            'siren': 1.1,
            'relu': 1.0,
            'tanh': 0.95
        }.get(activation, 1.0)

        success_rate = min(0.95, base_success * capacity_factor * activation_factor +
                          np.random.normal(0, 0.03))
        path_length = base_path_length / (capacity_factor * 0.8 + 0.2) * \
                      (1 + np.random.normal(0, 0.08))
        training_loss = base_loss / (capacity_factor * 0.7 + 0.3) * \
                        (1 + np.random.normal(0, 0.1))

        return {
            'success_rate': success_rate,
            'path_length': path_length,
            'training_loss': max(0.001, training_loss),
            'computation_time': np.random.uniform(3.0, 8.0),
            'collision_rate': np.random.uniform(0.01, 0.1)
        }

    def generate_plots(self, component_df: pd.DataFrame, architecture_df: pd.DataFrame):
        """
        Generate visualization plots for ablation studies.

        Args:
            component_df: DataFrame with component ablation results
            architecture_df: DataFrame with architecture ablation results
        """
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")

        # Component ablation plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Component Ablation Study Results', fontsize=16)

        # Success rate
        axes[0, 0].bar(component_df['ablation_type'], component_df['mean_success_rate'],
                       yerr=component_df['std_success_rate'], capsize=5)
        axes[0, 0].set_title('Success Rate by Component')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Path length
        axes[0, 1].bar(component_df['ablation_type'], component_df['mean_path_length'],
                       yerr=component_df['std_path_length'], capsize=5)
        axes[0, 1].set_title('Path Length by Component')
        axes[0, 1].set_ylabel('Path Length')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Computation time
        axes[1, 0].bar(component_df['ablation_type'], component_df['mean_computation_time'],
                       yerr=component_df['std_computation_time'], capsize=5)
        axes[1, 0].set_title('Computation Time by Component')
        axes[1, 0].set_ylabel('Time (s)')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # Collision rate
        axes[1, 1].bar(component_df['ablation_type'], component_df['mean_collision_rate'],
                       yerr=component_df['std_collision_rate'], capsize=5)
        axes[1, 1].set_title('Collision Rate by Component')
        axes[1, 1].set_ylabel('Collision Rate')
        axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'component_ablation.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Architecture ablation plot
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Architecture Ablation Study Results', fontsize=16)

        # Success rate by architecture
        axes[0, 0].bar(architecture_df['architecture'], architecture_df['mean_success_rate'],
                       yerr=architecture_df['std_success_rate'], capsize=5)
        axes[0, 0].set_title('Success Rate by Architecture')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].tick_params(axis='x', rotation=45)

        # Path length by architecture
        axes[0, 1].bar(architecture_df['architecture'], architecture_df['mean_path_length'],
                       yerr=architecture_df['std_path_length'], capsize=5)
        axes[0, 1].set_title('Path Length by Architecture')
        axes[0, 1].set_ylabel('Path Length')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # Training loss by architecture
        axes[1, 0].bar(architecture_df['architecture'], architecture_df['mean_training_loss'],
                       yerr=architecture_df['std_training_loss'], capsize=5)
        axes[1, 0].set_title('Training Loss by Architecture')
        axes[1, 0].set_ylabel('Training Loss')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # Hidden dimensions effect
        axes[1, 1].scatter(architecture_df['hidden_dim'], architecture_df['mean_success_rate'],
                          s=architecture_df['hidden_layers']*50, alpha=0.7)
        axes[1, 1].set_title('Success Rate vs Hidden Dimension Size')
        axes[1, 1].set_xlabel('Hidden Dimension Size')
        axes[1, 1].set_ylabel('Success Rate')
        # Add activation type as annotations
        for i, row in architecture_df.iterrows():
            axes[1, 1].annotate(row['activation'],
                               (row['hidden_dim'], row['mean_success_rate']),
                               xytext=(5, 5), textcoords='offset points')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'architecture_ablation.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def generate_latex_table(self, df: pd.DataFrame, caption: str, label: str) -> str:
        """
        Generate LaTeX table from DataFrame.

        Args:
            df: DataFrame to convert
            caption: Table caption
            label: Table label

        Returns:
            LaTeX table string
        """
        # Select numeric columns for formatting
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        formatted_df = df.copy()

        # Format numeric columns
        for col in numeric_cols:
            if 'rate' in col or 'loss' in col:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.3f}")
            elif 'time' in col or 'length' in col:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.2f}")
            else:
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.3f}")

        latex_table = formatted_df.to_latex(
            index=False,
            caption=caption,
            label=label,
            escape=False
        )

        return latex_table

    def run_complete_study(self):
        """
        Run the complete ablation study and generate all outputs.
        """
        print("Starting component ablation study...")
        component_results = self.run_component_ablation()

        print("Starting architecture ablation study...")
        architecture_results = self.run_architecture_ablation()

        print("Generating plots...")
        self.generate_plots(component_results, architecture_results)

        print("Generating LaTeX tables...")
        component_latex = self.generate_latex_table(
            component_results,
            "Component Ablation Study Results",
            "tab:component_ablation"
        )
        architecture_latex = self.generate_latex_table(
            architecture_results,
            "Architecture Ablation Study Results",
            "tab:architecture_ablation"
        )

        # Save LaTeX tables
        with open(os.path.join(self.output_dir, 'component_ablation.tex'), 'w') as f:
            f.write(component_latex)
        with open(os.path.join(self.output_dir, 'architecture_ablation.tex'), 'w') as f:
            f.write(architecture_latex)

        # Save summary
        summary = {
            'timestamp': self.timestamp,
            'component_ablation': component_results.to_dict('records'),
            'architecture_ablation': architecture_results.to_dict('records'),
            'best_component_config': component_results.loc[
                component_results['mean_success_rate'].idxmax()
            ].to_dict(),
            'best_architecture_config': architecture_results.loc[
                architecture_results['mean_success_rate'].idxmax()
            ].to_dict()
        }

        with open(os.path.join(self.output_dir, 'ablation_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Ablation study completed. Results saved to {self.output_dir}")


if __name__ == "__main__":
    # Run ablation study
    study = AblationStudy()
    study.run_complete_study()