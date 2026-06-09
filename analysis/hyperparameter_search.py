"""
Hyperparameter Search for UAV PINN Path Planning

This module implements automated hyperparameter sweeps for optimizing the PINN model
and planning pipeline using grid search and random search strategies.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import itertools
import random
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


class HyperparameterSearch:
    """
    Hyperparameter search controller for optimizing UAV PINN system.
    """

    def __init__(self, config: Dict = None):
        """
        Initialize hyperparameter search.

        Args:
            config: Configuration dictionary for the search
        """
        self.config = config or self._default_config()
        self.results = []
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join("results", "hyperparameter_search", self.timestamp)
        os.makedirs(self.output_dir, exist_ok=True)

        # Set random seeds for reproducibility
        self._set_seeds(self.config.get('seed', 42))

        # Track best configuration
        self.best_score = float('-inf')
        self.best_config = None
        self.best_result = None

    def _default_config(self) -> Dict:
        """Default configuration for hyperparameter search."""
        return {
            'seed': 42,
            'num_trials_per_config': 3,
            'search_strategy': 'random',  # 'grid' or 'random'
            'max_configs': 50,  # Maximum number of configurations to try (for random search)
            'environment_config': {
                'grid_size': (50, 50, 30),
                'obstacle_density': 0.1,
                'wind_strength': 0.2,
                'safety_margin': 2.0
            },
            'planning_scenarios': [
                {'start': (0, 0, 0), 'goal': (45, 45, 25)},
                {'start': (10, 5, 5), 'goal': (40, 40, 20)},
                {'start': (5, 10, 10), 'goal': (45, 30, 15)}
            ],
            'hyperparameter_ranges': {
                'learning_rate': [0.0001, 0.0005, 0.001, 0.005, 0.01],
                'batch_size': [64, 128, 256, 512],
                'hidden_dims': [
                    [64, 64],
                    [128, 128],
                    [256, 256],
                    [128, 128, 128],
                    [256, 256, 256],
                    [128, 128, 128, 128]
                ],
                'num_layers': [2, 3, 4, 5],
                'obstacle_penalty': [0.5, 1.0, 2.0, 5.0],
                'physics_weight': [0.1, 0.5, 1.0, 2.0, 5.0],
                'activation': ['siren', 'relu', 'tanh']
            }
        }

    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def generate_search_space(self) -> List[Dict]:
        """
        Generate the hyperparameter search space.

        Returns:
            List of hyperparameter configurations
        """
        ranges = self.config['hyperparameter_ranges']

        # Create parameter combinations for grid search
        param_names = list(ranges.keys())
        param_values = list(ranges.values())

        # Generate all combinations (cartesian product)
        combinations = list(itertools.product(*param_values))

        # Convert to list of dictionaries
        configs = []
        for combo in combinations:
            config = dict(zip(param_names, combo))
            configs.append(config)

        return configs

    def sample_random_configs(self, num_samples: int) -> List[Dict]:
        """
        Sample random hyperparameter configurations.

        Args:
            num_samples: Number of configurations to sample

        Returns:
            List of sampled hyperparameter configurations
        """
        ranges = self.config['hyperparameter_ranges']
        configs = []

        for _ in range(num_samples):
            config = {}
            for param_name, param_range in ranges.items():
                config[param_name] = random.choice(param_range)
            configs.append(config)

        return configs

    def evaluate_config(self, config: Dict, trial_id: int) -> Dict:
        """
        Evaluate a single hyperparameter configuration.

        Args:
            config: Hyperparameter configuration to evaluate
            trial_id: Trial identifier

        Returns:
            Dictionary with evaluation results
        """
        # Set seed for this trial
        trial_seed = self.config['seed'] + trial_id * 1000
        self._set_seeds(trial_seed)

        # Simulate running the experiment with this configuration
        # Replace this with actual implementation
        result = self._simulate_training_and_evaluation(config, trial_id)

        return result

    def _simulate_training_and_evaluation(self, config: Dict, trial_id: int) -> Dict:
        """
        Simulate training and evaluation with given hyperparameters.
        Replace this with actual implementation.

        Args:
            config: Hyperparameter configuration
            trial_id: Trial identifier

        Returns:
            Dictionary with evaluation results
        """
        # Extract hyperparameters
        lr = config.get('learning_rate', 0.001)
        batch_size = config.get('batch_size', 256)
        hidden_dims = config.get('hidden_dims', [128, 128, 128])
        num_layers = config.get('num_layers', len(hidden_dims))
        obstacle_penalty = config.get('obstacle_penalty', 1.0)
        physics_weight = config.get('physics_weight', 1.0)
        activation = config.get('activation', 'siren')

        # Base performance
        base_success = 0.75
        base_path_length = 110.0
        base_time = 6.0

        # Learning rate effect (optimal around 0.001)
        lr_optimal = 0.001
        lr_factor = np.exp(-((lr - lr_optimal) ** 2) / (2 * (0.003 ** 2)))

        # Batch size effect (moderate sizes work better)
        batch_optimal = 256
        batch_factor = np.exp(-((batch_size - batch_optimal) ** 2) / (2 * (100 ** 2)))

        # Hidden dimensions effect (capacity helps up to a point)
        total_capacity = np.prod(hidden_dims) if hidden_dims else 1
        capacity_factor = min(1.0, np.log10(total_capacity + 1) / np.log10(128**3 + 1))

        # Number of layers effect (diminishing returns)
        layer_factor = min(1.0, num_layers / 4.0)  # Optimal around 4 layers

        # Obstacle penalty effect (moderate values work best)
        obstacle_optimal = 1.0
        obstacle_factor = np.exp(-((obstacle_penalty - obstacle_optimal) ** 2) / (2 * (1.0 ** 2)))

        # Physics weight effect (moderate values work best)
        physics_optimal = 1.0
        physics_factor = np.exp(-((physics_weight - physics_optimal) ** 2) / (2 * (1.5 ** 2)))

        # Activation effect
        activation_factor = {
            'siren': 1.15,
            'relu': 1.0,
            'tanh': 0.95
        }.get(activation, 1.0)

        # Combine factors
        success_rate = base_success * lr_factor * batch_factor * capacity_factor * \
                      layer_factor * obstacle_factor * physics_factor * activation_factor
        success_rate = min(0.98, max(0.1, success_rate + np.random.normal(0, 0.03)))

        # Path length (inverse relationship with performance)
        path_length = base_path_length / (success_rate / base_success) * \
                     (1 + np.random.normal(0, 0.08))

        # Computation time (increases with capacity and batch size)
        time_factor = (total_capacity / (128**3)) ** 0.3 * (batch_size / 256) ** 0.2
        computation_time = base_time * time_factor * (1 + np.random.normal(0, 0.15))

        # Collision rate (decreases with better performance)
        base_collision = 0.08
        collision_rate = base_collision * (base_success / success_rate) * \
                        (1 + np.random.normal(0, 0.02))
        collision_rate = min(0.5, max(0.0, collision_rate))

        # Training loss (decreases with better hyperparameters)
        base_loss = 0.08
        loss_factor = 1.0 / (lr_factor * batch_factor * capacity_factor *
                          layer_factor * obstacle_factor * physics_factor * activation_factor)
        training_loss = base_loss * loss_factor * (1 + np.random.normal(0, 0.1))
        training_loss = max(0.001, training_loss)

        return {
            'success_rate': success_rate,
            'path_length': path_length,
            'computation_time': computation_time,
            'collision_rate': collision_rate,
            'training_loss': training_loss,
            'hyperparameters': config.copy()
        }

    def run_grid_search(self):
        """
        Run grid search over the hyperparameter space.
        """
        print("Generating grid search space...")
        configs = self.generate_search_space()

        # Limit number of configs if too large
        if len(configs) > self.config['max_configs']:
            print(f"Limiting grid search to {self.config['max_configs']} configurations")
            configs = random.sample(configs, self.config['max_configs'])

        print(f"Evaluating {len(configs)} configurations...")

        for i, config in enumerate(configs):
            print(f"Evaluating configuration {i+1}/{len(configs)}")

            # Run multiple trials for this configuration
            trial_results = []
            for trial in range(self.config['num_trials_per_config']):
                result = self.evaluate_config(config, trial)
                trial_results.append(result)

            # Aggregate results
            aggregated_result = self._aggregate_trial_results(trial_results)
            aggregated_result['hyperparameters'] = config
            aggregated_result['config_id'] = i

            self.results.append(aggregated_result)

            # Update best configuration
            score = self._compute_score(aggregated_result)
            if score > self.best_score:
                self.best_score = score
                self.best_config = config
                self.best_result = aggregated_result

    def run_random_search(self):
        """
        Run random search over the hyperparameter space.
        """
        print(f"Running random search with {self.config['max_configs']} configurations...")

        configs = self.sample_random_configs(self.config['max_configs'])

        for i, config in enumerate(configs):
            print(f"Evaluating configuration {i+1}/{len(configs)}")

            # Run multiple trials for this configuration
            trial_results = []
            for trial in range(self.config['num_trials_per_config']):
                result = self.evaluate_config(config, trial)
                trial_results.append(result)

            # Aggregate results
            aggregated_result = self._aggregate_trial_results(trial_results)
            aggregated_result['hyperparameters'] = config
            aggregated_result['config_id'] = i

            self.results.append(aggregated_result)

            # Update best configuration
            score = self._compute_score(aggregated_result)
            if score > self.best_score:
                self.best_score = score
                self.best_config = config
                self.best_result = aggregated_result

    def _aggregate_trial_results(self, trial_results: List[Dict]) -> Dict:
        """
        Aggregate results from multiple trials.

        Args:
            trial_results: List of trial result dictionaries

        Returns:
            Dictionary with aggregated results
        """
        aggregated = {}

        # Numerical metrics to average
        numeric_keys = ['success_rate', 'path_length', 'computation_time',
                       'collision_rate', 'training_loss']

        for key in numeric_keys:
            values = [r[key] for r in trial_results]
            aggregated[f'mean_{key}'] = np.mean(values)
            aggregated[f'std_{key}'] = np.std(values)

        return aggregated

    def _compute_score(self, result: Dict) -> float:
        """
        Compute a composite score for ranking configurations.

        Args:
            result: Aggregated result dictionary

        Returns:
            Composite score (higher is better)
        """
        # Weighted combination of metrics
        success_weight = 0.4
        path_length_weight = -0.3  # Negative because shorter is better
        time_weight = -0.2         # Negative because faster is better
        collision_weight = -0.1    # Negative because lower collision is better

        # Normalize metrics to [0, 1] range for scoring
        success_score = result['mean_success_rate']
        path_length_score = 1.0 - min(result['mean_path_length'] / 200.0, 1.0)  # Assume max 200
        time_score = 1.0 - min(result['mean_computation_time'] / 20.0, 1.0)   # Assume max 20s
        collision_score = 1.0 - result['mean_collision_rate']

        score = (success_weight * success_score +
                path_length_weight * path_length_score +
                time_weight * time_score +
                collision_weight * collision_score)

        return score

    def run_search(self):
        """
        Run the hyperparameter search based on configured strategy.
        """
        if self.config['search_strategy'] == 'grid':
            self.run_grid_search()
        elif self.config['search_strategy'] == 'random':
            self.run_random_search()
        else:
            raise ValueError(f"Unknown search strategy: {self.config['search_strategy']}")

    def save_results(self):
        """
        Save search results to files.
        """
        # Convert results to DataFrame
        results_df = pd.DataFrame([
            {
                'config_id': r['config_id'],
                'mean_success_rate': r['mean_success_rate'],
                'std_success_rate': r['std_success_rate'],
                'mean_path_length': r['mean_path_length'],
                'std_path_length': r['std_path_length'],
                'mean_computation_time': r['mean_computation_time'],
                'std_computation_time': r['std_computation_time'],
                'mean_collision_rate': r['mean_collision_rate'],
                'std_collision_rate': r['std_collision_rate'],
                'mean_training_loss': r['mean_training_loss'],
                'std_training_loss': r['std_training_loss'],
                'score': self._compute_score(r)
            }
            for r in self.results
        ])

        # Add hyperparameter columns
        for i, r in enumerate(self.results):
            for param_name, param_value in r['hyperparameters'].items():
                results_df.loc[i, f'hp_{param_name}'] = str(param_value)

        # Save results
        results_df.to_csv(os.path.join(self.output_dir, 'hyperparameter_results.csv'), index=False)

        # Save best configuration
        best_config_info = {
            'best_hyperparameters': self.best_config,
            'best_score': self.best_score,
            'best_result': self.best_result,
            'timestamp': self.timestamp
        }

        with open(os.path.join(self.output_dir, 'best_configuration.json'), 'w') as f:
            json.dump(best_config_info, f, indent=2)

        # Generate LaTeX table for best configurations
        self._generate_latex_table(results_df.head(10))

    def _generate_latex_table(self, df: pd.DataFrame):
        """
        Generate LaTeX table for top configurations.

        Args:
            df: DataFrame with top configurations
        """
        # Select relevant columns for display
        display_cols = [
            'config_id', 'mean_success_rate', 'mean_path_length',
            'mean_computation_time', 'mean_collision_rate', 'score'
        ]

        # Format numeric columns
        formatted_df = df[display_cols].copy()
        formatted_df['mean_success_rate'] = formatted_df['mean_success_rate'].apply(lambda x: f"{x:.3f}")
        formatted_df['mean_path_length'] = formatted_df['mean_path_length'].apply(lambda x: f"{x:.2f}")
        formatted_df['mean_computation_time'] = formatted_df['mean_computation_time'].apply(lambda x: f"{x:.2f}")
        formatted_df['mean_collision_rate'] = formatted_df['mean_collision_rate'].apply(lambda x: f"{x:.3f}")
        formatted_df['score'] = formatted_df['score'].apply(lambda x: f"{x:.3f}")

        # Rename columns for readability
        formatted_df.columns = [
            'Config ID', 'Success Rate', 'Path Length',
            'Comp Time (s)', 'Collision Rate', 'Score'
        ]

        latex_table = formatted_df.to_latex(
            index=False,
            caption="Top 10 Hyperparameter Configurations",
            label="tab:hyperparameter_top10",
            escape=False
        )

        with open(os.path.join(self.output_dir, 'top10_configurations.tex'), 'w') as f:
            f.write(latex_table)

    def generate_plots(self):
        """
        Generate visualization plots for hyperparameter search results.
        """
        if not self.results:
            print("No results to plot")
            return

        # Convert to DataFrame for easier plotting
        results_df = pd.DataFrame([
            {
                'config_id': r['config_id'],
                'mean_success_rate': r['mean_success_rate'],
                'mean_path_length': r['mean_path_length'],
                'mean_computation_time': r['mean_computation_time'],
                'mean_collision_rate': r['mean_collision_rate'],
                'mean_training_loss': r['mean_training_loss'],
                'score': self._compute_score(r)
            }
            for r in self.results
        ])

        # Add hyperparameter columns
        for i, r in enumerate(self.results):
            for param_name in self.config['hyperparameter_ranges'].keys():
                results_df.loc[i, f'hp_{param_name}'] = str(r['hyperparameters'][param_name])

        plt.style.use('seaborn-v0_8-whitegrid')

        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Hyperparameter Search Results', fontsize=16)

        # Success rate vs learning rate
        if 'hp_learning_rate' in results_df.columns:
            lr_order = sorted(results_df['hp_learning_rate'].unique(), key=lambda x: float(x))
            lr_data = [results_df[results_df['hp_learning_rate'] == lr]['mean_success_rate'].mean()
                      for lr in lr_order]
            axes[0, 0].bar(range(len(lr_order)), lr_data)
            axes[0, 0].set_xticks(range(len(lr_order)))
            axes[0, 0].set_xticklabels([f"{float(lr):.4f}" for lr in lr_order], rotation=45)
            axes[0, 0].set_title('Success Rate vs Learning Rate')
            axes[0, 0].set_ylabel('Success Rate')
            axes[0, 0].set_xlabel('Learning Rate')

        # Success rate vs batch size
        if 'hp_batch_size' in results_df.columns:
            batch_order = sorted(results_df['hp_batch_size'].unique(), key=lambda x: int(x))
            batch_data = [results_df[results_df['hp_batch_size'] == batch]['mean_success_rate'].mean()
                         for batch in batch_order]
            axes[0, 1].bar(range(len(batch_order)), batch_data)
            axes[0, 1].set_xticks(range(len(batch_order)))
            axes[0, 1].set_xticklabels(batch_order, rotation=45)
            axes[0, 1].set_title('Success Rate vs Batch Size')
            axes[0, 1].set_ylabel('Success Rate')
            axes[0, 1].set_xlabel('Batch Size')

        # Success rate vs hidden dimensions
        if 'hp_hidden_dims' in results_df.columns:
            # Extract total capacity for plotting
            def get_capacity(dims_str):
                try:
                    # Parse string representation of list
                    dims = eval(dims_str) if isinstance(dims_str, str) else dims_str
                    return np.prod(dims) if dims else 1
                except:
                    return 1

            capacities = results_df['hp_hidden_dims'].apply(get_capacity)
            success_rates = results_df['mean_success_rate']

            axes[0, 2].scatter(capacities, success_rates, alpha=0.7)
            axes[0, 2].set_title('Success Rate vs Network Capacity')
            axes[0, 2].set_ylabel('Success Rate')
            axes[0, 2].set_xlabel('Total Network Capacity')

        # Score distribution
        axes[1, 0].hist(results_df['score'], bins=20, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Distribution of Configuration Scores')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_xlabel('Score')

        # Success rate vs path length (Pareto front)
        axes[1, 1].scatter(results_df['mean_path_length'], results_df['mean_success_rate'], alpha=0.7)
        axes[1, 1].set_title('Success Rate vs Path Length')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].set_xlabel('Path Length')

        # Collision rate vs computation time
        axes[1, 2].scatter(results_df['mean_computation_time'], results_df['mean_collision_rate'], alpha=0.7)
        axes[1, 2].set_title('Collision Rate vs Computation Time')
        axes[1, 2].set_ylabel('Collision Rate')
        axes[1, 2].set_xlabel('Computation Time (s)')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'hyperparameter_search.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

        # Parameter importance plot
        self._plot_parameter_importance(results_df)

    def _plot_parameter_importance(self, results_df: pd.DataFrame):
        """
        Plot parameter importance based on ANOVA or correlation analysis.

        Args:
            results_df: DataFrame with search results
        """
        # Calculate correlation between each hyperparameter and success rate
        param_names = list(self.config['hyperparameter_ranges'].keys())
        correlations = []

        for param_name in param_names:
            hp_col = f'hp_{param_name}'
            if hp_col in results_df.columns:
                # Convert categorical to numeric codes for correlation
                try:
                    # Try to convert to numeric
                    numeric_vals = pd.to_numeric(results_df[hp_col], errors='coerce')
                    if not numeric_vals.isna().all():
                        corr = np.corrcoef(numeric_vals.fillna(0), results_df['mean_success_rate'])[0, 1]
                    else:
                        # For categorical, use label encoding
                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        encoded = le.fit_transform(results_df[hp_col].astype(str))
                        corr = np.corrcoef(encoded, results_df['mean_success_rate'])[0, 1]
                except:
                    corr = 0.0

                correlations.append(abs(corr))
            else:
                correlations.append(0.0)

        # Plot parameter importance
        plt.figure(figsize=(10, 6))
        bars = plt.bar(param_names, correlations)
        plt.title('Hyperparameter Importance (Absolute Correlation with Success Rate)')
        plt.ylabel('Absolute Correlation')
        plt.xticks(rotation=45, ha='right')

        # Add value labels on bars
        for bar, corr in zip(bars, correlations):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{corr:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'parameter_importance.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    def run_complete_search(self):
        """
        Run the complete hyperparameter search and generate all outputs.
        """
        print("Starting hyperparameter search...")
        self.run_search()

        print("Saving results...")
        self.save_results()

        print("Generating plots...")
        self.generate_plots()

        print(f"Hyperparameter search completed. Results saved to {self.output_dir}")

        # Print best configuration
        print("\nBest Configuration:")
        for param, value in self.best_config.items():
            print(f"  {param}: {value}")
        print(f"  Score: {self.best_score:.4f}")


if __name__ == "__main__":
    # Run hyperparameter search
    search = HyperparameterSearch()
    search.run_complete_search()