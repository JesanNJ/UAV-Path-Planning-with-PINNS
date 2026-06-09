import numpy as np
from typing import List, Dict, Tuple, Optional
import scipy.stats as stats

def compute_mean_std(values: List[float]) -> Tuple[float, float]:
    """
    Compute mean and standard deviation of a list of values.

    Args:
        values: List of numerical values

    Returns:
        Tuple of (mean, std)
    """
    if len(values) == 0:
        return 0.0, 0.0
    return np.mean(values), np.std(values)

def compute_confidence_interval(values: List[float], confidence: float = 0.95) -> Tuple[float, float]:
    """
    Compute confidence interval for a list of values.

    Args:
        values: List of numerical values
        confidence: Confidence level (default 0.95)

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if len(values) < 2:
        return 0.0, 0.0
    mean = np.mean(values)
    sem = stats.sem(values)
    h = sem * stats.t.ppf((1 + confidence) / 2., len(values)-1)
    return mean - h, mean + h

def compare_methods_statistically(results_list: List[Dict[str, Dict]]) -> Dict[str, Dict]:
    """
    Compare multiple runs of methods statistically.

    Args:
        results_list: List of result dictionaries from multiple runs (each from benchmark.py)

    Returns:
        Dictionary containing statistical comparison for each method and metric
    """
    # Extract metrics for each method across runs
    methods = ['PINN', 'A*', 'Kino-RRT*']
    metric_names = ['path_length', 'flight_time', 'energy_index', 'smoothness_index', 'minimum_safety_margin', 'planning_time']

    # Initialize storage
    method_metrics = {method: {metric: [] for metric in metric_names} for method in methods}

    # Collect values from each run
    for results in results_list:
        for method in methods:
            if results.get(method) and results[method].get('trajectory') is not None:
                metrics = results[method].get('metrics', {})
                for metric in metric_names:
                    if metric in metrics:
                        method_metrics[method][metric].append(metrics[metric])

    # Compute statistics
    stats_results = {}
    for method in methods:
        stats_results[method] = {}
        for metric in metric_names:
            values = method_metrics[method][metric]
            if len(values) > 0:
                mean, std = compute_mean_std(values)
                ci_low, ci_high = compute_confidence_interval(values)
                stats_results[method][metric] = {
                    'mean': mean,
                    'std': std,
                    'ci_95_low': ci_low,
                    'ci_95_high': ci_high,
                    'n_samples': len(values)
                }
            else:
                stats_results[method][metric] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'ci_95_low': 0.0,
                    'ci_95_high': 0.0,
                    'n_samples': 0
                }

    return stats_results

def perform_t_test(method1_values: List[float], method2_values: List[float]) -> Dict[str, float]:
    """
    Perform independent t-test between two methods.

    Args:
        method1_values: List of values for method 1
        method2_values: List of values for method 2

    Returns:
        Dictionary containing t-statistic and p-value
    """
    if len(method1_values) < 2 or len(method2_values) < 2:
        return {'t_statistic': 0.0, 'p_value': 1.0}

    t_stat, p_value = stats.ttest_ind(method1_values, method2_values, equal_var=False)
    return {
        't_statistic': t_stat,
        'p_value': p_value
    }

def rank_methods_by_metric(stats_results: Dict[str, Dict], metric: str) -> List[Tuple[str, float]]:
    """
    Rank methods by a specific metric (lower is better for most metrics except safety margin).

    Args:
        stats_results: Statistical results from compute_mean_std
        metric: Metric name to rank by

    Returns:
        List of (method, mean_value) sorted by performance (best first)
    """
    method_means = []
    for method, metrics in stats_results.items():
        if metric in metrics and metrics[metric]['n_samples'] > 0:
            mean_val = metrics[metric]['mean']
            # For safety margin, higher is better, so we negate for ranking
            if metric == 'minimum_safety_margin':
                method_means.append((method, -mean_val))  # Negative so higher safety margin ranks better
            else:
                method_means.append((method, mean_val))

    # Sort by the value (ascending for most metrics, but we negated safety margin)
    method_means.sort(key=lambda x: x[1])
    # Convert back safety margin to positive for display
    if metric == 'minimum_safety_margin':
        method_means = [(method, -val) for method, val in method_means]

    return method_means