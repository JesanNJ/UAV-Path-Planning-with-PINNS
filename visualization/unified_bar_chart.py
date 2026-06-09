import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional, Dict
from evaluation.metrics import normalize_metrics

def create_unified_bar_chart(results: Dict[str, Dict],
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a unified bar chart comparing all methods using normalized metrics.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    # Extract metrics for methods that have valid trajectories
    methods = []
    metrics_list = []

    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            methods.append(method)
            metrics_list.append(data['metrics'])

    if not methods:
        # Create empty plot if no valid results
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.text(0.5, 0.5, 'No valid trajectories to compare',
               ha='center', va='center', transform=ax.transAxes)
        return fig

    # Normalize metrics
    normalized_metrics = normalize_metrics(metrics_list)

    # Define metrics to include in the chart
    metric_names = ['path_length', 'flight_time', 'energy_index', 'smoothness_index', 'minimum_safety_margin']
    metric_labels = ['Path Length', 'Flight Time', 'Energy Index', 'Smoothness Index', 'Safety Margin']

    # Set up the bar chart
    x = np.arange(len(metric_names))  # the label locations
    width = 0.8 / len(methods)  # width of each bar
    multiplier = 0

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot bars for each method
    for i, method in enumerate(methods):
        values = []
        for metric in metric_names:
            if i < len(normalized_metrics) and metric in normalized_metrics[i]:
                values.append(normalized_metrics[i][metric])
            else:
                values.append(0.0)

        offset = width * i
        bars = ax.bar(x + offset, values, width, label=method)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.2f}', ha='center', va='bottom', fontsize=9)

    # Customize the chart
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Normalized Score (0=Best, 1=Worst)', fontsize=12)
    ax.set_title('Unified Method Comparison: Normalized Metrics', fontsize=14, pad=20)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(metric_labels, rotation=15)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Unified bar chart saved to {save_path}")

    return fig

def create_paper_style_bar_chart(results: Dict[str, Dict],
                                save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a paper-style bar chart with publication-quality formatting.

    Args:
        results: Dictionary containing trajectories and metrics for each method
        save_path: Path to save the figure (if None, figure is not saved)

    Returns:
        Matplotlib figure object
    """
    # Extract metrics for methods that have valid trajectories
    methods = []
    metrics_list = []

    for method, data in results.items():
        if data['trajectory'] is not None and data['metrics'] is not None:
            methods.append(method)
            metrics_list.append(data['metrics'])

    if not methods:
        # Create empty plot if no valid results
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.text(0.5, 0.5, 'No valid trajectories to compare',
               ha='center', va='center', transform=ax.transAxes)
        return fig

    # Normalize metrics
    normalized_metrics = normalize_metrics(metrics_list)

    # Define metrics to include in the chart
    metric_names = ['path_length', 'flight_time', 'energy_index', 'smoothness_index', 'minimum_safety_margin']
    metric_labels = ['Path Length', 'Flight Time', 'Energy Index', 'Smoothness Index', 'Safety Margin']

    # Set up the bar chart with paper-style formatting
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 8))

    x = np.arange(len(metric_names))
    width = 0.8 / len(methods)

    # Define colors for methods (using colorblind-friendly palette)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # Plot bars for each method
    for i, method in enumerate(methods):
        values = []
        for metric in metric_names:
            if i < len(normalized_metrics) and metric in normalized_metrics[i]:
                values.append(normalized_metrics[i][metric])
            else:
                values.append(0.0)

        offset = width * i - width * (len(methods) - 1) / 2  # Center bars
        bars = ax.bar(x + offset, values, width, label=method,
                     color=colors[i % len(colors)], alpha=0.8, edgecolor='black', linewidth=0.5)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if height > 0.01:  # Only label non-zero values
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Customize the chart for paper style
    ax.set_xlabel('Evaluation Metrics', fontsize=14, fontweight='bold')
    ax.set_ylabel('Normalized Performance Score\n(0 = Best, 1 = Worst)', fontsize=14, fontweight='bold')
    ax.set_title('Comparative Performance of UAV Trajectory Planning Methods',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=12, fontweight='bold')
    ax.legend(title='Planning Methods', title_fontsize=12, fontsize=11,
              loc='upper right', frameon=True, fancybox=True, shadow=True)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)

    # Add a subtle border
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Paper-style bar chart saved to {save_path}")

    return fig