import time
import threading
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import style
import pandas as pd
import os
from datetime import datetime


style.use('fivethirtyeight')


class LiveMetricsPlotter:
    """
    Live metrics plotting during training.
    Updates plots in real-time as training progresses.
    """

    def __init__(self, csv_path, update_interval=1000, figsize=(12, 8)):
        """
        Initialize live metrics plotter.

        Args:
            csv_path: Path to training log CSV
            update_interval: Update interval in milliseconds
            figsize: Figure size
        """
        self.csv_path = csv_path
        self.update_interval = update_interval
        self.figsize = figsize
        self.running = False
        self.thread = None

        # Create figure and subplots
        self.fig, self.axes = plt.subplots(2, 3, figsize=figsize)
        self.fig.suptitle('Live PINN Training Metrics')

        # Initialize lines for each loss component
        self.lines = {}
        loss_names = ['total_loss', 'physics_loss', 'boundary_loss',
                     'obstacle_loss', 'smoothness_loss', 'energy_loss']
        titles = ['Total Loss', 'Physics Loss', 'Boundary Loss',
                 'Obstacle Loss', 'Smoothness Loss', 'Energy Loss']

        for i, (loss_name, title) in enumerate(zip(loss_names, titles)):
            row = i // 3
            col = i % 3
            ax = self.axes[row, col]
            line, = ax.plot([], [], 'b-', linewidth=2)
            ax.set_title(title)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.grid(True)
            self.lines[loss_name] = (line, ax)

        plt.tight_layout()

    def _update_plot(self, frame):
        """Update function for animation."""
        try:
            # Read the CSV file
            if not os.path.exists(self.csv_path):
                return self.lines.values()

            df = pd.read_csv(self.csv_path)
            if len(df) < 2:
                return self.lines.values()

            # Update each line
            epochs = df['epoch'].values
            for loss_name, (line, ax) in self.lines.items():
                if loss_name in df.columns:
                    losses = df[loss_name].values
                    line.set_data(epochs, losses)
                    ax.relim()
                    ax.autoscale_view()
                    # Use log scale for better visualization
                    ax.set_yscale('log')

        except Exception as e:
            print(f"Error updating plot: {e}")

        # Return all lines for blitting
        return [line for line, _ in self.lines.values()]

    def start(self):
        """Start live plotting in a separate thread."""
        if self.running:
            return

        self.running = True
        self.ani = animation.FuncAnimation(
            self.fig, self._update_plot,
            interval=self.update_interval,
            blit=True,
            cache_frame_data=False
        )
        plt.show()

    def stop(self):
        """Stop live plotting."""
        self.running = False
        if hasattr(self, 'ani'):
            self.ani.event_source.stop()


def live_plot_from_csv(csv_path, update_interval=1000):
    """
    Simple function to start live plotting from CSV.

    Args:
        csv_path: Path to training log CSV
        update_interval: Update interval in milliseconds
    """
    plotter = LiveMetricsPlotter(csv_path, update_interval)
    plotter.start()


if __name__ == "__main__":
    # Example usage
    import sys
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "./logs/training_log.csv"
    live_plot_from_csv(csv_path)