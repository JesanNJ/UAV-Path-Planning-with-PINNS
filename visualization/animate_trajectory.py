import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import List, Tuple, Optional
import os

def create_trajectory_gif(trajectory: List[Tuple[float, float, float, float]],
                         obstacle_map: np.ndarray,
                         wind_field: Tuple[np.ndarray, np.ndarray],
                         method_name: str,
                         resolution: float = 1.0,
                         dt: float = 0.1,
                         save_path: Optional[str] = None,
                         fps: int = 10) -> Optional[str]:
    """
    Create an animated GIF of UAV trajectory.

    Args:
        trajectory: List of (x, y, vx, vy) states
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        method_name: Name of the planning method
        resolution: Grid resolution in meters
        dt: Time step between states
        save_path: Path to save the GIF (if None, returns HTML animation string)
        fps: Frames per second for the animation

    Returns:
        Path to saved GIF file or HTML animation string
    """
    if len(trajectory) == 0:
        print("Empty trajectory, cannot create animation")
        return None

    # Set up the figure and axis
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # Plot obstacle map
    obstacle_extent = [0, obstacle_map.shape[1] * resolution,
                      0, obstacle_map.shape[0] * resolution]
    ax.imshow(obstacle_map.T, origin='lower', extent=obstacle_extent,
              cmap='gray', alpha=0.7)

    # Initialize UAV representation (triangle)
    uav_triangle, = ax.plot([], [], 'ro', markersize=8)
    trajectory_line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.7)
    goal_point, = ax.plot([], [], 'gs', markersize=12)

    # Set goal point (last position in trajectory)
    goal_x = trajectory[-1][0]
    goal_y = trajectory[-1][1]
    goal_point.set_data([goal_x], [goal_y])

    # Set axis limits
    ax.set_xlim(0, obstacle_map.shape[1] * resolution)
    ax.set_ylim(0, obstacle_map.shape[0] * resolution)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title(f'UAV Trajectory Animation - {method_name}')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # Initialize data storage
    xdata, ydata = [], []

    def init():
        uav_triangle.set_data([], [])
        trajectory_line.set_data([], [])
        return uav_triangle, trajectory_line

    def animate(frame):
        # Current state
        state = trajectory[frame]
        x, y = state[0], state[1]

        # Add current point to trajectory
        xdata.append(x)
        ydata.append(y)

        # Update UAV position
        uav_triangle.set_data([x], [y])

        # Update trajectory line
        trajectory_line.set_data(xdata, ydata)

        return uav_triangle, trajectory_line

    # Create animation
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                  frames=len(trajectory), interval=1000/fps,
                                  blit=True, repeat=False)

    # Save or return animation
    if save_path:
        # Save as GIF
        anim.save(save_path, writer='pillow', fps=fps)
        print(f"Animation saved to {save_path}")
        plt.close(fig)
        return save_path
    else:
        # Return HTML representation for display in notebooks
        plt.close(fig)
        return anim.to_jshtml()

def create_comparison_gif(pinn_trajectory: List[Tuple[float, float, float, float]],
                         astar_trajectory: List[Tuple[float, float, float, float]],
                         kino_rrt_trajectory: List[Tuple[float, float, float, float]],
                         obstacle_map: np.ndarray,
                         wind_field: Tuple[np.ndarray, np.ndarray],
                         resolution: float = 1.0,
                         dt: float = 0.1,
                         save_path: Optional[str] = None,
                         fps: int = 10) -> Optional[str]:
    """
    Create a comparison animated GIF showing all three methods.

    Args:
        pinn_trajectory: PINN trajectory states
        astar_trajectory: A* trajectory states
        kino_rrt_trajectory: Kino-RRT* trajectory states
        obstacle_map: 2D boolean array where True indicates obstacle
        wind_field: Tuple (Wx, Wy) of wind components
        resolution: Grid resolution in meters
        dt: Time step between states
        save_path: Path to save the GIF (if None, returns HTML animation string)
        fps: Frames per second for the animation

    Returns:
        Path to saved GIF file or HTML animation string
    """
    # Set up the figure and axis
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Plot obstacle map
    obstacle_extent = [0, obstacle_map.shape[1] * resolution,
                      0, obstacle_map.shape[0] * resolution]
    ax.imshow(obstacle_map.T, origin='lower', extent=obstacle_extent,
              cmap='gray', alpha=0.7)

    # Initialize representations for each method
    methods = ['PINN', 'A*', 'Kino-RRT*']
    colors = ['blue', 'red', 'green']
    uav_points = []
    trajectory_lines = []
    xdata_lists = []
    ydata_lists = []

    for i, (method, color) in enumerate(zip(methods, colors)):
        point, = ax.plot([], [], 'o', color=color, markersize=8, label=method)
        line, = ax.plot([], [], '-', color=color, linewidth=2, alpha=0.7)
        uav_points.append(point)
        trajectory_lines.append(line)
        xdata_lists.append([])
        ydata_lists.append([])

    # Initialize goal point (assuming all methods share same goal)
    goal_point, = ax.plot([], [], 'ks', markersize=12, label='Goal')

    # Set goal point (use PINN trajectory goal if available, otherwise first available)
    goal_x, goal_y = 0, 0
    if pinn_trajectory and len(pinn_trajectory) > 0:
        goal_x, goal_y = pinn_trajectory[-1][0], pinn_trajectory[-1][1]
    elif astar_trajectory and len(astar_trajectory) > 0:
        goal_x, goal_y = astar_trajectory[-1][0], astar_trajectory[-1][1]
    elif kino_rrt_trajectory and len(kino_rrt_trajectory) > 0:
        goal_x, goal_y = kino_rrt_trajectory[-1][0], kino_rrt_trajectory[-1][1]

    goal_point.set_data([goal_x], [goal_y])

    # Set axis limits
    ax.set_xlim(0, obstacle_map.shape[1] * resolution)
    ax.set_ylim(0, obstacle_map.shape[0] * resolution)
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.set_title('UAV Trajectory Comparison Animation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    def init():
        for point, line in zip(uav_points, trajectory_lines):
            point.set_data([], [])
            line.set_data([], [])
        return uav_points + trajectory_lines

    def animate(frame):
        # Update each method
        trajectories = [pinn_trajectory, astar_trajectory, kino_rrt_trajectory]

        for i, (traj, xdata, ydata, point, line) in enumerate(zip(trajectories,
                                                                 xdata_lists,
                                                                 ydata_lists,
                                                                 uav_points,
                                                                 trajectory_lines)):
            if frame < len(traj):
                state = traj[frame]
                x, y = state[0], state[1]

                # Add current point to trajectory
                xdata.append(x)
                ydata.append(y)

                # Update UAV position
                point.set_data([x], [y])

                # Update trajectory line
                line.set_data(xdata, ydata)
            else:
                # If trajectory is shorter, keep last point
                if len(traj) > 0:
                    state = traj[-1]
                    x, y = state[0], state[1]
                    point.set_data([x], [y])
                    line.set_data(xdata_lists[i], ydata_lists[i])

        return uav_points + trajectory_lines

    # Determine total frames (max trajectory length)
    max_frames = max(
        len(pinn_trajectory) if pinn_trajectory else 0,
        len(astar_trajectory) if astar_trajectory else 0,
        len(kino_rrt_trajectory) if kino_rrt_trajectory else 0
    )

    # Create animation
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                  frames=max_frames, interval=1000/fps,
                                  blit=True, repeat=False)

    # Save or return animation
    if save_path:
        # Save as GIF
        anim.save(save_path, writer='pillow', fps=fps)
        print(f"Comparison animation saved to {save_path}")
        plt.close(fig)
        return save_path
    else:
        # Return HTML representation for display in notebooks
        plt.close(fig)
        return anim.to_jshtml()

if __name__ == "__main__":
    # Example usage
    print("Trajectory animation module")
    print("This module creates animated GIFs of UAV trajectories")