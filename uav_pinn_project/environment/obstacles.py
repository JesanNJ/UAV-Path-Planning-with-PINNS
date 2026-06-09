import numpy as np
import torch

class Obstacles:
    def __init__(self, obstacle_list):
        """
        Initialize obstacles.
        obstacle_list: list of dictionaries with keys 'center' and 'radius'
        Example: [{'center': [x, y], 'radius': r}, ...]
        """
        self.obstacles = obstacle_list
        self.num_obstacles = len(obstacle_list)

        # Convert to numpy arrays for easier computation
        self.centers = np.array([obs['center'] for obs in obstacle_list])
        self.radii = np.array([obs['radius'] for obs in obstacle_list])

    def signed_distance(self, point):
        """
        Compute signed distance from point to the nearest obstacle.
        Negative if inside obstacle, positive if outside.
        point: [x, y] or array of shape (..., 2)
        Returns: signed distance (scalar or array of same shape as point[:-1])
        """
        point = np.asarray(point)
        # Ensure point is at least 2D
        if point.ndim == 1:
            point = point[None, :]  # shape (1, 2)

        # Compute distances to each obstacle center
        # point: (n_points, 2), self.centers: (n_obstacles, 2)
        # We want distances of shape (n_points, n_obstacles)
        distances = np.linalg.norm(point[:, None, :] - self.centers[None, :, :], axis=2)

        # Subtract radii to get signed distance (negative inside)
        signed_dists = distances - self.radii[None, :]

        # Minimum signed distance (most negative is the closest obstacle interior)
        min_signed_dist = np.min(signed_dists, axis=1)

        # If input was 1D, return scalar
        if min_signed_dist.shape[0] == 1 and point.shape[0] == 1:
            return min_signed_dist[0]
        return min_signed_dist

    def collision_check(self, point, safety_margin=0.0):
        """
        Check if point is in collision with any obstacle (considering safety margin).
        point: [x, y] or array of shape (..., 2)
        safety_margin: additional margin to consider for safety (positive means more conservative)
        Returns: boolean (True if in collision or within safety margin)
        """
        signed_dist = self.signed_distance(point)
        return signed_dist <= safety_margin

    def barrier_function(self, point, epsilon=0.1, alpha=10.0):
        """
        Compute differentiable barrier function for obstacle avoidance.
        phi = 1/(d + epsilon) + softplus(-alpha * d)
        where d is the signed distance (positive outside, negative inside).
        point: [x, y] or array of shape (..., 2)
        Returns: barrier value (scalar or array)
        """
        d = self.signed_distance(point)
        # Avoid division by zero or negative denominator by using absolute value?
        # But note: d can be negative (inside obstacle). We want the barrier to be high when close or inside.
        # The formula uses d (signed distance). We'll compute as given.
        term1 = 1.0 / (d + epsilon)
        # For the softplus term, we use -alpha * d
        term2 = self._softplus(-alpha * d)
        return term1 + term2

    def _softplus(self, x):
        """
        Softplus function: log(1 + exp(x))
        """
        return np.log(1 + np.exp(x))

    def visualize(self, ax, **kwargs):
        """
        Plot obstacles on a given matplotlib axis.
        """
        for i, (center, radius) in enumerate(zip(self.centers, self.radii)):
            circle = plt.Circle(center, radius, **kwargs)
            ax.add_patch(circle)