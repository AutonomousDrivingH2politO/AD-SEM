"""Synthetic LiDAR geometry shared by the unit and ROS integration tests."""

import numpy as np


def cylinder(x=5.0, y=0.0, radius=0.225, bottom=0.32, top=0.92, arc=110.0, layers=7):
    """Generate a noisy partial view of a cylinder's side."""
    angles, z = np.meshgrid(
        np.deg2rad(np.linspace(180.0 - arc / 2.0, 180.0 + arc / 2.0, 19)),
        np.linspace(bottom, top, layers),
    )
    points = np.column_stack((x + radius * np.cos(angles.ravel()),
                              y + radius * np.sin(angles.ravel()), z.ravel()))
    return points + np.random.default_rng(42).normal(0.0, 0.003, points.shape)
