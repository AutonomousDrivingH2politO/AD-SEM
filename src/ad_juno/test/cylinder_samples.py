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


EMX_ORIGIN = np.array([0.0, 0.0, 1.20])


def emx_rays(azimuth_offset=0.0):
    """Generate an EMX scan pattern with the CARLA profile's seven-degree down tilt."""
    azimuth, elevation = np.meshgrid(
        np.deg2rad(np.arange(-60.0, 60.0, 0.08) + azimuth_offset),
        np.deg2rad(np.linspace(-12.0, 8.0, 192)),
    )
    cos, sin = np.cos(np.deg2rad(7.0)), np.sin(np.deg2rad(7.0))
    x = np.cos(elevation) * np.cos(azimuth)
    y = np.cos(elevation) * np.sin(azimuth)
    z = np.sin(elevation)
    return np.column_stack(((cos * x + sin * z).ravel(), y.ravel(), (cos * z - sin * x).ravel()))


def emx_pin_cloud(distance, lateral=0.0, *, noise=0.05, seed=2):
    """Raycast a 45 cm diameter, 110 cm pin with noise along the laser's range."""
    rays = emx_rays()
    planar = rays[:, :2]
    squared_planar_speed = (planar ** 2).sum(axis=1)
    radius = 0.225
    center = np.array([distance, lateral])
    projection = planar @ center
    discriminant = projection ** 2 - squared_planar_speed * (center @ center - radius ** 2)
    side = (projection - np.sqrt(np.maximum(discriminant, 0.0))) / squared_planar_speed
    height = EMX_ORIGIN[2] + side * rays[:, 2]
    side = np.where((discriminant >= 0.0) & (side > 0.0)
                    & (height >= 0.0) & (height <= 1.10), side, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        top = (1.10 - EMX_ORIGIN[2]) / rays[:, 2]
        top_offsets = top[:, None] * planar - center
    top = np.where((top > 0.0) & ((top_offsets ** 2).sum(axis=1) <= radius ** 2), top, np.inf)
    ranges = np.minimum(side, top)
    hits = np.isfinite(ranges)
    lengths = ranges[hits] + np.random.default_rng(seed).normal(0.0, noise, hits.sum())
    return EMX_ORIGIN + lengths[:, None] * rays[hits]


def emx_cone_cloud():
    """Raycast a short tapered cone with 2.5 cm range noise."""
    origin = np.array([0.19, -0.11, 1.21])
    center = np.array([7.0, -2.05])
    radius, height, tip_radius = 0.125, 0.45, 0.018
    rays = emx_rays(azimuth_offset=0.027)
    planar = rays[:, :2]
    offset = origin[:2] - center
    slope = (tip_radius - radius) / height
    ray_radius = slope * rays[:, 2]
    origin_radius = radius + slope * origin[2]
    a = (planar ** 2).sum(axis=1) - ray_radius ** 2
    b = planar @ offset - origin_radius * ray_radius
    c = offset @ offset - origin_radius ** 2
    discriminant = b ** 2 - a * c
    ranges = (-b - np.sqrt(np.maximum(discriminant, 0.0))) / a
    z = origin[2] + ranges * rays[:, 2]
    hits = (discriminant >= 0.0) & (ranges > 0.0) & (z >= 0.0) & (z <= height)
    lengths = ranges[hits] + np.random.default_rng(62).normal(0.0, 0.025, hits.sum())
    return (origin + lengths[:, None] * rays[hits]).astype(np.float32), origin[:2]
