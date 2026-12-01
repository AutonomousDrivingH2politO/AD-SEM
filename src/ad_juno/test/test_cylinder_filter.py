"""Exercise partial-cylinder geometry without importing ROS."""

import numpy as np
import pytest
from cylinder_samples import cylinder

from ad_juno.cylinder_filter import CylinderFilter


def test_finds_two_partial_cylinders_and_prunes_vehicle():
    """Keep side hits for both obstacles and exclude vehicle returns."""
    targets = np.vstack((cylinder(), cylinder(x=8.0, y=2.0)))
    vehicle = cylinder(x=1.5)
    stray = [[5.0, 0.0, 0.6], [np.nan, 0.0, 0.5]]
    cloud = np.vstack((targets, vehicle, stray))
    np.testing.assert_array_equal(CylinderFilter().hits(cloud), np.arange(len(targets)))


def test_prunes_ground_hits_close_to_a_cylinder():
    """Exclude the low row even when it could join the detected cylinder."""
    points = cylinder(bottom=0.04, top=0.75, layers=8)
    expected = np.flatnonzero(points[:, 2] > 0.08)
    np.testing.assert_array_equal(CylinderFilter().hits(points), expected)


def test_rejects_a_cylinder_above_the_maximum_height():
    """Reject the tall cluster but accept its lower surface alone."""
    # Keep layers 0.10 m apart so the tall surface stays in one cluster.
    tall = cylinder(bottom=0.25, top=1.75, layers=16)
    within_height = tall[tall[:, 2] < 1.20]
    geometry = CylinderFilter()
    np.testing.assert_array_equal(geometry.hits(within_height), np.arange(len(within_height)))
    assert geometry.hits(tall).size == 0


def test_rejects_a_matching_cylinder_beyond_maximum_range():
    """Keep the nearer cylinder and exclude the identical distant surface."""
    near = cylinder(x=14.5)
    far = near + [2.0, 0.0, 0.0]
    hits = CylinderFilter().hits(np.vstack((near, far)))
    np.testing.assert_array_equal(hits, np.arange(len(near)))


def test_finds_cylinder_near_the_target_radius():
    """Treat 0.45 m as the diameter; accept a 0.24 m radius."""
    points = cylinder(radius=0.24)
    np.testing.assert_array_equal(CylinderFilter().hits(points), np.arange(len(points)))


def test_finds_cylinder_across_separated_lidar_rings():
    """Keep side hits even when adjacent vertical beams are over 0.20 m apart."""
    distance, radius, sensor_height = 10.0, 0.225, 1.45
    azimuth = np.deg2rad(0.2 * np.arange(-15, 16))
    elevation = np.deg2rad(-25.0 + 1.33 * np.arange(32))
    discriminant = radius**2 - (distance * np.sin(azimuth))**2
    intersects = discriminant >= 0.0
    azimuth = azimuth[intersects]
    # The nearer solution is the first intersection in the horizontal plane.
    ranges = distance * np.cos(azimuth) - np.sqrt(discriminant[intersects])
    x, y = ranges * np.cos(azimuth), ranges * np.sin(azimuth)
    z = sensor_height + np.tan(elevation)[:, None] * ranges
    rings, beams = np.nonzero((0.0 <= z) & (z <= 1.10))
    points = np.column_stack((x[beams], y[beams], z[rings, beams]))
    assert len(points) == 65
    np.testing.assert_array_equal(CylinderFilter().hits(points), np.arange(len(points)))


@pytest.mark.parametrize("points", [
    cylinder(radius=0.45),
    cylinder(top=0.85, bottom=0.78),
    cylinder(arc=36.0),
    np.random.default_rng(2).uniform([3.0, -3.0, 0.15], [12.0, 3.0, 1.0], size=(30, 3)),
])
def test_rejects_nonmatching_surfaces(points):
    """Reject the wrong radius, height, arc, and isolated noise."""
    assert CylinderFilter().hits(points).size == 0


def test_rejects_a_wall():
    """Reject a noisy short wall that is small enough to reach the circle fit."""
    y, z = np.meshgrid(np.linspace(-0.4, 0.4, 18), np.linspace(0.15, 1.1, 13))
    wall = np.column_stack((np.full(y.size, 4.0), y.ravel(), z.ravel()))
    wall += np.random.default_rng(8).normal(0.0, 0.012, wall.shape)
    assert CylinderFilter().hits(wall).size == 0


def test_rejects_a_box_corner():
    """Reject the two visible faces of a square box at a 45-degree angle."""
    face_extent = 0.60 / np.sqrt(2)
    y, z = np.meshgrid(np.linspace(-face_extent, face_extent, 37), np.linspace(0.15, 1.05, 10))
    corner = np.column_stack((4.0 + np.abs(y.ravel()), y.ravel(), z.ravel()))
    assert CylinderFilter().hits(corner).size == 0
