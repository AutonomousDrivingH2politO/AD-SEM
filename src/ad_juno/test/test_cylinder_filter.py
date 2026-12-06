"""Exercise partial-cylinder geometry without importing ROS."""

import numpy as np
import pytest
from cylinder_samples import cylinder, emx_cone_cloud, emx_pin_cloud

from ad_juno import cylinder_filter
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
    points = cylinder(bottom=0.04, top=0.94, layers=10)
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


def test_can_override_beam_spacing_for_a_sparse_cloud():
    """Keep side hits when a non-EMX sensor's adjacent beams are over 0.20 m apart."""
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
    geometry = CylinderFilter(vertical_beam_spacing_degrees=1.33)
    np.testing.assert_array_equal(geometry.hits(points), np.arange(len(points)))


@pytest.mark.parametrize(("distance", "lateral"), [
    (3.0, -0.2), (5.0, 0.35), (8.0, 0.0), (10.0, -1.0), (14.0, 0.2),
])
@pytest.mark.parametrize("noise", [0.025, 0.05])
def test_fits_a_pin_in_noisy_emx_scans(distance, lateral, noise):
    """Classify a raycast pin with the 192-beam EMX pattern and noisy ranges."""
    (obstacle,), _ = CylinderFilter().detect(emx_pin_cloud(distance, lateral, noise=noise))

    assert obstacle.label == "pin"
    assert obstacle.center[:2] == pytest.approx((distance, lateral), abs=0.03)
    assert obstacle.radius == pytest.approx(0.225, abs=0.03)


@pytest.mark.parametrize("ground_z", [0.0, 0.5])
def test_short_noisy_emx_cone_stays_unknown(ground_z):
    """A cone that fits a circle still has too low a top above the road."""
    points, sensor_xy = emx_cone_cloud()
    points[:, 2] += ground_z
    geometry = CylinderFilter(ground_z=ground_z)

    obstacles, hits = geometry.detect(points, sensor_xy, include_hits=True)

    assert obstacles and all(obj.label == "unknown" for obj in obstacles)
    assert hits.size == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pin_at_minimum_top_height_is_inclusive(dtype):
    """Keep the cutoff inclusive in both point formats when ground is offset."""
    geometry = CylinderFilter(ground_z=1.21)
    points = (cylinder() + [0.0, 0.0, geometry.ground_z]).astype(dtype)
    cutoff = dtype(geometry.ground_z + geometry.min_pin_top_height)
    points[:, 2] = np.minimum(points[:, 2], cutoff)
    (obstacle,), _ = geometry.detect(points)
    assert obstacle.label == "pin"

    points[:, 2] = np.minimum(points[:, 2], np.nextafter(cutoff, dtype(-np.inf)))
    (obstacle,), _ = geometry.detect(points)
    assert obstacle.label == "unknown"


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


def test_keeps_box_and_cone_as_unknown_next_to_a_pin():
    """Report each of three solid objects, even when only one matches the pin."""
    pin = cylinder()
    box = np.array([[x, y, z] for x in (8.0, 8.15, 8.3)
                    for y in (0.0, 0.15, 0.3) for z in (0.2, 0.35, 0.5)])
    angle, height = np.meshgrid(np.linspace(0.0, np.pi, 16), np.linspace(0.1, 0.45, 6))
    radius = 0.15 * (1.0 - height.ravel() / 0.5)
    cone = np.column_stack((11.0 + radius * np.cos(angle.ravel()),
                            radius * np.sin(angle.ravel()), height.ravel()))

    objects, hits = CylinderFilter().detect(np.vstack((pin, box, cone)), include_hits=True)

    pin_object, box_object, cone_object = sorted(objects, key=lambda obj: obj.center[0])
    assert [obj.label for obj in (pin_object, box_object, cone_object)] == [
        "pin", "unknown", "unknown"
    ]
    assert pin_object.center[:2] == pytest.approx((5.0, 0.0), abs=0.02)
    assert pin_object.radius == pytest.approx(0.225, abs=0.02)
    for obj, points in ((box_object, box), (cone_object, cone)):
        assert np.linalg.norm(points[:, :2] - obj.center[:2], axis=1).max() <= obj.radius + 1e-10
    np.testing.assert_array_equal(hits, np.arange(len(pin)))


def test_keeps_a_pin_touching_a_wall_as_unknown_obstacles():
    """Keep the entire merged object's extent, including the wall attached to the pin."""
    pin = cylinder()
    y, z = np.meshgrid(np.linspace(0.18, 1.0, 20), np.linspace(0.32, 0.92, 7))
    wall = np.column_stack((np.full(y.size, 4.93), y.ravel(), z.ravel()))
    points = np.vstack((pin, wall))

    obstacles, hits = CylinderFilter().detect(points, include_hits=True)

    assert len(obstacles) > 1
    assert_unknown_cover(obstacles, points[:, :2])
    assert hits.size == 0


@pytest.mark.parametrize("heading", [0.0, np.pi / 6])
def test_long_barrier_stays_off_the_centerline(heading):
    """Cover a 10 m barrier without turning it into a road-blocking circle."""
    start = np.array([3.0, 3.0])
    direction = np.array([np.cos(heading), np.sin(heading)])
    xy = start + np.linspace(0.0, 10.0, 101)[:, None] * direction
    wall = np.column_stack((np.tile(xy, (3, 1)), np.repeat([0.2, 0.35, 0.5], len(xy))))

    obstacles, _ = CylinderFilter().detect(wall)

    assert len(obstacles) > 1
    assert_unknown_cover(obstacles, start + np.linspace(0.0, 10.0, 1001)[:, None] * direction)
    assert min(obj.center[1] - obj.radius for obj in obstacles) >= 2.75


@pytest.mark.parametrize(("distance", "positions"), [
    (0.30, [3.54, 3.71, 3.92, 4.06]),
    (0.90, [3.0, 3.6, 4.2]),
])
def test_wide_cluster_links_keep_continuous_barrier_coverage(distance, positions):
    """Keep connected spans covered even when cluster links exceed a circle radius."""
    xy = np.column_stack((positions, positions))
    wall = np.column_stack((xy, np.full(len(xy), 0.25)))

    obstacles, _ = CylinderFilter(cluster_distance=distance).detect(wall)

    assert len(obstacles) > 1
    assert_unknown_cover(obstacles, np.linspace(xy[0], xy[-1], 1001))


def assert_unknown_cover(obstacles, points_xy):
    """Check that the circles cover the obstacle with a bounded radius."""
    assert all(obj.label == "unknown" and obj.radius <= 0.25 for obj in obstacles)
    centers = np.array([obj.center[:2] for obj in obstacles])
    distances = np.linalg.norm(points_xy[:, None, :] - centers, axis=2)
    assert (distances <= np.array([obj.radius for obj in obstacles]) + 1e-10).any(axis=1).all()


def test_keeps_supported_sparse_clusters_but_ignores_stray_returns():
    """Drop isolated points and pairs while retaining three-point objects."""
    stray = [[x, y, 0.09] for x in np.linspace(3.0, 12.0, 8)
             for y in np.linspace(-2.0, 2.0, 5)]
    pair = [[6.0, 3.0, 0.10], [6.06, 3.0, 0.10]]
    sparse = [[6.0, -3.04, 0.10], [6.0, -3.0, 0.22], [6.0, -2.96, 0.34]]
    geometry = CylinderFilter()

    assert geometry.detect(np.array(stray + pair))[0] == []
    (obstacle,), _ = geometry.detect(np.array(stray + pair + sparse))
    assert obstacle.label == "unknown"
    assert obstacle.center == pytest.approx((6.0, -3.0, 0.22))


def test_vehicle_footprint_can_be_overridden():
    """Crop only returns inside the configured vehicle bounds."""
    inside = [[-0.6, 0.0, 0.5], [2.7, 0.0, 0.5], [1.0, 0.75, 0.5]]
    outside = [[1.0, 1.4, 0.5], [3.5, 0.0, 0.5]]
    geometry = CylinderFilter(footprint_min_x=-0.7, footprint_max_x=3.0, footprint_half_width=1.0)

    points = np.array(inside + outside)[:, None, :] + [[0, 0, -0.1], [0, 0, 0], [0, 0, 0.1]]
    objects, _ = geometry.detect(points.reshape(-1, 3))

    np.testing.assert_allclose(sorted(obj.center for obj in objects), outside)


@pytest.mark.parametrize("overrides", [
    {"footprint_min_x": 2.5},
    {"footprint_max_x": float("inf")},
    {"footprint_half_width": 0.0},
])
def test_rejects_invalid_footprint(overrides):
    """Reject invalid bounds instead of silently publishing vehicle returns."""
    with pytest.raises(ValueError, match="footprint"):
        CylinderFilter(**overrides)


@pytest.mark.parametrize(("name", "value"), [
    ("min_unknown_points", 0),
    ("min_unknown_points", 2.5),
    ("max_unknown_radius", 0.0),
    ("max_unknown_radius", 1e-20),
    ("max_unknown_radius", float("inf")),
])
def test_rejects_invalid_unknown_limits(name, value):
    """Reject invalid point counts and radii below the supported resolution."""
    with pytest.raises(ValueError, match=name):
        CylinderFilter(**{name: value})


@pytest.mark.skipif(cylinder_filter.crop_and_voxelize is None, reason="build the C++ extension")
def test_native_crop_and_voxels_preserve_the_numpy_row_mapping(monkeypatch):
    """Keep the same accepted rows and first representative of each occupied voxel."""
    rng = np.random.default_rng(42)
    points = rng.uniform((-16., -16., -0.5), (16., 16., 1.5), size=(3_000, 3))
    points = np.vstack((points, points + 0.001, [[5., 0.0, np.inf], [np.nan, 0.0, 0.5]]))
    geometry = CylinderFilter(ground_z=-0.25, footprint_max_x=3.0)
    rows, representatives, inverse = geometry._crop_voxels(points)

    monkeypatch.setattr(cylinder_filter, "crop_and_voxelize", None)
    expected_rows, expected_representatives, expected_inverse = geometry._crop_voxels(points)

    np.testing.assert_array_equal(rows, expected_rows)
    np.testing.assert_array_equal(
        representatives[inverse], expected_representatives[expected_inverse]
    )
