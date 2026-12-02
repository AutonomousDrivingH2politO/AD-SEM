"""Fit upright cylinders in XYZ point clouds without ROS dependencies."""

from dataclasses import asdict, dataclass
from math import ceil, isfinite, pi, radians, tan

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

try:
    from ad_juno._crop_voxel import crop_and_voxelize
except ModuleNotFoundError as exc:
    if exc.name != "ad_juno._crop_voxel":
        raise
    crop_and_voxelize = None


VOXEL_SIZE = 0.06
MIN_UNKNOWN_POINTS = 3
MAX_UNKNOWN_RADIUS = 0.25


@dataclass(frozen=True)
class Obstacle:
    """A detected object's center, horizontal radius and geometry label."""

    center: tuple[float, float, float]
    radius: float
    label: str


@dataclass(frozen=True)
class CylinderFilter:
    """Geometry thresholds in meters, with angles in degrees."""

    radius: float = 0.225
    height: float = 1.10
    ground_z: float = 0.0
    ground_clearance: float = 0.08
    max_range: float = 15.0
    footprint_min_x: float = -0.443
    footprint_max_x: float = 2.445
    footprint_half_width: float = 0.608
    radius_tolerance: float = 0.10
    height_tolerance: float = 0.15
    surface_tolerance: float = 0.04
    cluster_distance: float = 0.20
    vertical_beam_spacing_degrees: float = 0.10
    azimuth_resolution_degrees: float = 0.08
    min_visible_height: float = 0.18
    min_arc_degrees: float = 70.0
    min_cluster_points: int = 12
    min_pin_top_height: float = 0.80
    min_unknown_points: int = MIN_UNKNOWN_POINTS
    max_unknown_radius: float = MAX_UNKNOWN_RADIUS

    def __post_init__(self):
        signed = {"ground_z", "footprint_min_x", "footprint_max_x"}
        for name, value in asdict(self).items():
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name not in signed and value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.footprint_min_x >= self.footprint_max_x:
            raise ValueError("footprint_min_x must be less than footprint_max_x")
        if self.radius_tolerance >= self.radius:
            raise ValueError("radius_tolerance must be less than radius")
        if self.ground_clearance + self.min_visible_height > self.height:
            raise ValueError("ground_clearance + min_visible_height must fit within height")
        if not self.ground_clearance < self.min_pin_top_height <= self.height:
            raise ValueError(
                "min_pin_top_height must be above ground_clearance and at most height"
            )
        if self.cluster_distance < VOXEL_SIZE:
            raise ValueError(f"cluster_distance must be at least {VOXEL_SIZE} m")
        if self.vertical_beam_spacing_degrees >= 90:
            raise ValueError("vertical_beam_spacing_degrees must be below 90")
        if self.azimuth_resolution_degrees >= 180:
            raise ValueError("azimuth_resolution_degrees must be below 180")
        if self.min_arc_degrees >= 360 or self.min_cluster_points < 3:
            raise ValueError("min_arc_degrees must be below 360 and min_cluster_points at least 3")
        if self.min_unknown_points != int(self.min_unknown_points):
            raise ValueError("min_unknown_points must be an integer")
        # A sub-voxel circle diameter can explode the number of gap-bridging samples.
        if self.max_unknown_radius < VOXEL_SIZE / 2:
            raise ValueError(f"max_unknown_radius must be at least {VOXEL_SIZE / 2} m")

    def hits(self, points, sensor_xy=(0.0, 0.0)):
        """Return input indices of cylinder hits, with XYZ in the vehicle frame."""
        return self.detect(points, sensor_xy, include_hits=True)[1]

    def detect(self, points, sensor_xy=(0.0, 0.0), *, include_hits=False):
        """Return supported ROI obstacles and optionally the original rows on pin surfaces."""
        rows, representatives, voxel = self._crop_voxels(points)
        if not len(rows):
            return [], rows

        roi = points[rows]
        samples = roi[representatives]
        neighbors = self._neighbors(samples, sensor_xy)
        graph = csr_matrix(
            (np.ones(len(neighbors), dtype=bool), (neighbors[:, 0], neighbors[:, 1])),
            shape=(len(samples), len(samples)),
        )
        _, labels = connected_components(graph, directed=False)
        roi_labels = labels[voxel]
        counts = np.bincount(roi_labels)
        supported = counts >= min(self.min_unknown_points, self.min_cluster_points)
        if not supported.any():
            return [], rows[:0]

        supported_rows = np.flatnonzero(supported[roi_labels])
        order = supported_rows[np.argsort(roi_labels[supported_rows], kind="stable")]
        point_groups = np.split(order, counts[supported].cumsum()[:-1])
        obstacles = []
        hits = np.zeros(len(roi), dtype=bool)
        max_radius = self.max_unknown_radius
        for indices in point_groups:
            cluster = roi[indices]
            obstacle = self.classify_cluster(cluster, sensor_xy=sensor_xy)
            if obstacle.label == "unknown":
                if len(indices) < self.min_unknown_points:
                    continue
                if obstacle.radius > max_radius:
                    if self.cluster_distance > max_radius:
                        sample_ids = np.unique(voxel[indices])
                        sample_graph = graph[sample_ids][:, sample_ids]
                        cluster = _bridge_unknown_gaps(
                            cluster, samples[sample_ids], sample_graph, max_radius
                        )
                    obstacles.extend(_cover_unknown(cluster, max_radius))
                    continue
            obstacles.append(obstacle)
            if include_hits and obstacle.label == "pin":
                distances = np.linalg.norm(cluster[:, :2] - obstacle.center[:2], axis=1)
                hits[indices] = np.abs(distances - obstacle.radius) <= self.surface_tolerance
        return obstacles, rows[hits]

    def _crop_voxels(self, points):
        # shortcut: assume a flat road; use a local ground model if slopes cause misses.
        ground_limit = self.ground_z + self.ground_clearance
        if crop_and_voxelize is not None:
            return crop_and_voxelize(
                points, ground_limit, self.max_range, self.footprint_min_x, self.footprint_max_x,
                self.footprint_half_width, VOXEL_SIZE
            )

        # Keep the source-only geometry usable without building the C++ extension.
        points = points.astype(float, copy=False)
        x, y, z = points.T
        on_vehicle = (
            (self.footprint_min_x <= x) & (x <= self.footprint_max_x)
            & (np.abs(y) <= self.footprint_half_width)
        )
        rows = np.flatnonzero(
            np.isfinite(points).all(axis=1) & (z > ground_limit)
            & (np.hypot(x, y) <= self.max_range) & ~on_vehicle
        )
        _, representatives, voxel = np.unique(
            np.floor(points[rows] / VOXEL_SIZE), axis=0, return_index=True, return_inverse=True
        )
        return rows, representatives, voxel

    def classify_cluster(self, points, *, sensor_xy=(0.0, 0.0)):
        """Label one nonempty cluster of finite points in the geometry frame."""
        lower = points.min(axis=0)
        upper = points.max(axis=0)
        center = (lower + upper) / 2.0
        # Compare in the cloud's precision so rounding does not exclude the cutoff.
        height_type = np.result_type(upper.dtype, np.float32).type
        min_z = height_type(self.ground_z + self.min_pin_top_height)
        max_z = self.ground_z + self.height + self.height_tolerance
        max_width = 2.0 * (self.radius + self.radius_tolerance + self.surface_tolerance)
        if (
            len(points) >= self.min_cluster_points
            and min_z <= upper[2] <= max_z
            and (upper[:2] - lower[:2]).max() <= max_width + self.cluster_distance
        ):
            fit = self._fit_circle(points, sensor_xy)
            if fit is not None:
                xy, radius = fit
                pin_center = (float(xy[0]), float(xy[1]), float(center[2]))
                return Obstacle(pin_center, float(radius), "pin")

        radius = np.linalg.norm(upper[:2] - lower[:2]) / 2.0
        return Obstacle(tuple(center.tolist()), float(radius), "unknown")

    def _neighbors(self, samples, sensor_xy):
        """Find nearby samples while allowing for wider vertical beam gaps at range."""
        distance = self.cluster_distance
        sensor_range = np.linalg.norm(samples[:, :2] - sensor_xy, axis=1)
        # Leave room for the variation in spacing with elevation and sensor pitch.
        beam_gap = 1.1 * sensor_range * tan(radians(self.vertical_beam_spacing_degrees))
        vertical_distance = np.maximum(distance, beam_gap)
        if vertical_distance.max() == distance:
            return cKDTree(samples).query_pairs(distance, output_type="ndarray")
        scaled = samples.astype(float, copy=True)
        scaled[:, 2] *= distance / vertical_distance.max()
        pairs = cKDTree(scaled).query_pairs(distance, output_type="ndarray")
        a, b = pairs.T
        delta = samples[a].astype(float) - samples[b]
        delta[:, 2] *= distance / np.maximum(vertical_distance[a], vertical_distance[b])
        return pairs[np.einsum("ij,ij->i", delta, delta) <= distance ** 2]

    def _fit_circle(self, points, sensor_xy):
        """Fit a circle to one median surface sample per horizontal bearing."""
        planar = points[:, :2] - sensor_xy
        bearings = np.arctan2(planar[:, 1], planar[:, 0])
        bins = np.rint(bearings / radians(self.azimuth_resolution_degrees))
        groups = np.split(np.argsort(bins), np.unique(bins, return_counts=True)[1].cumsum()[:-1])
        if len(groups) < self.min_cluster_points:
            return None

        # A vertical side has a common horizontal range along each bearing.
        xy = np.array([np.median(points[group, :2], axis=0) for group in groups])
        origin = xy.mean(axis=0)
        xy = xy - origin
        rng = np.random.default_rng(0)
        a, b, c = xy[rng.integers(len(xy), size=(96, 3))].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = 2.0 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        valid = np.abs(det) > 1e-6
        a, u, v, det = a[valid], u[valid], v[valid], det[valid]
        u_sq, v_sq = (u * u).sum(axis=1), (v * v).sum(axis=1)
        offsets = np.column_stack((
            u_sq * v[:, 1] - v_sq * u[:, 1],
            u[:, 0] * v_sq - v[:, 0] * u_sq,
        )) / det[:, None]
        radii = np.linalg.norm(offsets, axis=1)
        valid = np.abs(radii - self.radius) <= self.radius_tolerance
        if not valid.any():
            return None

        centers = a[valid] + offsets[valid]
        residuals = np.abs(
            np.linalg.norm(xy[None, :, :] - centers[:, None, :], axis=2) - radii[valid, None]
        )
        inliers = residuals <= self.surface_tolerance
        support = inliers.sum(axis=1)
        best = support.argmax()
        min_support = max(self.min_cluster_points, 0.65 * len(xy))
        if support[best] < min_support:
            return None

        # Refit on the inliers to avoid relying on the radius from just three hits.
        surface = xy[inliers[best]]
        design = np.column_stack((2.0 * surface, np.ones(len(surface))))
        solution, _, rank, _ = np.linalg.lstsq(design, (surface * surface).sum(axis=1), rcond=None)
        center = solution[:2]
        radius_squared = center @ center + solution[2]
        if rank < 3 or radius_squared <= 0:
            return None
        radius = np.sqrt(radius_squared)
        if abs(radius - self.radius) > self.radius_tolerance:
            return None

        offsets = xy - center
        errors = np.linalg.norm(offsets, axis=1) - radius
        inliers = np.abs(errors) <= self.surface_tolerance
        if inliers.sum() < min_support or errors.max() > 2.0 * self.surface_tolerance:
            return None

        surface = offsets[inliers]
        angles = np.arctan2(surface[:, 1], surface[:, 0])
        order = np.argsort(angles)
        angles = angles[order]
        gaps = np.diff(np.append(angles, angles[0] + 2.0 * pi))
        gap = gaps.argmax()
        visible_arc = 2.0 * pi - gaps[gap]
        if visible_arc < radians(self.min_arc_degrees):
            return None

        # Start just after the largest gap so each visible face is contiguous.
        ordered_surface = surface[np.roll(order, -(gap + 1))]
        if _fits_corner(ordered_surface, offsets, errors, self.surface_tolerance):
            return None

        center = center + origin
        radial_errors = np.abs(np.linalg.norm(points[:, :2] - center, axis=1) - radius)
        heights = points[radial_errors <= self.surface_tolerance, 2]
        if len(heights) < 2 or np.ptp(heights) < self.min_visible_height:
            return None
        return center, radius


def _bridge_unknown_gaps(points, samples, graph, radius):
    """Keep long cluster links covered without filling space between every pair."""
    edges = graph.tocoo()
    xy = samples[:, :2].astype(float, copy=False)
    lengths = np.linalg.norm(xy[edges.row] - xy[edges.col], axis=1)
    # Keep vertical links in the sparse tree even though their XY length is zero.
    edges.data = np.maximum(lengths, np.finfo(float).eps)
    tree = minimum_spanning_tree(edges).tocoo()
    wide = tree.data > radius
    bridges = [
        np.linspace(samples[start], samples[end], ceil(length / radius) + 1)[1:-1]
        for start, end, length in zip(tree.row[wide], tree.col[wide], tree.data[wide])
    ]
    return np.vstack([points, *bridges]) if bridges else points


def _cover_unknown(points, radius):
    """Cover a large cluster with bounded circles centred on occupied returns."""
    # Leave half the radius for gaps between returns in the same cluster.
    cell_width = radius / np.sqrt(2.0)
    cells = np.floor(points[:, :2] / cell_width)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    x, y = cells[order].T
    boundary = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    starts = np.flatnonzero(np.r_[True, boundary])
    grouped = points[order]
    lower = np.minimum.reduceat(grouped, starts, axis=0, dtype=float)
    upper = np.maximum.reduceat(grouped, starts, axis=0, dtype=float)
    centers = ((lower + upper) / 2.0).tolist()
    return [Obstacle(tuple(center), radius, "unknown") for center in centers]


def _fits_corner(surface, points, circle_errors, tolerance):
    """Reject two near-perpendicular faces if they fit much better than a circle."""
    min_side = max(4, len(surface) // 6)
    if len(surface) < 2 * min_side:
        return False

    # Score both models on the whole cluster and cap the cost of outliers, e.g. lid hits.
    max_cost = tolerance ** 2
    circle_cost = np.minimum(circle_errors ** 2, max_cost).sum()
    for split in np.linspace(min_side, len(surface) - min_side, 13, dtype=int):
        a, b = surface[:split], surface[split:]
        origins = np.stack((a.mean(axis=0), b.mean(axis=0)))
        a, b = a - origins[0], b - origins[1]
        _, axes = np.linalg.eigh([a.T @ a, b.T @ b])
        normals = axes[:, :, 0]
        if abs(normals[0] @ normals[1]) >= 0.5:
            continue
        distances = np.einsum("ijk,ik->ij", points - origins[:, None, :], normals)
        corner_cost = np.minimum(np.square(distances).min(axis=0), max_cost).sum()
        if corner_cost < 0.75 * circle_cost:
            return True
    return False
