"""
Safe wrapper around shared_objects.utils_path (the original is untouched).

Fixes:
  1) computing_mid_point() used LANE_PIXELS before it was ever set. When the very first
     frames show the road touching the BEV border, this raised
     "TypeError: unsupported operand type(s) for -: 'int' and 'NoneType'" and killed the
     path planning node. The wrapper returns None only for the edge patterns that would
     raise (no measurement this frame; utils_path then keeps the previous lateral distance).
     The +/-inf "road lost on one side" results are passed through unchanged.
  2) Different versions of utils_path return 3 values (lateral, longitudinal, midpoints)
     or 4 values (lateral, longitudinal, curvature, midpoints).
     computing_lateral_distance() here always returns 4 values.

How it works: the wrapper replaces computing_mid_point inside the utils_path module, so
utils_path's own computing_lateral_distance / computing_mid_pointS use the safe version.
This only affects the process that imports this module (e.g. path_planning_bafe);
nodes that import the original utils_path in other processes are not affected.
"""
import numpy as np

import shared_objects.utils_path as base
from shared_objects.utils_path import processing_mask  # noqa: F401  (re-exported)

_original_computing_mid_point = base.computing_mid_point


def computing_mid_point(line_edges, y):
    if base.LANE_PIXELS is None:
        edges = base.merge_close_edges(np.nonzero(line_edges[y, :])[0])
        width = line_edges.shape[1]
        if len(edges) == 2:
            # These two patterns need LANE_PIXELS (lane width in pixels), which is only known
            # after the first frame with two real road edges -> skip this frame.
            # [0, x<mid] -> -inf and [x>mid, last] -> +inf do not use it and are left alone.
            low_needs_lane = 0 in edges and edges[-1] >= width // 2
            high_needs_lane = (width - 1) in edges and edges[0] <= width // 2
            if low_needs_lane or high_needs_lane:
                return None
    return _original_computing_mid_point(line_edges, y)


# Make utils_path's internal calls use the safe version.
base.computing_mid_point = computing_mid_point


def computing_lateral_distance(line_edges, show=False):
    """Always returns (lateral_m, longitudinal_m, curvature_or_None, midpoints_or_None)."""
    res = base.computing_lateral_distance(line_edges, show=show)
    if len(res) == 4:
        return res
    lateral, longitudinal, midpoints = res
    return lateral, longitudinal, None, midpoints