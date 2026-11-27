"""
Post-processing for the TwinLiteNet+ drivable-area output.

Replaces utils_model.preprocessing_mask() for the road mask:
  1) softmax probability + hysteresis thresholding instead of a hard argmax
  2) small morphological closing
  3) (optional) fill holes inside the road and narrow strips that split it in two
     (patched asphalt, crack sealing, shadows)
  4) keep the largest connected component LAST. Together with step 3 this keeps both
     halves of a road split by a strip. Without filling (fill_holes=False) a fully split
     road is still reduced to its larger half, exactly like the old code.

Output format is identical to the old function: uint8, 0/255, (H, W) = out_hw.

fill_holes is ON by default (it is what fixes patched / cracked roads).
NOTE: if you will use segmentation also for obstacle avoidance, close that
(fill_holes=False). Hole filling removes real obstacles that sit inside the road
(pedestrians, grey cars) and can fill medians, traffic islands and the gore area of a
fork when they are narrow/small enough. Use LiDAR for obstacles instead.
max_hole_saturation only protects strongly coloured obstacles (e.g. orange cones).

Hysteresis note: pixels with p_low < p < p_high that touch confident road become road.
A low p_low can widen the road into an ambiguous shoulder and shift the midpoint;
the default p_low=0.4 stays close to the old argmax. A/B test on bags before lowering it.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def road_probability(seg_logits, pad_tb, pad_lr, out_hw):
    """
    seg_logits: drivable-area logits from the model, shape [1, 2, H, W]
    pad_tb: letterbox padding in model pixels, int (same top/bottom) or (top, bottom)
    pad_lr: letterbox padding in model pixels, int (same left/right) or (left, right)
    out_hw: (H, W) of the output mask
    Returns a float32 [H, W] road probability map in [0, 1].
    """
    p = torch.softmax(seg_logits.float(), dim=1)[:, 1:2]  # class 1 = road
    top, bottom = pad_tb if isinstance(pad_tb, (tuple, list)) else (pad_tb, pad_tb)
    left, right = pad_lr if isinstance(pad_lr, (tuple, list)) else (pad_lr, pad_lr)
    _, _, h, w = p.shape
    p = p[:, :, top:h - bottom, left:w - right]
    p = F.interpolate(p, size=out_hw, mode="bilinear", align_corners=False)
    return p[0, 0].cpu().numpy()


def hysteresis(prob, p_high=0.5, p_low=0.4):
    """Pixels with p > p_high are road; pixels with p > p_low are road only if connected to them."""
    strong = prob > p_high
    weak = (prob > p_low).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels]


def _enclosed_hole_candidates(road):
    """Non-road regions fully surrounded by road. The bottom image edge (ego/hood side) counts as road."""
    padded = cv2.copyMakeBorder(road, 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=1)
    h, w = padded.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - padded, connectivity=8)
    x, y, bw, bh, _ = stats.T
    inner = ~((x == 0) | (y == 0) | (x + bw == w) | (y + bh == h))
    inner[0] = False
    return inner[labels][:-1]


def _row_gap_candidates(road, max_gap_frac=0.25, min_extent_px=40):
    """
    Narrow gaps between two road pixels on the same row. Catches crack-sealing strips
    that split the road end to end (these are not 'enclosed' holes).
    A gap is a candidate if it is narrower than max_gap_frac of that row's road extent.
    """
    cand = np.zeros(road.shape, dtype=bool)
    for r in range(road.shape[0]):
        cols = np.flatnonzero(road[r])
        if cols.size < 2:
            continue
        extent = cols[-1] - cols[0] + 1
        if extent < min_extent_px:
            continue
        gaps = np.diff(cols) - 1
        for i in np.flatnonzero((gaps > 0) & (gaps <= max_gap_frac * extent)):
            cand[r, cols[i] + 1:cols[i + 1]] = True
    return cand


def fill_road_holes(road, max_hole_frac=0.05, row_gaps=True, max_gap_frac=0.25,
                    rgb=None, max_hole_saturation=None):
    """
    road: bool/uint8 [H, W], 1 = road
    max_hole_frac: candidate regions larger than this fraction of the image are kept
                   (roundabout islands, medians)
    row_gaps: also fill narrow strips that split the road
    rgb + max_hole_saturation: candidate regions whose mean HSV saturation is above this
                   value (e.g. orange cones) are NOT filled. Temporary safety net without
                   LiDAR; it does NOT protect grey/black cars or dark-clothed pedestrians.
    """
    road = road.astype(np.uint8)
    cand = _enclosed_hole_candidates(road)
    if row_gaps:
        cand |= _row_gap_candidates(road, max_gap_frac)
    cand &= road == 0
    if not cand.any():
        return road

    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    ok = stats[:, cv2.CC_STAT_AREA] <= max_hole_frac * road.size
    ok[0] = False
    if rgb is not None and max_hole_saturation is not None:
        sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
        sums = np.bincount(labels.ravel(), weights=sat.ravel(), minlength=n)
        mean_sat = sums / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
        ok &= mean_sat <= max_hole_saturation

    out = road.copy()
    out[ok[labels]] = 1
    return out


def largest_component(road):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(road.astype(np.uint8), connectivity=8)
    if n <= 1:
        return road.astype(np.uint8)
    best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == best).astype(np.uint8)


def postprocess_road(seg_logits, out_hw, pad_tb=12, pad_lr=0,
                     p_high=0.5, p_low=0.4, close_px=7,
                     fill_holes=True, max_hole_frac=0.05,  # see NOTE in the module docstring
                     row_gaps=True, max_gap_frac=0.25,
                     rgb=None, max_hole_saturation=None):
    """Full pipeline. Returns a uint8 mask, 255 = road."""
    prob = road_probability(seg_logits, pad_tb, pad_lr, out_hw)
    road = hysteresis(prob, p_high, p_low).astype(np.uint8)
    if close_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, k)
    if fill_holes:
        road = fill_road_holes(road, max_hole_frac, row_gaps, max_gap_frac,
                               rgb, max_hole_saturation)
    road = largest_component(road)   # AFTER filling, so a split road keeps both halves
    return road * 255