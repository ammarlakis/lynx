"""Estimate only visible, projecting tail segments in the image plane."""

import math

import cv2
import numpy as np


def projection(mask, root, front):
    # Work in the 257px segmentation crop. The tail should be a narrow
    # extension of the animal silhouette, away from the head and shoulders.
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)
    )
    x, y = np.rint(root).astype(int)
    if not (0 <= x < 257 and 0 <= y < 257 and mask[y, x]):
        return None
    _, labels = cv2.connectedComponents(mask)
    region = (labels == labels[y, x]).astype(np.uint8)
    if region.sum() < 1800:
        return None
    axis = root - front
    if np.linalg.norm(axis) < 38:
        return None
    axis /= np.linalg.norm(axis)
    # Search all directions for a connected extension with a rounded end.
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    angles = np.deg2rad(np.arange(0, 360, 4))
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    xy = np.rint(root + rays[:, None] * np.arange(170)[None, :, None]).astype(int)
    xx, yy = xy.transpose(2, 0, 1)
    inside = (xx >= 0) & (xx < 257) & (yy >= 0) & (yy < 257)
    widths = distance[yy.clip(0, 256), xx.clip(0, 256)] * inside
    lengths = np.sum(np.logical_and.accumulate(widths > 0, axis=1), axis=1)
    candidates = []
    for i in np.flatnonzero(
        (lengths >= 37) & (lengths < 168) & ((rays @ axis) > -0.18)
    ):
        length = lengths[i]
        if max(lengths[(i + j) % len(rays)] for j in (-2, -1, 1, 2)) > length + 6:
            continue
        tip = xy[i, length - 1]
        if min(*tip, *(256 - tip)) < 5:
            continue
        mid = widths[i, length // 3 : 4 * length // 5]
        if mid.mean() < 4 or mid.max() > min(24, length * 0.49) or mid.min() < 2:
            continue
        # Both sides must be separated from surrounding body or furniture.
        side = rays[i, ::-1] * [1, -1]
        cross = xy[i, [length // 2, 3 * length // 4], None, :] + side * np.array(
            [[-27], [27]]
        )
        u, v = np.rint(cross).astype(int).reshape(-1, 2).T
        if region[v.clip(0, 256), u.clip(0, 256)].any():
            continue
        candidates.append((length + mid.mean() + 10 * rays[i] @ axis, i))
    if not candidates:
        return None
    _, best = max(candidates)
    return xy[best, lengths[best] - 1].astype(float)


def estimate(image, bones, center, extent, mask):
    if bones[4] is None:
        return None
    front = [p for p in bones[:4] if p]
    if not front:
        return None
    base = np.array(bones[4])
    bounds = np.array(image.shape[1::-1])
    if np.minimum(base, bounds - base).min() < extent * 0.05:
        return None
    scale = 257 / extent
    root = (base - center) * scale + 128.5
    nose = (np.mean(front, axis=0) - center) * scale + 128.5
    tip = projection(mask, root, nose)
    if tip is None:
        return None
    end = (tip - 128.5) / scale + center
    delta = end - base
    # Reject clipped tips and downward projections that could be hind legs.
    if np.minimum(end, bounds - end).min() < 0.025 * extent:
        return None
    if delta[1] > 0 and (
        abs(delta[0]) < 0.13 * extent
        or any(p and np.linalg.norm(end - p) < 0.12 * extent for p in bones[11:])
    ):
        return None
    return [base.tolist(), end.round(1).tolist()]


def stabilize(records):
    """Only independent silhouette matches can validate a run of tracked points."""

    def angle(row):
        base, tip = np.array(row["tailAxis"])
        x, y = tip - base
        return round(math.degrees(math.atan2(x, -y)))

    confirmed = set()
    for i, row in enumerate(records):
        if not row.get("tailAxis") or row.get("tailTracked"):
            continue
        for j in range(i + 1, min(i + 5, len(records))):
            other = records[j]
            if (
                other["t"] - row["t"] > 0.55
                or other.get("trackCut")
                or other.get("count", 1) != 1
            ):
                break
            if not other.get("tailAxis") or other.get("tailTracked"):
                continue
            if abs((angle(other) - angle(row) + 180) % 360 - 180) <= 32:
                confirmed.update((i, j))
    anchor = None
    for i, row in enumerate(records):
        if not row.get("tailAxis"):
            anchor = None
            continue
        if not row.get("tailTracked"):
            anchor = i if i in confirmed else None
        if anchor is None or row["t"] - records[anchor]["t"] > 0.55:
            row.pop("tailAxis", None)
            row.pop("tailTracked", None)
            continue
        a = angle(row)
        row["tailAngle"] = a
        row["tail"] = (
            "tailUp" if abs(a) < 55 else "tailDown" if abs(a) > 125 else "tailSide"
        )
