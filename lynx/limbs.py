"""Display-only limb and tail estimates conditioned on the projected trunk."""

import math
from itertools import pairwise

import cv2
import numpy as np
from numpy.linalg import norm

from lynx.skeleton import connected

# APT-36K legs are ordered shoulder/hip, middle joint, paw.
LEGS = (5, 8, 11, 14)


def size(row):
    return float(np.ptp(np.reshape(row["box"], (2, 2)), axis=0).max())


def capture(row, peaks, patch, mask, bounds):
    # Store only compact evidence until the final spine has been fitted.
    row["_evidence"] = (
        peaks.copy(),
        cv2.resize(patch, (129, 129), interpolation=cv2.INTER_AREA),
        cv2.resize(mask.astype(np.uint8), (129, 129), interpolation=cv2.INTER_NEAREST),
        bounds,
    )


def tail_candidates(p, image, mask, limits, inferred):
    """Find a narrow continuation of the rear, with support on both flanks."""
    neck, root = p[3:5]
    axis = root - neck
    length = norm(axis)
    if (
        length < 23
        or not np.isfinite(axis).all()
        or np.min(root) < 1
        or np.max(root) > 127
    ):
        return None
    axis = axis / length
    if np.isfinite(p[:2]).all():
        away = root - p[:2].mean(0)
        if norm(away) < 24 or away @ axis < 0.45 * norm(away):
            return None
        axis = away / norm(away)
    # A truncated chest with no visible rump cannot anchor a tail.
    if inferred and (axis[1] > 0.22 or root[1] > 99):
        return None
    angles = np.arctan2(axis[1], axis[0]) + np.deg2rad(np.arange(-100, 101, 5))
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    normals = rays[:, ::-1] * [1, -1]
    depths = np.arange(3, 68, 2)
    offsets = np.array([-16, -12, -8, -4, 0, 4, 8, 12, 16])
    grid = (
        root
        + rays[:, None, None] * depths[None, :, None, None]
        + normals[:, None, None] * offsets[None, None, :, None]
    )
    x, y = np.rint(grid).astype(int).transpose(3, 0, 1, 2)
    valid = (
        (x >= max(limits[0, 0], 1))
        & (x < min(limits[1, 0], 128))
        & (y >= max(limits[0, 1], 1))
        & (y < min(limits[1, 1], 128))
    )
    x, y = x.clip(0, 128), y.clip(0, 128)
    fg = mask[y, x].astype(float) * valid
    # Compare colour and the silhouette at several tail widths.
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(
        float
    )
    lab[..., 0] *= 0.43
    colors = lab[y, x]
    center = colors[:, :, 4]
    diff = norm(colors - center[:, :, None], axis=-1)
    sides = np.maximum(np.clip(diff / 30, 0, 1), fg[:, :, 4, None] - fg)
    sides *= valid
    contrast = np.maximum.reduce(
        [np.minimum(sides[:, :, j], sides[:, :, 8 - j]) for j in (0, 1, 2)]
    )
    core = fg[:, :, 3:6].mean(2)
    outside = np.maximum(fg[:, :, 0], fg[:, :, 8])
    narrow = core * (1 - outside)
    # Fur on the proposed extension should resemble at least one patch at the rump.
    base = lab[
        max(0, round(root[1]) - 7) : min(129, round(root[1]) + 8) : 3,
        max(0, round(root[0]) - 7) : min(129, round(root[0]) + 8) : 3,
    ].reshape(-1, 3)
    if not len(base):
        return None
    appearance = np.exp(
        -(np.min(norm(center[:, :, None] - base, axis=-1), axis=2) ** 2) / 340
    )
    support = 0.46 * core + 0.28 * appearance + 0.26 * contrast
    valid_center = valid[:, :, 4] & (
        (core > 0.25) | ((appearance > 0.46) & (contrast > 0.34))
    )
    # Allow one isolated segmentation miss along a ray.
    lengths = np.cumprod(
        valid[:, :, 4] & (np.cumsum(~valid_center, axis=1) <= 1), axis=1
    ).sum(1)
    candidates = []
    for i, d in enumerate(rays):
        n = int(lengths[i])
        if n < 7 or d @ axis < 0.02 or d[1] > 0.5 or (d[1] > 0.28 and inferred):
            continue
        region = slice(max(2, n // 3), n - 1)
        shape = narrow[i, region].mean()
        edge = contrast[i, region].mean()
        fur = appearance[i, region].mean()
        inside = core[i, region].mean()
        if shape < 0.27 and (edge < 0.62 or fur < 0.53):
            continue
        if inside < 0.2 and d @ axis < 0.52:
            continue
        if inside < 0.25 and (inferred or edge < 0.68 or fur < 0.68):
            continue
        if inferred and (inside < 0.42 or shape < 0.18):
            continue
        if shape < 0.1 and n > 20:
            continue
        end = root + d * depths[n - 2]
        if any(
            np.isfinite(k).all() and norm(end - k) < 11 for k in p[[12, 13, 15, 16]]
        ):
            continue
        score = (
            0.34 * support[i, region].mean()
            + 0.17 * edge
            + 0.18 * shape
            + 0.16 * (d @ axis)
            + 0.15 * min(1, n / 19)
        )
        # A clipped flank makes a body edge look like a tail. Prefer a ray
        # with actual pixels on both sides when the rump is near the border.
        flanks = valid[i, region, 2] & valid[i, region, 6]
        score -= 0.13 * (1 - flanks.mean())
        if score > 0.58 or (
            edge > 0.72 and fur > 0.76 and d @ axis > 0.61 and not inferred
        ):
            candidates.append((score, end))
    return candidates


def choose_paths(rows, options):
    """Choose coherent tail directions over each shot, using both past and future."""
    selected = {}

    def backtrack(run):
        j = 0
        for i, vectors, parents, scores in reversed(run):
            if i == run[-1][0]:
                j = int(scores.argmax())
            selected[i] = vectors[j]
            j = parents[j]

    run = []
    for i, choices in options.items():
        scores = np.array([s for s, _ in choices], dtype=float)
        vectors = np.array([v for _, v in choices])
        if run:
            prev, old, _, history = run[-1]
            dt = rows[i]["t"] - rows[prev]["t"]
            if dt > 0.42 or not connected(rows, prev, i):
                backtrack(run)
                run = []
        if run:
            # Regularize against implausible angular speed, while allowing flicks.
            cosine = (vectors @ old.T) / np.maximum(
                1e-6, norm(vectors, axis=1)[:, None] * norm(old, axis=1)
            )
            cost = 1.15 * (1 - np.clip(cosine, -1, 1)) + 0.54 * norm(
                vectors[:, None] - old, axis=2
            )
            totals = history - np.minimum(0.8, cost * min(1, 0.15 / max(dt, 0.01)))
            parents = totals.argmax(axis=1)
            scores += totals.max(1)
        else:
            parents = np.zeros(len(vectors), dtype=int)
        run.append((i, vectors, parents, scores))
    backtrack(run)
    return selected


def limb_peaks(row, p, q, mask):
    """Filter weak pose peaks by the local skeleton, face and foreground."""
    proposed = {}
    hull = cv2.convexHull(np.float32(row["face"])) if row.get("face") else None
    s = size(row)
    for start in LEGS:
        rear = start >= 11
        parent = p[4 if rear else 3]
        other = p[3 if rear else 4]
        axis = parent - other
        axis /= max(1, norm(axis))
        for j in range(start, start + 3):
            if np.isfinite(p[j]).all() or j in row.get("rejectedJoints", ()):
                continue
            u, v, score = q[j]
            if score < (0.29, 0.31, 0.36)[j - start]:
                continue
            x, y = round(u), round(v)
            if not (1 <= x < 128 and 1 <= y < 128):
                continue
            if not mask[y, x] and (
                j != start + 2 or not mask[max(0, y - 5) : y + 2, x - 1 : x + 2].any()
            ):
                continue
            off = q[j, :2] - parent
            if norm(off) > (35, 49, 65)[j - start] or v < parent[1] - 5:
                continue
            if rear and (off @ axis > 6 or (j > start and off @ axis > 0)):
                continue
            if j > start and v < parent[1] + (8 if j == start + 1 else 13):
                continue
            point = (
                np.mean(np.reshape(row["box"], (2, 2)), axis=0)
                + (q[j, :2] - 64.5) * s * 1.13 / 129
            )
            if (
                hull is not None
                and cv2.pointPolygonTest(hull, tuple(point), True) > -0.018 * s
            ):
                continue
            if any(norm(q[j, :2] - k) < 5 for k in p[5:17]):
                continue
            proposed[j] = point
    return proposed


def zones(p, mask):
    """Projected attachment regions for occluded legs in a dorsal view."""
    a, b = p[3:5]
    delta = b - a
    length = norm(delta)
    if length < 27 or delta[1] > -0.50 * length or not np.isfinite(p[:2]).all():
        return None
    head = p[:2].mean(0)
    axis = delta / length
    if (a - head) @ axis < 6 or norm(a - head) > 0.97 * length:
        return None
    side = axis[::-1] * [1, -1]
    out = []
    for t in (0.16, 0.80):
        mid = a + delta * t
        grid = np.rint(mid + np.arange(-33, 34)[:, None] * side).astype(int)
        x, y = grid.T
        ok = (x >= 0) & (x < 129) & (y >= 0) & (y < 129)
        strip = ok & (mask[y.clip(0, 128), x.clip(0, 128)] > 0)
        if not strip[33]:
            return None
        left = np.cumprod(strip[32::-1]).sum()
        right = np.cumprod(strip[34:]).sum()
        if min(left, right) < 5 or left + right < 18 or left + right > 61:
            return None
        width = min((left + right) * 0.24, 0.29 * length)
        mid += np.clip((right - left) * 0.21, -3, 3) * side
        out.extend([mid + sign * width * side for sign in (-1, 1)])
    return np.array(out)


def neighbors(rows, i, seconds=0.29):
    for k in range(max(0, i - 3), min(len(rows), i + 4)):
        if (
            k != i
            and abs(rows[i]["t"] - rows[k]["t"]) <= seconds
            and connected(rows, min(i, k), max(i, k))
        ):
            yield k


def estimate(rows):
    bounds_by_frame = {}
    proposals = {}
    options = {}
    regions = {}
    for i, row in enumerate(rows):
        evidence = row.pop("_evidence", None)
        nodes = row.get("poseNodes")
        if not evidence or not nodes or not all(nodes[3:5]) or row["count"] != 1:
            continue
        q, image, mask, bounds = evidence
        bounds_by_frame[i] = np.array(bounds) - 1
        center = np.reshape(row["box"], (2, 2)).mean(0)
        scale = 129 / (size(row) * 1.13)
        p = np.array([v if v else [np.nan, np.nan] for v in nodes])
        p = (p - center) * scale + 64.5
        q[:, :2] = (q[:, :2] - center) * scale + 64.5
        limits = (np.array([[0, 0], bounds]) - center) * scale + 64.5
        proposals[i] = limb_peaks(row, p, q, mask)
        if row.get("tailAxis"):
            options[i] = [(1.0, np.subtract(*row["tailAxis"][::-1]) / size(row))]
        elif (not row.get("torsoFlow") or row.get("face")) and not (
            row.get("faceTurn")
            or (row.get("face") and norm(p[0] - p[1]) > 21)
            or (row.get("animalMask") and abs(p[3, 0] - p[4, 0]) < 20)
        ):
            rays = tail_candidates(p, image, mask, limits, 4 in row["inferredJoints"])
            profile = profile_tail(
                p,
                image,
                limits,
                np.ptp(np.reshape(row["box"], (2, 2)), axis=0) * scale / 2,
            )
            if profile:
                row["profileEdges"] = True
                rays = profile
            elif row.get("animalMask"):
                rays = []
            if rays:
                options[i] = [
                    (score, (end - p[4]) / scale / size(row)) for score, end in rays
                ]
        if row.get("torso"):
            candidate = zones(p, mask)
            if candidate is not None:
                regions[i] = (candidate - 64.5) / scale + center

    recover_legs(rows, proposals)
    fit_tails(rows, choose_paths(rows, options), bounds_by_frame)
    fit_regions(rows, regions)
    # Omit an isolated kink when a patch has jumped to the other paw.
    for row in rows:
        pts = row.get("poseNodes")
        if not pts:
            continue
        for start in LEGS:
            mid = start + 1
            if not all(pts[start : start + 3]):
                continue
            a, b, c = np.array(pts[start : start + 3])
            if norm(b - a) + norm(b - c) > max(0.26 * size(row), 2.1 * norm(c - a)):
                pts[mid] = None
                for field in ("limbEstimates", "inferredJoints"):
                    if mid in row.get(field, []):
                        row[field].remove(mid)


def recover_legs(rows, proposals):
    # Compare positions relative to the moving shoulders or pelvis.
    for i, candidates in proposals.items():
        row = rows[i]
        s = size(row)
        pts = row["poseNodes"]
        for j, point in candidates.items():
            parent = 3 if j < 11 else 4
            offset = (point - pts[parent]) / s
            for k in neighbors(rows, i):
                r = rows[k]
                if not r.get("bones") or not r["poseNodes"][parent]:
                    continue
                match = r["bones"][j] or proposals.get(k, {}).get(j)
                if match is None:
                    continue
                delta = np.subtract(match, r["poseNodes"][parent]) / size(r)
                if norm(delta - offset) > 0.105:
                    continue
                if not r["bones"][j] and not any(
                    pts[h] for h in range(j - (j - 5) % 3, j - (j - 5) % 3 + 3)
                ):
                    continue
                if any(pt and norm(point - pt) < 0.05 * s for pt in pts[5:17]):
                    continue
                if (j - 5) % 3 and pts[j - 1] and norm(point - pts[j - 1]) > 0.34 * s:
                    continue
                if (
                    (j - 5) % 3 < 2
                    and pts[j + 1]
                    and norm(point - pts[j + 1]) > 0.34 * s
                ):
                    continue
                pts[j] = point.round(1).tolist()
                row["inferredJoints"].append(j)
                row.setdefault("limbEstimates", []).append(j)
                break

    for i, row in enumerate(rows):
        if not row.get("poseNodes") or row["count"] != 1:
            continue
        pts = row["poseNodes"]
        # A paw and its matching upper joint constrain the missing middle.
        # Require a measured bend on that leg nearby, scaled to this projection.
        for start in LEGS:
            mid = start + 1
            if pts[mid] or not pts[start] or not pts[start + 2]:
                continue
            a, b = np.array([pts[start], pts[start + 2]])
            length = norm(b - a)
            if not 0.06 * size(row) < length < 0.42 * size(row):
                continue
            offsets = []
            for j in neighbors(rows, i, 0.42):
                other = rows[j]["bones"][start : start + 3]
                if not all(other):
                    continue
                u, v, w = np.array(other)
                if (b - a) @ (w - u) < 0.65 * length * norm(w - u) or norm(w - u) < 3:
                    continue
                offsets.append((v - (u + w) / 2) / norm(w - u))
            if not offsets:
                continue
            point = (a + b) / 2 + length * np.clip(
                np.median(offsets, axis=0), -0.20, 0.20
            )
            if (
                row.get("face")
                and cv2.pointPolygonTest(
                    cv2.convexHull(np.float32(row["face"])), tuple(point), False
                )
                >= 0
            ):
                continue
            pts[mid] = point.round(1).tolist()
            row["inferredJoints"].append(mid)
            row.setdefault("limbEstimates", []).append(mid)


def fit_tails(rows, tails, bounds_by_frame):
    # Reject transient switches to a high-contrast background edge, even
    # when the wrong ray wins on two consecutive samples.
    stable = {}
    for i, delta in tails.items():
        local = [
            tails[j]
            for j in range(max(0, i - 5), min(len(rows), i + 6))
            if j in tails
            and abs(rows[i]["t"] - rows[j]["t"]) <= 0.70
            and connected(rows, min(i, j), max(i, j))
        ]
        if len(local) >= 5 and not rows[i].get("tailAxis"):
            center = np.median(local, axis=0)
            if delta @ center < 0.82 * norm(delta) * norm(center):
                continue
        stable[i] = delta
    tails = stable
    for i, delta in tails.items():
        row = rows[i]
        if row.get("tailAxis"):
            continue
        peers = [
            tails[j]
            for j in neighbors(rows, i)
            if j in tails
            and tails[j] @ delta > 0.78 * norm(tails[j]) * norm(delta)
            and norm(tails[j] - delta) < 0.24
        ]
        if not peers:
            continue
        base = np.array(row["poseNodes"][4])
        vec = (0.22 * delta + 0.78 * np.mean(peers + [delta], axis=0)) * size(row)
        end = base + vec
        row["tailEstimate"] = [base.tolist(), end.round(1).tolist()]
    # Interpolate short gaps in rump-relative direction, never across a cut.
    anchors = [
        i for i, f in enumerate(rows) if f.get("tailEstimate") or f.get("tailAxis")
    ]
    for a, b in pairwise(anchors):
        if (
            b <= a + 1
            or rows[b]["t"] - rows[a]["t"] > 0.68
            or not connected(rows, a, b)
        ):
            continue
        u, v = (
            np.subtract(*(rows[k].get("tailAxis") or rows[k]["tailEstimate"])[::-1])
            / size(rows[k])
            for k in (a, b)
        )
        if (
            u @ v < (0.79 if b == a + 2 else 0.87) * norm(u) * norm(v)
            or norm(u - v) > 0.16
        ):
            continue
        for j in range(a + 1, b):
            row = rows[j]
            if j not in bounds_by_frame:
                continue
            base = np.array(row["poseNodes"][4])
            t = (row["t"] - rows[a]["t"]) / (rows[b]["t"] - rows[a]["t"])
            vec = ((1 - t) * u + t * v) * size(row)
            if j in tails and vec @ tails[j] < 0.7 * norm(vec) * norm(tails[j]):
                continue
            row["tailEstimate"] = [base.tolist(), (base + vec).round(1).tolist()]
            row["tailBridged"] = True
    for i, row in enumerate(rows):
        if not row.get("tailEstimate"):
            continue
        start, end = np.array(row["tailEstimate"])
        end = np.clip(end, 0, bounds_by_frame[i])
        if norm(end - start) < 0.082 * size(row):
            row.pop("tailEstimate", None)
            row.pop("tailBridged", None)
            continue
        row["tailEstimate"][1] = end.tolist()
        vec = end - start
        angle = abs(math.degrees(math.atan2(vec[0], -vec[1])))
        row["tailHint"] = (
            "tailUp" if angle < 55 else "tailDown" if angle > 125 else "tailSide"
        )


def fit_regions(rows, regions):
    for i, region in regions.items():
        row = rows[i]
        pts = row["poseNodes"]
        s = size(row)
        result = [None] * 4
        for pair in (0, 2):
            start = 5 if pair == 0 else 11
            if any(pts[j] for j in range(start, start + 6) if (j - start) % 3):
                continue
            anchor = 3 if pair == 0 else 4
            center = np.array(pts[anchor])
            off = (region[pair : pair + 2] - center) / s
            peers = []
            for j in neighbors(rows, i):
                if j not in regions:
                    continue
                offsets = (
                    regions[j][pair : pair + 2] - rows[j]["poseNodes"][anchor]
                ) / size(rows[j])
                if norm(offsets - off, axis=1).max() < 0.10:
                    peers.append(offsets)
            if not peers:
                continue
            loc = center + s * (0.42 * off + 0.58 * np.mean(peers, axis=0))
            result[pair : pair + 2] = loc.round(1).tolist()
        if any(result):
            row["legRegions"] = result


def profile_tail(p, image, limits, half):
    """Trace paired coat edges behind a walking animal when the mask drops its tail."""
    shoulder, root = p[3:5]
    spine = root - shoulder
    length = norm(spine)
    if length < 31 or abs(spine[1]) > 0.47 * length or not np.isfinite(p[11:17]).any():
        return []
    sign = np.sign(spine[0])
    room = half[0] - (root[0] - 64.5) * sign
    if room < 16 or room > 53:
        return []
    # Probe the interior and both flanks of each ray in the plane of the
    # image. A continuous ridge must extend past the hind legs.
    angles = np.deg2rad(np.arange(-68, 61, 4))
    rays = np.column_stack([sign * np.cos(angles), np.sin(angles)])
    side = rays[:, ::-1] * [1, -1]
    depths = np.arange(4, 57, 2)
    offsets = np.array([-10, -7, -2, 0, 2, 7, 10])
    xy = np.rint(
        root
        + rays[:, None, None] * depths[None, :, None, None]
        + side[:, None, None] * offsets[None, None, :, None]
    ).astype(int)
    valid = ((xy >= np.maximum(0, limits[0])) & (xy < np.minimum(129, limits[1]))).all(
        -1
    )
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(
        float
    )
    x, y = xy.clip(0, 128).transpose(3, 0, 1, 2)
    pixels = lab[y, x]
    center = pixels[:, :, 2:5].mean(2)
    flank = pixels[:, :, [0, 1, 5, 6]]
    dif = flank - center[:, :, None]
    edge = np.clip(norm(dif, axis=-1) / 48, 0, 1) * valid[:, :, [0, 1, 5, 6]]
    paired = np.minimum(edge[:, :, :2].max(2), edge[:, :, 2:].max(2))
    texture = np.clip(norm(pixels[:, :, 2] - pixels[:, :, 4], axis=-1) / 52, 0, 1)
    ridge = dif[:, :, :2, 0].mean(2) * dif[:, :, 2:, 0].mean(2) > 0
    # A paw or a strip of ground below it is not tail evidence.
    legs = p[[12, 13, 15, 16]]
    legs = legs[np.isfinite(legs).all(1)]
    if not len(legs):
        return []
    ends = root + rays[:, None] * depths[None, :, None]
    gap = norm(ends[:, :, None] - legs, axis=-1).min(-1)
    # Remaining on the same smooth, neutral coat is stronger evidence
    # than a high contrast edge on grass or furniture.
    chroma = norm(center[:, :, 1:] - center[:, 1:2, 1:], axis=-1)
    continuation = np.exp(-((chroma / 17) ** 2))
    evidence = (0.77 * paired * (0.74 + 0.26 * ridge) + 0.23 * continuation) * (
        1 - 0.55 * texture
    )
    evidence[(gap < 6) | (~valid[:, :, 3])] = 0
    options = []
    for i, d in enumerate(rays):
        use = (
            (depths * d[0] * sign <= room * 0.95)
            & (depths * d[0] * sign >= room * 0.64)
            & (depths >= 16)
        )
        if not use.any():
            continue
        for j in np.flatnonzero(use)[::-1]:
            if gap[i, j] < 10 or not valid[i, j, 3]:
                continue
            if abs(ends[i, j, 1] - 64.5) > half[1] + 1:
                continue
            region = evidence[i, 3 : j + 1]
            if region.mean() < 0.39 or region[-3:].mean() < 0.30:
                continue
            if (region > 0.32).mean() < 0.60 or np.min(gap[i, 1 : j + 1]) < 4:
                continue
            score = (
                0.62 * region.mean()
                + 0.16 * region[-3:].mean()
                + 0.22 * min(1, depths[j] * abs(d[0]) / room)
            )
            options.append((score, ends[i, j]))
            break
    return options
