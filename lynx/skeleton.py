"""Display-only torso estimates and short, bounded gaps between pose samples."""

from itertools import pairwise

import cv2
import numpy as np
from numpy.linalg import norm

from lynx.tracking import transport, view


def face_points(row):
    if row.get("face"):
        p = np.array(row["face"])
        return np.array([p[[8, 9]].mean(0), p[[4, 5]].mean(0), p[16]])
    return None


def torso(row, mask, center, extent):
    """Fit transverse sections to the connected cat mask, in crop coordinates."""
    scale = 257 / extent

    def crop(p):
        return (np.asarray(p) - center) * scale + 128.5

    bones = row["bones"]
    face = face_points(row)
    if face is not None:
        head = crop(face[:2].mean(0))
        eye_width = norm(face[0] - face[1]) * scale
    else:
        front = [p for p in bones[:3] if p]
        if len(front) < 2 or not bones[4] and not bones[3] and len(front) < 3:
            return None
        head = crop(np.mean(front, axis=0))
        eye_width = 16.0
    if np.min(head) < 0 or np.max(head) > 256:
        return None
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    _, labels = cv2.connectedComponents(mask)
    x, y = np.rint(head).astype(int)
    label = labels[y, x]
    if label == 0:
        return None
    field = cv2.distanceTransform((labels == label).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.nonzero(field > max(9, eye_width * 0.41))
    if len(x) < 700:
        return None
    xy = np.column_stack((x, y))
    distances = norm(xy - head, axis=1)
    # A thick remote patch excludes most legs and thin tail extensions.
    far = xy[distances > np.percentile(distances, 92)].mean(0)
    if bones[4]:
        root = crop(bones[4])
        if norm(root - head) > max(50, 1.8 * eye_width) and norm(root - far) < 80:
            far = 0.86 * root + 0.14 * far
    delta = far - head
    length = norm(delta)
    if length < max(62, 2.1 * eye_width) or length > 230:
        return None
    axis = delta / length
    side = np.array([-axis[1], axis[0]])
    start = max(eye_width * 1.04, 0.265 * length)
    if not bones[4]:
        # A fluffy tail can be thick enough to pass the area check. End the
        # spine before a narrow join between two wider sections of the mask.
        steps = np.linspace(start, length, 24)
        u, v = np.rint(head + steps[:, None] * axis).astype(int).T
        depth = field[v, u]
        narrow = np.flatnonzero(
            (depth < 0.42 * np.maximum.accumulate(depth))
            & (depth < 0.55 * np.maximum.accumulate(depth[::-1])[::-1])
        )
        if len(narrow):
            length = steps[max(0, narrow[0] - 2)]
            if length - start < 38:
                return None
    ts = np.linspace(start, length, 4)
    cross = np.arange(-80, 81)
    grid = np.rint(
        head + ts[:, None, None] * axis + cross[None, :, None] * side
    ).astype(int)
    u, v = grid.transpose(2, 0, 1)
    inside = (u >= 0) & (u < 257) & (v >= 0) & (v < 257)
    strips = (labels[v.clip(0, 256), u.clip(0, 256)] == label) & inside
    mids = []
    widths = []
    for t, strip in zip(ts, strips):
        if not strip[80]:
            return None
        l = np.logical_and.accumulate(strip[79::-1]).sum()
        r = np.logical_and.accumulate(strip[81:]).sum()
        if l + r < max(21, eye_width * 0.8) or l + r > 147:
            return None
        mids.append(head + t * axis + np.clip((r - l) / 2, -16, 16) * side)
        widths.append((l + r) * 0.25)
    if length < 1.05 * np.median(widths) * 4:
        return None
    # The two bars indicate cross-sections, never hidden limb endpoints.
    for j in (0, 3):
        offset = (mids[1 if j == 0 else 2] - mids[j]) * 0.34
        mids.extend(
            (mids[j] + offset - widths[j] * side, mids[j] + offset + widths[j] * side)
        )
    return ((np.array(mids) - 128.5) / scale + center).round(1).tolist()


def connected(frames, a, b):
    return (
        not any(f.get("trackCut") or f.get("count") != 1 for f in frames[a + 1 : b + 1])
        and frames[a].get("count") == 1
    )


def finish(frames):
    """Require a similar neighbouring axis. Fill short gaps only between anchors."""
    good = [i for i, f in enumerate(frames) if f.get("torso")]
    supported = set()
    for a, b in pairwise(good):
        if frames[b]["t"] - frames[a]["t"] > 0.72 or not connected(frames, a, b):
            continue
        p, q = (np.array(frames[i]["torso"]) for i in (a, b))
        length = min(norm(p[3] - p[0]), norm(q[3] - q[0]))
        if norm(p - q, axis=1).max() > 0.72 * length:
            if b != a + 2 or np.dot(p[3] - p[0], q[3] - q[0]) < 0.9 * norm(
                p[3] - p[0]
            ) * norm(q[3] - q[0]):
                continue
            if norm(p - q, axis=1).max() > 1.05 * length:
                continue
        supported.update((a, b))
        for j in range(a + 1, b):
            f = frames[j]
            u = (f["t"] - frames[a]["t"]) / (frames[b]["t"] - frames[a]["t"])
            f["torso"] = ((1 - u) * p + u * q).round(1).tolist()
            f["torsoInterpolated"] = True
    for i in good:
        if i not in supported:
            frames[i].pop("torso", None)
    # The far end of a fluffy outline can jump onto the tail for a frame.
    # A centered, robust filter keeps the trunk aligned during camera motion.
    smooth = {}
    for i in sorted(supported):
        peers = [
            np.asarray(frames[k]["torso"])
            for k in range(i - 2, i + 3)
            if 0 <= k < len(frames)
            and frames[k].get("torso")
            and abs(frames[i]["t"] - frames[k]["t"]) <= 0.30
            and connected(frames, min(i, k), max(i, k))
        ]
        if len(peers) < 3 or not all(
            0 <= j < len(frames)
            and frames[j].get("torso")
            and connected(frames, min(i, j), max(i, j))
            for j in (i - 1, i + 1)
        ):
            continue
        p = np.array(frames[i]["torso"])
        if any(
            norm(np.array(frames[j]["torso"])[0] - p[0]) > 0.24 * norm(p[3] - p[0])
            for j in (i - 1, i + 1)
        ):
            continue
        middle = np.median(peers, axis=0)
        smooth[i] = (
            (0.21 * p + 0.49 * middle + 0.30 * np.mean(peers, axis=0)).round(1).tolist()
        )
    for i, value in smooth.items():
        frames[i]["torso"] = value


def skeleton_points(frames, video=None):
    """Preserve measured joints. Store estimates separately for display only."""
    # When a rolled face disappears briefly, the mask can still connect
    # the cheek to a foreleg. Avoid using that outline as a whole torso.
    faces = [i for i, f in enumerate(frames) if f.get("face")]
    for a, b in pairwise(faces):
        if (
            frames[a].get("faceTurn")
            and frames[b].get("faceTurn")
            and frames[b]["t"] - frames[a]["t"] <= 2.1
            and connected(frames, a, b)
        ):
            for f in frames[a + 1 : b]:
                if f.get("torso") and not any(f["bones"][3:5]):
                    f.pop("torso")
                    f.pop("torsoInterpolated", None)
    for f in frames:
        if not f.get("bones"):
            continue
        if f.get("faceTurn") and not f["bones"][4]:
            # A rolled close-up can make a cheek and foreleg look like a trunk.
            f.pop("torso", None)
        points = f["bones"].copy()
        estimated = []
        face = face_points(f)
        if face is not None:
            points[:3] = face.round(1).tolist()
        if f.get("torso"):
            for j, k in ((3, 0), (4, 3)):
                if not points[j]:
                    points[j] = f["torso"][k]
                    estimated.append(j)
        if points[4] and not points[3] and face is not None:
            # The neck lies between the head and the tail base in projection.
            center = face[:2].mean(0)
            axis = points[4] - center
            spacing = norm(face[0] - face[1])
            if norm(axis) > 2.05 * spacing:
                points[3] = (
                    (center + axis * min(0.52, 1.12 * spacing / norm(axis)))
                    .round(1)
                    .tolist()
                )
                estimated.append(3)
        f["poseNodes"] = points
        f["inferredJoints"] = estimated
    # Compare both sides of brief gaps relative to the moving subject. Leave
    # unmatched endpoints, long gaps, cuts and ambiguous subjects unresolved.
    for joint in range(3, 17):
        ids = [
            i
            for i, f in enumerate(frames)
            if f.get("poseNodes") and f["poseNodes"][joint]
        ]
        for a, b in pairwise(ids):
            if b <= a + 1 or not connected(frames, a, b):
                continue
            if frames[b]["t"] - frames[a]["t"] > (0.56 if joint in (3, 4) else 0.41):
                continue
            lo, hi = (np.reshape(frames[k]["box"], (2, 2)) for k in (a, b))
            size = min(max(np.ptp(box, axis=0)) for box in (lo, hi))
            p, q = (np.array(frames[k]["poseNodes"][joint]) for k in (a, b))
            if (
                norm(q - p) > 0.29 * size
                or norm((q - p) - (hi - lo).mean(0)) > 0.21 * size
            ):
                continue
            for j in range(a + 1, b):
                row = frames[j]
                u = (row["t"] - frames[a]["t"]) / (frames[b]["t"] - frames[a]["t"])
                location = (1 - u) * p + u * q
                if joint > 4 and row.get("face"):
                    hull = cv2.convexHull(np.float32(row["face"]))
                    if cv2.pointPolygonTest(hull, tuple(location), False) >= 0:
                        continue
                if (
                    joint >= 11
                    and row["poseNodes"][4]
                    and location[1] < row["poseNodes"][4][1] - 0.05 * size
                ):
                    continue
                row["poseNodes"][joint] = location.round(1).tolist()
                row["inferredJoints"].append(joint)
    if video is not None:
        recover(frames, video)
    for row in frames:
        if "poseNodes" not in row:
            continue
        pts = row["poseNodes"]
        # Add two intermediate spine nodes and visible cross-sections. Draw
        # only where both endpoints of the torso are supported.
        extra = [None] * 6
        if pts[3] and pts[4]:
            a, b = np.array(pts[3:5])
            if row.get("torso"):
                t = np.array(row["torso"])
                offset = np.linspace(a - t[0], b - t[3], 4)
                geometry = t[[1, 2, 4, 5, 6, 7]] + offset[[1, 2, 0, 0, 3, 3]]
                geometry[:2] = 0.45 * geometry[:2] + 0.55 * np.linspace(a, b, 4)[1:3]
                extra = geometry.round(1).tolist()
            else:
                extra[:2] = np.linspace(a, b, 4)[1:3].round(1).tolist()
        pts.extend(extra)


def recover(frames, video):
    """Transport a supported trunk through a brief occlusion in either direction."""
    anchors = [
        i
        for i, f in enumerate(frames)
        if f.get("poseNodes") and all(f["poseNodes"][3:5]) and f["count"] == 1
    ]
    jobs = {}
    for i in anchors:
        for step in (1, -1):
            j = i + step
            if (
                not 0 <= j < len(frames)
                or not frames[j].get("poseNodes")
                or all(frames[j]["poseNodes"][3:5])
            ):
                continue
            end = i
            while 0 <= j < len(frames) and abs(frames[j]["t"] - frames[i]["t"]) <= 0.55:
                f = frames[j]
                if (
                    not f.get("poseNodes")
                    or all(f["poseNodes"][3:5])
                    or frames[max(end, j)].get("trackCut")
                ):
                    break
                if f["count"] > 1 and not (f.get("face") and frames[i].get("face")):
                    break
                end = j
                j += step
            if end != i:
                jobs.setdefault(max(i, end), []).append((i, end, step))
    if not jobs:
        return
    # Retain only the short intervals that actually need a second look.
    needed = set()
    for group in jobs.values():
        for i, j, _ in group:
            needed.update(range(min(i, j), max(i, j) + 1))
    cap = cv2.VideoCapture(str(video))
    cache = {}
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = -1
        for k in sorted(needed):
            target = round(frames[k]["t"] * fps)
            adjacent = k - 1 in cache
            while n < target:
                if not cap.grab():
                    return
                n += 1
                if n == target or (
                    adjacent
                    and n
                    == target - round((frames[k]["t"] - frames[k - 1]["t"]) * fps / 2)
                ):
                    ok, image = cap.retrieve()
                    if not ok:
                        return
                    cache[k if n == target else k - 0.5] = view(image)
            for i, end, step in jobs.get(k, []):
                follow(frames, cache, i, end, step)
            cache = {
                j: v
                for j, v in cache.items()
                if frames[k]["t"] - frames[int(j)]["t"] < 0.56
            }
    finally:
        cap.release()


def follow(frames, cache, i, end, step):
    a, b = np.array(frames[i]["poseNodes"][3:5])
    size = max(np.ptp(np.reshape(frames[i]["box"], (2, 2)), axis=0))
    offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) * 0.035 * size
    for j in range(i + step, end + step, step):
        f = frames[j]
        pts = f["poseNodes"]
        if all(pts[3:5]):
            break
        seeds = np.linspace(a, b, 5)[:, None] + offsets
        views = [cache[j - step], cache[j]]
        if j - step * 0.5 in cache:
            views.insert(1, cache[j - step * 0.5])
        mapped = transport(views, seeds.reshape(-1, 2), size)
        delta = (mapped - seeds.reshape(-1, 2)).reshape(5, 5, 2)
        good = np.isfinite(delta[:, :, 0])
        if good.sum() < 10 or good[:2].sum() < 3 or good[-2:].sum() < 3:
            break
        x = np.broadcast_to(np.linspace(0, 1, 5)[:, None], good.shape)[good]
        drift, shift = np.polyfit(x, delta[good], 1)
        if (
            norm(drift) > 0.22 * size
            or np.median(norm(delta[good] - shift - x[:, None] * drift, axis=1))
            > 0.065 * size
        ):
            break
        a, b = a + shift, b + shift + drift
        if any(pts[k] and norm(pts[k] - p) > 0.16 * size for k, p in ((3, a), (4, b))):
            break
        if f["count"] > 1 and norm(a - face_points(f)[:2].mean(0)) > 0.26 * size:
            break
        if not any(pts[:5]) and not f.get("face"):
            break
        for index, p in ((3, a), (4, b)):
            if not pts[index]:
                pts[index] = p.round(1).tolist()
                f["inferredJoints"].append(index)
        f["torsoFlow"] = True


def coat_mask(patch, mask):
    """Recover a connected, blown-out coat inside a detected animal crop."""
    # When all three channels clip, the low-resolution class mask often
    # misses most of a pale animal. Reject fragmented texture and large floors.
    low = patch.min(2)
    high = patch.max(2)
    if (low >= 241).mean() < 0.055:
        return mask
    bright = ((low >= 187) & (high - low <= 49)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    _, labels = cv2.connectedComponents(bright)
    label = labels[128, 128]
    if not label:
        return mask
    component = labels == label
    if not 0.09 < component.mean() < 0.52 or (component & (low >= 241)).mean() < 0.045:
        return mask
    if mask.mean() > 0.08 and (mask & component).sum() < mask.sum() * 0.4:
        return mask
    return component


def anchored_torso(peaks, mask, center, extent):
    """Require a chain of independent head, shoulder and rump evidence."""
    if peaks[4, 2] < 0.19 or peaks[:3, 2].mean() < 0.28:
        return None
    scaled = (peaks[:5, :2] - center) * 257 / extent + 128.5
    head = scaled[:3].mean(0)
    neck, root = scaled[3:5]
    span = norm(root - head)
    if not 102 < span < 253:
        return None
    expected = head + 0.26 * (root - head)
    if peaks[3, 2] < 0.22 or norm(expected - neck) > 36:
        if peaks[:3, 2].mean() < 0.4:
            return None
        neck = expected
    axis = root - neck
    if not 50 < norm(axis) < 193 or (neck - head) @ axis < 0:
        return None
    along = np.linspace(neck, root, 16)
    field = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    x, y = np.rint(along).astype(int).T
    if np.min(along) < 1 or np.max(along) > 255:
        return None
    if (field[y, x] >= 5).mean() < 0.50:
        return None
    # Recenter the axial points on the thick part of the silhouette, limiting
    # corrections so that a curled tail or rug cannot pull them off the trunk.
    side = axis[::-1] * [1, -1] / norm(axis)
    axis_pts = np.linspace(neck, root - 0.06 * axis, 4)
    cross = np.arange(-42, 43)
    xy = np.rint(axis_pts[:, None] + cross[:, None] * side).astype(int)
    u, v = xy.clip(0, 256).transpose(2, 0, 1)
    weights = field[v, u]
    if weights.max(1).min() < 7:
        return None
    shift = np.sum(weights * cross, axis=1) / np.maximum(1, weights.sum(1))
    mids = axis_pts + np.clip(shift, -13, 13)[:, None] * side
    widths = np.clip(weights.max(1) * 0.52, 6, 21)
    points = list(mids)
    for i in [0, 3]:
        points.extend([mids[i] - side * widths[i], mids[i] + side * widths[i]])
    return ((np.array(points) - 128.5) * extent / 257 + center).round(1).tolist()
