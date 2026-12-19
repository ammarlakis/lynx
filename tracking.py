"""Track local patches through decoded frames, bounded by independent observations."""

from itertools import pairwise

import cv2
import numpy as np
from numpy.linalg import norm

PAWS = (7, 10, 13, 16)
# Index pairs follow the APT-36K skeleton.
LIMBS = (
    (3, 5),
    (5, 6),
    (6, 7),
    (3, 8),
    (8, 9),
    (9, 10),
    (4, 11),
    (11, 12),
    (12, 13),
    (4, 14),
    (14, 15),
    (15, 16),
)


def view(image):
    scale = min(1.0, 720 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), small, scale


def transport(frames, points, size):
    """Follow texture forward then back. Reject mismatches in position or colour."""
    if not len(points) or len(frames) < 2:
        return np.full_like(points, np.nan, dtype=float)
    scale = frames[0][2]
    start = (points * scale).astype(np.float32)
    h, w = frames[0][0].shape
    ok = np.isfinite(start).all(1)
    start[~ok] = 0
    p = start.copy()
    window = max(6, min(13, round(size * scale * 0.04)))
    args = {"winSize": (2 * window + 1,) * 2, "maxLevel": 3}
    for prev, nxt in pairwise(frames):
        q, found, error = cv2.calcOpticalFlowPyrLK(prev[0], nxt[0], p, None, **args)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(nxt[0], prev[0], q, None, **args)
        ok &= (found.ravel() != 0) & (valid.ravel() != 0) & (error.ravel() < 27)
        ok &= norm(p - back, axis=1) < max(1.7, 0.008 * size * scale)
        ok &= (q >= 1).all(1) & (q < [w - 1, h - 1]).all(1)
        p = q

    # Compare small patches, allowing more change in lightness than chroma.
    def colors(image, xy):
        a, b = np.mgrid[-2:3, -2:3].reshape(2, -1)
        radius = max(1, round(window / 4))
        x, y = np.rint(xy).astype(int).T
        samples = image[
            (y[:, None] + radius * b).clip(0, h - 1),
            (x[:, None] + radius * a).clip(0, w - 1),
        ]
        return cv2.cvtColor(samples, cv2.COLOR_BGR2LAB).mean(1)

    change = colors(frames[0][1], start) - colors(frames[-1][1], p)
    ok &= norm(change * [0.35, 1, 1], axis=1) < 26
    result = p.astype(float) / scale
    result[~ok] = np.nan
    return result


def anatomy(q, size):
    """Reject duplicate paws, implausible limb lengths and legs on a raised tail."""
    for left, right in ((7, 10), (13, 16)):
        if norm(q[left, :2] - q[right, :2]) < 0.043 * size:
            q[left if q[left, 2] < q[right, 2] else right, 2] = 0
    if q[4, 2] > 0.45:
        for i in range(11, 17):
            if q[i, 1] < q[4, 1] - 0.065 * size:
                q[i, 2] = 0
    for parent, child in LIMBS:
        if (
            min(q[parent, 2], q[child, 2]) > 0.4
            and norm(q[parent, :2] - q[child, :2]) > 0.44 * size
        ):
            q[child if q[parent, 2] >= q[child, 2] else parent, 2] = 0


class Tracker:
    def __init__(self):
        self.last = None
        self.joints = np.full((17, 2), np.nan)
        self.seen = np.full(17, -np.inf)
        self.face = None
        self.face_time = -np.inf
        self.axis = None
        self.axis_time = -np.inf
        self.images = []

    def append(self, image):
        self.images.append(view(image))

    def predict(self, row):
        box = np.reshape(row["box"], (2, 2))
        self.size = max(box[1] - box[0])
        self.t = row["t"]
        prev = self.last
        self.last = row
        frames = self.images
        self.images = frames[-1:]
        self.flow = np.full((17, 2), np.nan)
        self.face_flow = self.tail_flow = None
        if prev is None:
            return
        old = np.reshape(prev["box"], (2, 2))
        dt = self.t - prev["t"]
        self.shift = box.mean(0) - old.mean(0)
        if (
            dt > 0.42
            or norm(self.shift) > 0.55 * self.size
            or not 0.55 < max(old[1] - old[0]) / self.size < 1.85
            or cv2.absdiff(frames[0][0], frames[-1][0]).mean() > 55
        ):
            row["trackCut"] = True
            self.joints[:] = np.nan
            self.seen[:] = -np.inf
            self.face = self.axis = None
            return
        pts = [self.joints]
        if self.face is not None:
            pts.append(self.face)
        if self.axis is not None:
            pts.append(np.linspace(*self.axis, 9))
        tracked = transport(frames, np.vstack(pts), self.size)
        self.flow = tracked[:17]
        if self.face is not None:
            self.face_flow = tracked[17:65]
        if self.axis is not None:
            self.tail_flow = tracked[-9:]

    def body(self, q, face=None):
        # Match weaker detector peaks only where a patch supports the same joint.
        q = q.copy()
        size = self.size
        h, w = self.images[-1][1].shape[:2]
        bounds = np.array([w, h]) / self.images[-1][2]
        margin = np.minimum(q[:, :2], bounds - q[:, :2]).min(axis=1)
        q[margin < 0.012 * size, 2] = 0
        if margin[4] < 0.05 * size:
            q[4, 2] = 0
        anatomy(q, size)
        supported = []
        predicted = []
        rejected = []
        # A left/right swap is common when legs overlap. Keep the assignment
        # that agrees with both tracked paws only when there is a clear margin.
        for a, b in ((7, 10), (13, 16)):
            predicted_pair = self.flow[[a, b]]
            if not np.isfinite(predicted_pair).all() or min(q[a, 2], q[b, 2]) < 0.48:
                continue
            costs = norm(predicted_pair[:, None] - q[[a, b], :2], axis=2)
            if (
                costs.trace() - costs[:, ::-1].trace() > 0.13 * size
                and max(costs[0, 1], costs[1, 0]) < 0.09 * size
            ):
                if (
                    min(q[a - 1, 2], q[b - 1, 2]) > 0.48
                    and norm(q[a - 1, :2] - q[b, :2]) + norm(q[b - 1, :2] - q[a, :2])
                    > norm(q[a - 1, :2] - q[a, :2])
                    + norm(q[b - 1, :2] - q[b, :2])
                    + 0.06 * size
                ):
                    continue
                q[[a, b]] = q[[b, a]]
                self.last.setdefault("swappedPaws", []).extend([a, b])
        for i in range(17):
            flow = self.flow[i]
            valid = np.isfinite(flow).all()
            old = self.joints[i]
            if not np.isfinite(old).all():
                continue
            guess = flow if valid else old + self.shift
            residual = norm(q[i, :2] - guess) / size
            dt = self.t - self.seen[i]
            limit = (0.16 if i in PAWS else 0.115) + min(
                0.10, (self.t - self.previous_time) * 0.35
            )
            if not valid:
                limit += 0.08
            # At a crossing an optical-flow patch may attach to the
            # opposite leg. A complete high-scoring chain is stronger
            # evidence than that one patch if its parent is still nearby.
            if i >= 5 and q[i, 2] > 0.60:
                start = 5 + 3 * ((i - 5) // 3)
                leg = q[start : start + 3]
                if (
                    min(leg[:, 2]) > 0.52
                    and norm(np.diff(leg[:, :2], axis=0), axis=1).max() < 0.30 * size
                    and norm(leg[0, :2] - q[3 if i < 11 else 4, :2]) < 0.3 * size
                ):
                    limit += 0.15
            if residual > limit:
                if q[i, 2] > 0.48:
                    rejected.append(i)
                q[i, 2] = 0
            elif (
                valid
                and residual < (0.105 if i in PAWS else 0.085)
                and q[i, 2] >= 0.27
                and dt <= 0.55
            ):
                if q[i, 2] <= 0.48:
                    supported.append(i)
                # Detector stays authoritative when confident or moving quickly.
                weight = 0.25 if q[i, 2] > 0.65 else 0.48
                q[i, :2] = q[i, :2] * (1 - weight) + flow * weight
                q[i, 2] = max(0.5, q[i, 2])
            if valid and q[i, 2] <= 0.48 and dt <= 0.28 and i >= 3:
                q[i] = [*flow, 0.49]
                predicted.append(i)
        anatomy(q, size)
        if q[4, 2] <= 0.48:
            # A floating hind paw near the far edge often belongs to a tail.
            for hip in (11, 14):
                if q[hip, 2] <= 0.48:
                    q[hip : hip + 3, 2] = 0
        for hip in (11, 14):
            if max(q[hip : hip + 2, 2]) < 0.36 and q[hip + 2, 2] < 0.72:
                q[hip + 2, 2] = 0
        if (
            q[3, 2] > 0.48
            and q[4, 2] > 0.48
            and norm(q[3, :2] - q[4, :2]) < 0.3 * size
            and not np.any(q[[7, 10], 2] > 0.48)
        ):
            q[3, 2] = 0
        if face is not None:
            hull = cv2.convexHull(face.astype(np.float32))
            for i in (6, 7, 9, 10, 12, 13, 15, 16):
                if (
                    cv2.pointPolygonTest(hull, tuple(q[i, :2].astype(float)), False)
                    >= 0
                ):
                    q[i, 2] = 0
        if rejected:
            self.last["rejectedJoints"] = rejected
        if supported:
            self.last["supportedJoints"] = [i for i in supported if q[i, 2] > 0.48]
        if predicted:
            self.last["trackedJoints"] = [i for i in predicted if q[i, 2] > 0.48]
        return q

    def remember(self, bones):
        self.previous_time = self.t
        for i, p in enumerate(bones):
            self.joints[i] = p if p else np.nan
            if (
                p
                and i not in self.last.get("trackedJoints", [])
                and i not in self.last.get("supportedJoints", [])
            ):
                self.seen[i] = self.t

    def check_face(self, p):
        if self.face_flow is None or p is None or self.t - self.face_time > 1.3:
            return False
        d = norm(p[[4, 5]].mean(0) - p[[8, 9]].mean(0))
        errors = norm(self.face_flow - p, axis=1)
        # Both eye regions and the nose must agree with the new regression.
        return (
            np.count_nonzero(errors < 0.25 * d) >= 21
            and np.count_nonzero(errors[4:8] < 0.24 * d) >= 2
            and np.count_nonzero(errors[8:12] < 0.24 * d) >= 2
            and errors[16] < 0.26 * d
        )

    def update_face(self, p, direct):
        self.face = p
        if direct:
            self.face_time = self.t
        elif p is not None:
            self.last["faceSupported"] = True

    def tail(self, axis, bones, w, h):
        flow = self.tail_flow
        self.axis = None
        if axis:
            self.axis = np.array(axis, dtype=float)
            # Follow an interior section. Silhouette edges often include floor
            # pixels and would anchor the tracked end to the background.
            self.axis[1] = 0.78 * self.axis[1] + 0.22 * self.axis[0]
            self.axis_time = self.t
        elif (
            flow is not None
            and self.t - self.axis_time <= 0.55
            and self.last["count"] == 1
        ):
            good = np.isfinite(flow).all(1)
            if good.sum() < 6 or not good[:2].any() or not good[-2:].any():
                return
            x = np.linspace(0, 1, 9)
            slope, origin = np.polyfit(x[good], flow[good], 1)
            end = origin + slope
            if (
                np.median(norm(flow[good] - origin - x[good, None] * slope, axis=1))
                > 0.035 * self.size
            ):
                return
            if (
                not 0.12 * self.size < norm(slope) < 0.85 * self.size
                or min(*end, w - end[0], h - end[1]) < 0.025 * self.size
            ):
                return
            if bones[4] and norm(origin - bones[4]) > 0.11 * self.size:
                return
            box = np.reshape(self.last["box"], (2, 2))
            if np.any(end < box[0] - 0.02 * self.size) or np.any(
                end > box[1] + 0.02 * self.size
            ):
                return
            self.axis = np.array([origin, end])
            self.last["tailTracked"] = True
        if self.axis is not None:
            self.last["tailAxis"] = self.axis.round(1).tolist()


def prune_occlusions(records):
    """Hide unconnected limbs, and joints projected onto the face or tail."""
    for i, row in enumerate(records):
        bones = row.get("bones")
        if not bones:
            continue
        scale = max(np.ptp(np.reshape(row["box"], (2, 2)), axis=0))
        if row.get("face"):
            hull = cv2.convexHull(np.float32(row["face"]))
            for joint in (5, 8):
                p = bones[joint]
                if p and cv2.pointPolygonTest(hull, tuple(p), True) > -0.015 * scale:
                    bones[joint] = None
        for hip in (11, 14):
            knee, paw = hip + 1, hip + 2
            if (
                bones[hip]
                and bones[knee]
                and not bones[paw]
                and bones[knee][1] < bones[hip][1] - 0.05 * scale
            ):
                bones[hip] = bones[knee] = None
            if bones[paw] and not bones[hip] and not bones[knee]:
                neighbors = records[max(0, i - 1) : i + 2]
                if not any(
                    f is not row
                    and f.get("bones")
                    and f["bones"][paw]
                    and abs(f["t"] - row["t"]) < 0.3
                    and norm(np.subtract(bones[paw], f["bones"][paw])) < 0.23 * scale
                    for f in neighbors
                ):
                    bones[paw] = None
        for key in ("trackedJoints", "supportedJoints"):
            if key in row:
                row[key] = [j for j in row[key] if bones[j]]


def refine_postures(records):
    """Use a short window of actual paw movement for a walking hypothesis."""
    for i, row in enumerate(records):
        if not row.get("bones"):
            continue
        region = []
        for j in range(max(0, i - 3), min(len(records), i + 4)):
            f = records[j]
            if not f.get("bones") or abs(f["t"] - row["t"]) > 0.46:
                continue
            if any(
                g.get("trackCut") or not g.get("count")
                for g in records[min(i, j) + 1 : max(i, j) + 1]
            ):
                continue
            region.append(f)
        # Compare the paws to each other, so panning alone cannot make a step.
        offsets = []
        for f in region:
            p = f["bones"]
            if (
                not p[7]
                or not p[10]
                or any(k in f.get("trackedJoints", []) for k in (7, 10))
            ):
                continue
            extent = max(np.ptp(np.reshape(f["box"], (2, 2)), axis=0))
            offsets.append(np.subtract(p[7], p[10]) / extent)
        bones = row["bones"]
        if (
            len(offsets) >= 3
            and row.get("movement") == "moving"
            and bones[4]
            and (bones[7] or bones[10])
            and row["posture"] not in ("sit", "low")
            and sum(f.get("posture") in ("level", "stand") for f in region) >= 2
            and norm(np.ptp(offsets, axis=0)) > 0.16
        ):
            row["stepping"] = True
    for row in records:
        if row.get("stepping"):
            row["posture"] = "walk"
