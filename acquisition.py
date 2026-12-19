"""Use observations on both sides of a detector dropout to reacquire a single cat."""

from itertools import pairwise

import cv2
import numpy as np


def unrotate(points, shape, turns):
    """Map points from a counterclockwise quarter-turn view to the source."""
    h, w = shape[:2]
    x, y = np.asarray(points).T
    return np.column_stack(
        ((x, y), (w - 1 - y, x), (w - 1 - x, h - 1 - y), (y, h - 1 - x))[turns % 4]
    )


def overlap(left, right):
    a, b, _ = left
    c, d, _ = right
    common = np.prod(np.maximum(0, np.minimum(b, d) - np.maximum(a, c)))
    return common / max(1, np.prod(b - a) + np.prod(d - c) - common)


def associate(direct, weak, cuts, dt):
    """Weak animal proposals cannot start tracks or cross cuts or multiple cats."""
    result = direct.copy()
    sources = [None] * len(result)
    for step in (1, -1):
        anchor = None
        for i in range(len(result)) if step == 1 else reversed(range(len(result))):
            if direct[i]:
                anchor = i if len(direct[i]) == 1 else None
                continue
            j = i - step
            if (
                anchor is None
                or abs(anchor - i) * dt > 1.5
                or cuts[max(i, j)]
                or not result[j]
            ):
                anchor = None
                continue
            previous = result[j][0]
            options = [(overlap(previous, box), box) for box in weak[i]]
            if not options:
                anchor = None
                continue
            score, box = max(options, key=lambda o: o[0])
            if score < (0.50 if box[2] < 0.04 else 0.32):
                anchor = None
                continue
            if not result[i] or score > overlap(previous, result[i][0]):
                result[i] = [box]
                sources[i] = "adjacent"
    # Only use a short, bracketed box as a search window. Pose, mask and
    # facial landmarks are still measured from the actual image at that time.
    for a, b in pairwise([i for i, boxes in enumerate(result) if boxes]):
        if b <= a + 1 or (b - a) * dt > 0.56 or any(cuts[a + 1 : b + 1]):
            continue
        if (
            len(result[a]) != 1
            or len(result[b]) != 1
            or overlap(result[a][0], result[b][0]) < 0.42
        ):
            continue
        lo, hi, _ = result[a][0]
        u, v, _ = result[b][0]
        for j in range(a + 1, b):
            t = (j - a) / (b - a)
            result[j] = [(lo + (u - lo) * t, hi + (v - hi) * t, 0.0)]
            sources[j] = "bracketed"
    return list(zip(result, sources))


def locate(models, video, total, step, fps, progress):
    cap = cv2.VideoCapture(str(video))
    direct, weak, cuts, orientation = [], [], [], []
    last = None
    try:
        for i in range(total):
            if not cap.grab():
                break
            if i % step:
                continue
            ok, image = cap.retrieve()
            if not ok:
                break
            progress(12 + int(18 * i / total))
            tiny = cv2.resize(image, (64, 40), interpolation=cv2.INTER_AREA)
            cuts.append(last is None or cv2.absdiff(last, tiny).mean() > 50)
            last = tiny
            candidates = []
            boxes = models.detect(image, alternates=candidates)
            retry = None
            if not boxes:
                # The network is biased towards upright animals. Vary the
                # search direction across adjacent misses to bound CPU costs.
                turns = (3, 2, 1)[len(direct) % 3]
                found = models.detect(np.rot90(image, turns))
                if found:
                    retry = "rotated"
                    for a, b, s in found:
                        p = unrotate([a, b], image.shape, turns)
                        boxes.append((p.min(0).clip(0), p.max(0), s))
            direct.append(boxes)
            orientation.append(retry)
            weak.append(candidates)
    finally:
        cap.release()
    matches = associate(direct, weak, cuts, step / fps)
    return [
        (boxes, source or retry) for (boxes, source), retry in zip(matches, orientation)
    ]
