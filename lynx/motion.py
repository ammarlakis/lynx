"""Frame-accurate framing and visibility envelopes for the viewer and encoder."""

import itertools

import numpy as np

FPS = 30


def blur(data, seconds):
    rad = max(1, round(3 * seconds * FPS))
    kernel = np.exp(-0.5 * (np.arange(-rad, rad + 1) / (seconds * FPS)) ** 2)
    return np.convolve(np.pad(data, rad, mode="edge"), kernel / kernel.sum(), "valid")


def camera(boxes):
    x, y, X, Y = boxes.T
    return np.column_stack(
        (
            (x + X) / 2,
            (y + Y) / 2,
            np.log(np.minimum(538 / np.maximum(X - x, 1), 443 / np.maximum(Y - y, 1))),
        )
    )


def envelope(target, signal):
    # Avoid a pull-back for a single dropped sample, without pretending a
    # landmark was detected there. Geometry fades on a separate short ramp.
    mix = blur(signal, 0.23)
    mix = np.clip((mix - 0.02) / 0.96, 0, 1)
    mix = (mix * mix * (3 - 2 * mix))[:, None]
    return mix * target


def bridge(frames):
    """Fill at most 280 ms from compatible detections. Never alter measurements."""
    changes = {}
    good = [i for i, f in enumerate(frames) if f.get("face")]
    for a, b in itertools.pairwise(good):
        if any(
            f.get("trackCut") or not f.get("count", 1) for f in frames[a + 1 : b + 1]
        ):
            continue
        if b == a + 1 or frames[b]["t"] - frames[a]["t"] > 0.421:
            continue
        p, q = [np.array(frames[i]["face"]) for i in [a, b]]
        width = min(np.ptp(p, axis=0).max(), np.ptp(q, axis=0).max())
        if np.max(np.linalg.norm(p - q, axis=1)) > 0.55 * width:
            continue
        for j in range(a + 1, b):
            if "box" not in frames[j]:
                continue
            changes[str(j)] = (p + (q - p) * ((j - a) / (b - a))).round(1).tolist()
    return changes


def display_frames(records, keys):
    return [
        dict(f, face=keys["bridges"][str(i)]) if str(i) in keys["bridges"] else f
        for i, f in enumerate(records)
    ]


def stable(signal):
    """Require a sustained acquisition and ride through brief dropouts."""
    out = signal.copy()

    def runs(v):
        return np.flatnonzero(np.diff(np.r_[False, v, False].astype(int))).reshape(
            -1, 2
        )

    for i, j in runs(out == 0):
        if i and j < len(out) and j - i <= 18:
            out[i:j] = 1
    for i, j in runs(out == 1):
        if j - i < 16 and len(out) >= 16:
            out[i:j] = 0
    return out


def timeline(report):
    bridges = bridge(report["frames"])
    frames = display_frames(report["frames"], {"bridges": bridges})
    ts = np.array([r["t"] for r in frames])
    times = np.arange(max(1, round(report["duration"] * FPS))) / FPS
    index = np.interp(times, ts, np.arange(len(ts)))
    a = index.astype(int)
    b = np.minimum(a + 1, len(ts) - 1)
    frac = index - a
    closest = np.where(frac < 0.5, a, b)
    full = np.array([0, 0, report["width"], report["height"]], float)

    def path(key):
        ids = [i for i, f in enumerate(frames) if key in f]
        found = np.array([key in r for r in frames])
        on = found[closest].astype(float)
        if not ids:
            return np.tile(full, (len(times), 1)), on, on
        boxes = []
        for i in ids:
            p = np.array(frames[i][key]).reshape(-1, 2)
            boxes.append(np.r_[p.min(0), p.max(0)])
        raw = np.array(boxes)
        # Work only in source space. A centered filter avoids lag on playback
        # and produces identical framing when seeking backwards.
        coords = np.stack(
            [
                blur(np.interp(times, ts[ids], col), 0.09 if key == "face" else 0.135)
                for col in raw.T
            ],
            axis=1,
        )
        # Begin fading before a landmark is no longer available.
        ramp = 8
        padded = np.pad(on, (ramp, ramp), mode="edge")
        dist = np.zeros(len(times))
        for i in range(ramp):
            dist += np.min(
                np.lib.stride_tricks.sliding_window_view(
                    padded[ramp - i : ramp + len(times) + i], 2 * i + 1
                ),
                axis=1,
            )
        alpha = (1 - np.cos(np.pi * dist / ramp)) / 2
        return coords, on, alpha

    box, seen, opacity = path("box")
    head, faces, face_alpha = path("face")
    wide = camera(full[None])
    torso = wide + envelope(camera(box) - wide, stable(seen))
    focus = envelope(np.ones((len(times), 1)), stable(faces))[:, 0]
    auto = torso + (camera(head) - torso) * focus[:, None]
    # Smooth log-space zoom independently from the pan. A tiny distant face
    # can otherwise cause a sudden magnification when the cat turns.
    auto[:, 2] = blur(auto[:, 2], 0.14)
    torso[:, 2] = blur(torso[:, 2], 0.14)
    face_alpha *= np.minimum(1, focus * 1.35)
    # Discontinuities should not interpolate unrelated subjects.
    cuts = np.zeros(len(frames), dtype=bool)
    for k, (p, q) in enumerate(itertools.pairwise(frames)):
        if "box" not in p or "box" not in q:
            continue
        u, v = (np.array(r["box"]).reshape(2, 2) for r in (p, q))
        cuts[k] = q.get("trackCut", False) or np.linalg.norm(
            (u - v).mean(0)
        ) > 0.58 * max(np.ptp(u, axis=0).max(), np.ptp(v, axis=0).max())
        if cuts[k]:
            dim = np.minimum(1, abs(times - (ts[k] + ts[k + 1]) / 2) / 0.14)
            opacity *= dim
            face_alpha *= dim
    index = np.where(cuts[a], closest, index)
    tail_visible = np.array(
        ["tailAxis" in row or "tailEstimate" in row for row in frames]
    )[closest]
    tail_alpha = blur(tail_visible.astype(float), 0.065) * tail_visible * opacity
    # Shared 30 Hz render keys. Camera triples are centre x, centre y, log zoom.
    return {
        "bridges": bridges,
        "focus": focus.round(4).tolist(),
        "auto": auto.round(5).tolist(),
        "body": torso.round(5).tolist(),
        "box": box.round(2).tolist(),
        "visible": opacity.round(4).tolist(),
        "tail": tail_alpha.round(4).tolist(),
        "face": face_alpha.round(4).tolist(),
        "sample": index.round(5).tolist(),
    }


def between(frames, index, key):
    a = int(index)
    b = min(a + 1, len(frames) - 1)
    blend = index - a
    left = frames[a].get(key)
    right = frames[b].get(key)
    if left is None or right is None:
        return frames[b if blend >= 0.5 else a].get(key)
    return [
        ((1 - blend) * np.array(x) + blend * np.array(y)).tolist()
        if x is not None and y is not None
        else (y if blend >= 0.5 else x)
        for x, y in zip(left, right)
    ]
