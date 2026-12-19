"""Local video inference. All coordinates in the decoded frame, in pixels."""

import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt
from ai_edge_litert.interpreter import Interpreter

from lynx import limbs, skeleton, tail
from lynx.acquisition import locate, unrotate
from lynx.calls import detect_calls
from lynx.tracking import Tracker, prune_occlusions, refine_postures

rt.disable_telemetry_events()
cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def lite(name):
    model = Interpreter(model_path=str(MODELS / (name + ".tflite")), num_threads=3)
    model.allocate_tensors()
    inp = model.get_input_details()[0]["index"]
    out = model.get_output_details()[0]["index"]

    def run(x):
        model.set_tensor(inp, np.ascontiguousarray(x, dtype="float32"))
        model.invoke()
        return model.get_tensor(out)[0]

    return run


def onnx(name):
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    net = rt.InferenceSession(
        str(MODELS / (name + ".onnx")),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    key = net.get_inputs()[0].name
    return lambda x: net.run(
        None, {key: np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype="float32")}
    )[0][0]


def rect(image, center, extent, w, h, color=0):
    scale = np.array([w, h]) / extent
    matrix = np.column_stack([np.diag(scale), [w / 2, h / 2] - center * scale])
    return cv2.warpAffine(image, matrix, (w, h), borderValue=(color,) * 3)


class Models:
    def __init__(self, *, with_face=False):
        self.det = onnx("yolox")
        self.pose = onnx("pose")
        self.segment = lite("deeplab")
        self.loc = lite("cat_face_localizer") if with_face else None
        self.land = lite("cat_face_landmarks_full") if with_face else None
        self.audio = lite("yamnet")
        self.grid = np.vstack(
            [
                np.column_stack(
                    [
                        np.indices((416 // s, 416 // s))[::-1].reshape(2, -1).T,
                        np.full((416 // s) ** 2, s),
                    ]
                )
                for s in (8, 16, 32)
            ]
        )

    def detect(self, image, *, alternates=None):
        h, w = image.shape[:2]
        ratio = 416 / max(h, w)
        x = np.full((416, 416, 3), 114, np.uint8)
        scaled = cv2.resize(image, (max(1, int(w * ratio)), max(1, int(h * ratio))))
        x[: len(scaled), : scaled.shape[1]] = scaled
        raw = self.det(x)
        scores = raw[:, 4] * raw[:, 20]
        out = []
        # Keep low cat scores only for association with a nearby cat.
        # A quadruped can alternate between adjacent COCO classes in profile.
        animal = raw[:, 4] * raw[:, 21]
        order = np.argsort(-scores)
        if alternates is not None and scores[order[0]] < 0.18:
            order = np.argsort(-np.maximum(scores, animal))
        for i in order[:30]:
            weak = scores[i] < 0.18
            if weak and (
                alternates is None
                or scores[order[0]] >= 0.18
                or (scores[i] < 0.045 and animal[i] < 0.18)
            ):
                continue
            center = (raw[i, :2] + self.grid[i, :2]) * self.grid[i, 2] / ratio
            size = np.exp(raw[i, 2:4]) * self.grid[i, 2] / ratio
            lo = np.maximum(center - size / 2, 0)
            hi = np.minimum(center + size / 2, [w, h])
            if min(hi - lo) < 24:
                continue
            dest = alternates if weak else out
            if any(
                np.prod(np.maximum(0, np.minimum(b, hi) - np.maximum(a, lo)))
                > 0.55 * min(np.prod(hi - lo), np.prod(b - a))
                for a, b, _ in dest
            ):
                continue
            dest.append((lo, hi, float(scores[i])))
        return out

    def body(self, image, lo, hi):
        center = (lo + hi) / 2
        ext = np.array([0.75, 1]) * max((hi - lo) / [0.75, 1]) * 1.15
        rgb = rect(image, center, ext, 192, 256, 114)[:, :, ::-1]
        maps = self.pose((rgb - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375])
        k, h, w = maps.shape
        idx = maps.reshape(k, -1).argmax(1)
        p = np.stack([idx % w, idx // w], axis=1)
        xy = (p / [w, h] - 0.5) * ext + center
        return np.column_stack([xy, maps.max((1, 2))])

    def face(self, image, lo, hi):
        if self.loc is None:
            return None
        center = (lo + hi) / 2
        size = max(hi - lo)
        rgb = rect(image, center, size, 224, 224)[:, :, ::-1]
        # Order the two predicted corners independently for each axis.
        a, b = (
            np.sort(self.loc(rgb[None] / 255.0).reshape(2, 2), axis=0) - 0.5
        ) * size + center
        ext = (b - a) * 1.2
        mid = (a + b) / 2
        if min(ext) < 25 or max(ext) > size * 1.35:
            return None
        rgb = rect(image, mid, ext, 384, 384)[:, :, ::-1]
        return (self.land(rgb[None] / 255.0).reshape(-1, 2) - 0.5) * ext + mid


norm = np.linalg.norm


def expression(p, q, *, supported=False):
    """Reject collapsed outlines and disagreements between independent models."""
    if p is None or not np.isfinite(p).all():
        return {}
    left, right = p[[4, 5]].mean(0), p[[8, 9]].mean(0)
    d = norm(right - left)
    if d < 14 or right[0] - left[0] < 0.45 * d:
        return {}
    agreement = norm(q[:3, :2] - [right, left, p[16]], axis=1).mean() / d
    if not supported and (agreement > 0.47 or q[:3, 2].mean() < 0.34):
        return {}
    if not 0.13 < norm(p[14] - p[15]) / d < 0.62 or p[16, 1] < (right[1] + left[1]) / 2:
        return {}
    if max(norm(p[4] - p[5]), norm(p[8] - p[9])) > 0.82 * d:
        return {}
    gap = norm(p[17] - p[0]) / d
    if gap > 0.72:
        return {}
    aperture = (norm(p[6] - p[7]) + norm(p[10] - p[11])) / (
        norm(p[4] - p[5]) + norm(p[8] - p[9])
    )

    def ear(tip, base):
        x, y = p[tip] - p[base].mean(0)
        return round(math.degrees(math.atan2(abs(x), -y)))

    return {
        "face": p.round(1).tolist(),
        "tilt": round(math.degrees(math.atan2(left[1] - right[1], right[0] - left[0]))),
        "ears": [ear(24, [22, 26]), ear(29, [27, 31])],
        "gap": round(float(gap), 3),
        "aperture": round(float(aperture), 3),
        "eyes": "narrow" if aperture < 0.48 else "wide" if aperture > 0.76 else "open",
    }


def rolled_face(models, image, lo, hi, prior, tracker):
    """Retry a rolled head in an upright crop, then restore source coordinates."""
    for turn in dict.fromkeys((prior, 3, 2, 1)):
        if not turn:
            continue
        rotated = np.rot90(image, turn)
        pts = unrotate([lo, hi], rotated.shape, -turn)
        a, b = pts.min(0), pts.max(0)
        # Reuse the last head orientation, but never its measurements.
        rq = models.body(rotated, a, b)
        if turn != prior and (rq[:3, 2].mean() < 0.48 or min(rq[:2, 2]) < 0.31):
            continue
        candidate = models.face(rotated, a, b)
        if candidate is None:
            continue
        d = norm(candidate[[4, 5]].mean(0) - candidate[[8, 9]].mean(0))
        if d < max(0.09 * max(hi - lo), 20):
            continue
        p = unrotate(candidate, image.shape, turn)
        if not ((p[:18] >= 0).all() and (p[:18] < image.shape[1::-1]).all()):
            continue
        face = expression(candidate, rq)
        direct = bool(face)
        if not direct and tracker.check_face(p):
            face = expression(candidate, rq, supported=True)
        if not face:
            continue
        # Ear offsets are measured relative to the upright view. Preserve
        # left-to-right screen ordering after reversing the rotation.
        if p[24, 0] > p[29, 0]:
            face["ears"].reverse()
        face.update(
            face=p.round(1).tolist(),
            faceTurn=turn,
            tilt=(face["tilt"] - 90 * turn + 180) % 360 - 180,
        )
        return p, face, direct
    return None, {}, False


def posture(q, lo, hi):
    # APT-36K: neck, tail root, forepaws and hind paws.
    pts = [
        v[:2]
        if v[2] > 0.48 and np.all(v[:2] >= lo - 8) and np.all(v[:2] <= hi + 8)
        else None
        for v in q
    ]
    bones = [None if p is None else p.round(1).tolist() for p in pts]
    neck, root = pts[3:5]
    pose = "partial"
    fore = [pts[k] for k in [7, 10] if pts[k] is not None]
    rear = [pts[k] for k in [13, 16] if pts[k] is not None]
    if neck is not None and root is not None:
        length = norm(neck - root)
        if length > 0.20 * max(hi - lo):
            pose = "raised" if root[1] - neck[1] > 0.55 * length else "level"
            if fore and rear:
                height = np.mean(fore + rear, axis=0)[1] - (neck[1] + root[1]) / 2
                if height < 0.34 * length:
                    pose = "low"
                elif (
                    pose == "raised"
                    and np.mean(rear, axis=0)[1] - root[1] < 0.35 * length
                ):
                    pose = "sit"
                elif height > 0.55 * length:
                    pose = "stand"
    return bones, pose


def vision(models, video, progress):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("decode")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / 8), math.ceil(total / 1500))
    records = []
    tracker = Tracker()
    previous = None
    last = None
    try:
        detections = locate(models, video, total, step, fps, progress)
        for i in range(total):
            if not cap.grab():
                break
            if i % step and (step > 12 or i % 2 or last is None):
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            tracker.append(image)
            if i % step:
                continue
            if len(records) >= len(detections):
                break
            progress(30 + int(56 * i / max(1, total)))
            t = round(i / fps, 4)
            rec = {"t": t}
            records.append(rec)
            cats, source = detections[len(records) - 1]
            if source:
                rec["recovered"] = source
            if (
                not cats
                and last
                and last["count"] == 1
                and not last.get("bodyRecrop")
                and t - last["t"] < 0.4
            ):
                # Retry once at the previous subject scale, requiring overlap.
                a, b = np.reshape(last["box"], (2, 2))
                lo, hi = np.clip(
                    [a - (b - a) * 0.32, b + (b - a) * 0.32], 0, image.shape[1::-1]
                ).astype(int)
                for u, v, score in models.detect(image[lo[1] : hi[1], lo[0] : hi[0]]):
                    u, v = u + lo, v + lo
                    overlap = np.prod(
                        np.maximum(0, np.minimum(b, v) - np.maximum(a, u))
                    )
                    if score >= 0.4 and overlap > 0.45 * max(
                        np.prod(b - a), np.prod(v - u)
                    ):
                        cats.append((u, v, score))
                        rec["bodyRecrop"] = True
            rec["count"] = len(cats)
            if not cats:
                tracker = Tracker()
                previous = None
                last = None
                continue

            def rank(cat, previous=previous):
                a, b, conf = cat
                return (
                    conf
                    * math.sqrt(np.prod(b - a))
                    / (
                        1
                        + (
                            0
                            if previous is None
                            else norm(previous - (a + b) / 2) / max(b - a)
                        )
                    )
                )

            lo, hi, conf = max(cats, key=rank)
            previous = (lo + hi) / 2
            rec.update(
                box=np.r_[lo, hi].round(1).tolist(),
                score=round(conf, 3),
            )
            tracker.predict(rec)
            q = models.body(image, lo, hi)
            p = models.face(image, lo, hi)
            face = expression(p, q)
            direct = bool(face)
            if not direct and tracker.check_face(p):
                face = expression(p, q, supported=True)
            # A large body crop sometimes localizes on fur or the tail. Retry
            # around the head only when the independent pose model sees eyes.
            span = norm(q[0, :2] - q[1, :2])
            if not face and 14 < span < 0.36 * max(hi - lo) and min(q[:2, 2]) > 0.44:
                center = q[:3, :2].mean(0)
                p = models.face(image, center - 2.1 * span, center + 2.1 * span)
                face = expression(p, q)
                if face:
                    rec["faceRecrop"] = True
                    direct = True
            if not face and models.loc is not None and max(hi - lo) >= 95:
                prior = (
                    last.get("faceTurn") if last and not rec.get("trackCut") else None
                )
                if prior or (len(records) % 2 == 0 and min(q[3:5, 2]) < 0.50):
                    p, face, direct = rolled_face(models, image, lo, hi, prior, tracker)
            tracker.update_face(p if face else None, direct)
            rec.update(face)
            filtered = tracker.body(q, p if face else None)
            bones, pose = posture(filtered, lo, hi)
            tracker.remember(bones)
            rec.update(bones=bones, posture=pose)
            if len(cats) == 1:
                extent = 1.13 * max(hi - lo)
                patch = rect(image, previous, extent, 257, 257, 114)
                classes = models.segment(patch[None, :, :, ::-1] / 127.5 - 1).argmax(-1)
                cat_mask = classes == 8
                mask = cat_mask
                if mask.mean() < 0.06 and (classes == 12).mean() > 0.06:
                    # Use only the component through the animal's torso.
                    _, components = cv2.connectedComponents(
                        (classes == 12).astype("uint8")
                    )
                    label = components[128, 128]
                    if label:
                        mask = mask | (components == label)
                        rec["animalMask"] = True
                mask = skeleton.coat_mask(patch, mask)
                limbs.capture(rec, q, patch, mask, image.shape[1::-1])
                trunk = skeleton.torso(rec, mask, previous, extent)
                if not trunk and not face and mask.mean() > 0.07:
                    trunk = skeleton.anchored_torso(q, mask, previous, extent)
                if (
                    trunk
                    and not face.get("faceTurn")
                    and not (
                        face
                        and norm(p[[4, 5]].mean(0) - p[[8, 9]].mean(0))
                        > 0.21 * max(hi - lo)
                    )
                ):
                    rec["torso"] = trunk
                anchors = bones.copy()
                if q[4, 2] > 0.48 and bones[4]:
                    anchors[4] = q[4, :2].round(1).tolist()
                # Only the original cat mask can support a behavioral reading.
                axis = tail.estimate(image, anchors, previous, extent, cat_mask)
                tracker.tail(axis, bones, image.shape[1], image.shape[0])
            else:
                tracker.axis = None
            rec["motion"] = "unknown"
            if last and not rec.get("trackCut"):
                a = np.array(last["box"]).reshape(2, 2)
                offset = norm(previous - a.mean(0)) / max(hi - lo)
                pairs = [
                    norm(np.subtract(k, j))
                    for k, j in zip(bones[3:], last["bones"][3:])
                    if k and j
                ]
                delta = max(
                    offset, np.median(pairs) / max(hi - lo) if len(pairs) >= 4 else 0
                )
                speed = delta / (t - last["t"])
                rec["motion"] = (
                    "moving" if speed > 0.19 else "shift" if speed > 0.077 else "steady"
                )
            last = rec
    finally:
        cap.release()
    if not records:
        raise ValueError("decode")
    for i, r in enumerate(records):
        if "box" not in r:
            continue
        region = records[max(0, i - 2) : i + 3]
        motions = [
            a["motion"] for a in region if a.get("motion") not in [None, "unknown"]
        ]
        if motions:
            r["movement"] = sorted(motions, key=["steady", "shift", "moving"].index)[
                len(motions) // 2
            ]
        if "face" in r:
            r["earPose"] = [
                "upright" if ang < 34 else "out" if ang < 68 else "sideways"
                for ang in r["ears"]
            ]
            r["mouth"] = "open" if r["gap"] > 0.105 else "closed"
            r["state"] = (
                "mouthOpen"
                if r["mouth"] == "open"
                else "squint"
                if r["eyes"] == "narrow"
                else "attentive"
                if r["eyes"] == "wide"
                else "tilted"
                if abs(r["tilt"]) > 10
                else "watching"
            )
        else:
            r["state"] = "movement" if r.get("movement") == "moving" else "partial"
    refine_postures(records)
    tail.stabilize(records)
    prune_occlusions(records)
    skeleton.finish(records)
    skeleton.skeleton_points(records, video)
    limbs.estimate(records)
    return records, step / fps


def sound(models, samples, records, dt, directory, progress, *, voters=None):
    # 50 ms Hann windows, 20 ms hop. Analyse in chunks to bound peak memory.
    from numpy.lib.stride_tricks import sliding_window_view

    x = np.pad(samples, (400, 400))
    chunks = sliding_window_view(x, 800)[::320]
    spec = []
    wave = []
    for start in range(0, len(chunks), 1000):
        v = chunks[start : start + 1000]
        sp = abs(np.fft.rfft(v * np.hanning(800), axis=1))[:, :121]
        wave.extend(abs(v).max(1))
        spec.append(sp.astype("float32"))
    sp = np.vstack(spec)
    wave = np.array(wave)
    db = 20 * np.log10(sp + 1e-8)
    db = np.clip((db - np.percentile(db, 99.9) + 58) * 4.35, 0, 255).astype("uint8")
    colors = np.array(
        [
            np.interp(np.arange(256), [0, 70, 146, 199, 255], q)
            for q in [
                [6, 13, 16, 75, 255],
                [17, 46, 141, 222, 204],
                [26, 68, 168, 224, 112],
            ]
        ],
        dtype=np.uint8,
    ).T
    cv2.imwrite(
        str(directory / "spectrum.png"),
        colors[cv2.resize(db.T[::-1], (min(3600, len(db)), 121))][:, :, ::-1],
    )
    progress(88)
    # AudioSet IDs 76 cat, 78 meow, 80 caterwaul, 0 speech, 132 music.
    padded = np.pad(samples, (7800, 7800))
    probs = []
    for j in range(0, len(samples), 1600):
        if j % 32000 == 0:
            progress(89 + int((6 if voters else 9) * j / len(samples)))
        r = models.audio(padded[j : j + 15600])
        probs.append([r[76], max(r[78], r[80]), r[0], r[132]])
    events = detect_calls(
        samples, sp, records, np.asarray(probs), dt, voters=voters, progress=progress
    )
    wave = cv2.resize(
        wave[None, :], (min(3000, len(wave)), 1), interpolation=cv2.INTER_AREA
    ).ravel()
    return events, np.round(255 * wave / max(float(wave.max()), 1e-6)).astype(
        int
    ).tolist()
