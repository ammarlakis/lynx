"""Offline video compositing. No playback capture or browser dependency."""

import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from lynx.motion import FPS, between, display_frames

ATLAS = json.loads((Path(__file__).resolve().parents[1] / "web/model.json").read_text())
BG = (20, 13, 6)
CARD = (34, 24, 11)
LINE = (71, 58, 35)
WHITE = (255, 246, 234)
GOLD = (112, 197, 255)
CYAN = (243, 225, 110)
DIM = (195, 175, 149)
GREEN = (204, 237, 103)
VIOLET = (255, 172, 211)


def line(img, p, q, col=LINE, width=1):
    cv2.line(img, tuple(map(round, p)), tuple(map(round, q)), col, width, cv2.LINE_AA)


def panel(im, x, y, w, h, color=CARD):
    im[y : y + h, x : x + w] = color
    cv2.rectangle(im, (x, y), (x + w - 1, y + h - 1), LINE, 1)


def dot(img, p, c, size=3):
    xy = tuple(map(round, p))
    cv2.circle(img, xy, size, BG, -1, cv2.LINE_AA)
    cv2.circle(img, xy, size, c, 1, cv2.LINE_AA)


@lru_cache(120)
def font(size, arabic, bold):
    name = (
        "NotoSans"
        + ("Arabic" if arabic else "")
        + ("-Bold.ttf" if bold else "-Regular.ttf")
    )
    return ImageFont.truetype(name, size)


@lru_cache(512)
def sprite(label, size, color, bold, width):
    arabic = any("\u0600" <= c <= "\u06ff" for c in label)
    while True:
        f = font(size, arabic, bold)
        x, y, X, Y = f.getbbox(label)
        if X - x <= width or size < 12:
            break
        size -= 1
    im = Image.new("L", (X - x + 4, Y - y + 4))
    ImageDraw.Draw(im).text((2 - x, 2 - y), label, fill=255, font=f)
    mask = np.array(im, dtype="float32")[:, :, None] / 255
    return mask, np.array(color, np.float32) * mask


def text(img, x, y, s, size=24, color=WHITE, align="l", width=500, bold=True):
    mask, fg = sprite(str(s), size, color, bold, width)
    h, w = mask.shape[:2]
    left = x - (w if align == "r" else w // 2 if align == "c" else 0)
    top = y - h // 2
    roi = img[top : top + h, left : left + w]
    if roi.shape[:2] == (h, w):
        roi[:] = roi * (1 - mask) + fg


def graph(im, pts, edges, c, width):
    for group in edges:
        p = [pts[j] for j in group]
        if all(x is not None for x in p):
            cv2.polylines(
                im, [np.rint(p).astype(np.int32)], False, c, width, cv2.LINE_AA
            )


def layer(im, alpha, draw):
    if alpha < 0.01:
        return
    if alpha >= 0.99:
        draw(im)
        return
    temp = im.copy()
    draw(temp)
    cv2.addWeighted(im, 1 - alpha, temp, alpha, 0, im)


def mesh(im, points):
    graph(im, points, ATLAS["links"], (167, 152, 91), 1)
    for k, path in enumerate(ATLAS["polylines"]):
        graph(im, points, [path], GOLD if k in (0, 1, 5) else WHITE, 2)
    for k, p in enumerate(points):
        dot(im, p, GOLD if k in (0, 17, 24, 29) else CYAN, 3)
    for a, b in [(4, 5), (8, 9)]:
        dot(im, (points[a] + points[b]) / 2, GOLD, 10)


def draw_tail(im, axis, row):
    start, end = axis
    count = (
        max(1, round(np.linalg.norm(end - start) / 14))
        if row.get("tailEstimate")
        else 1
    )
    color = CYAN if row.get("tailTracked") else GOLD
    for i in range(count):
        a = start + (end - start) * i / count
        b = start + (end - start) * (i + (0.65 if count > 1 else 1)) / count
        line(im, a, b, BG, 6)
        line(im, a, b, color, 3)
    dot(im, start, color, 4)


def draw_regions(im, points, areas):
    axis = points[4] - points[3]
    angle = math.degrees(math.atan2(axis[1], axis[0]))
    for k, p in enumerate(areas):
        mate = areas[k ^ 1]
        if p is None or mate is None:
            continue
        radius = round(np.clip(0.18 * np.linalg.norm(mate - p), 6, 29))
        root = points[3 if k < 2 else 4]
        for col, w in [(BG, 4), (VIOLET, 2)]:
            line(im, root, p + 0.3 * (root - p), col, w)
        center = tuple(map(round, p))
        axes = (round(1.35 * radius), radius)
        for col, w in [(BG, 3), (VIOLET, 1)]:
            for t in range(0, 360, 36):
                cv2.ellipse(im, center, axes, angle, t, t + 23, col, w, cv2.LINE_AA)


def skeleton(im, points, row, source=False, areas=None):
    estimated = set(row.get("inferredJoints", ())) | set(row.get("trackedJoints", ()))
    links = ATLAS["bones"][4 if source else 0 :]
    if len(points) > 17 and points[17] is not None:
        links = [edge for edge in links if edge != [3, 4]] + ATLAS["trunkLinks"]
        if estimated.intersection((3, 4)):
            estimated.update((17, 18))
    visible = [
        (i, j)
        for i, j in links
        if points[i] is not None
        and points[j] is not None
        and not (j >= 19 and areas and areas[j - 19] is not None)
    ]
    mint = (170, 235, 104)
    # The front legs often project through the eyes in an overhead view.
    protect = (
        source
        and row.get("face")
        and len(points) > 17
        and all(p is not None for p in points[:3])
    )
    if protect:
        center = np.mean(points[:3], axis=0)
        radius = round(0.88 * np.linalg.norm(points[0] - points[1]))
        mask = np.zeros(im.shape[:2], np.uint8)
        cv2.circle(mask, tuple(map(round, center)), radius, 255, -1)
        original = im.copy()
    if areas and points[3] is not None and points[4] is not None:
        draw_regions(im, points, areas)
    graph(im, points, visible, BG, 5)
    for i, j in visible:
        color = mint if j >= 19 or i in estimated or j in estimated else CYAN
        line(im, points[i], points[j], color, 2)
    for k in {v for link in visible for v in link}:
        dot(
            im,
            points[k],
            mint if k >= 19 or k in estimated else GOLD,
            3 if k >= 17 else 4,
        )
    if protect:
        cv2.copyTo(original, mask, im)


def transform(points, scale, shift):
    return (
        [None if p is None else np.array(p) * scale + shift for p in points]
        if points
        else []
    )


class Movie:
    def __init__(self, folder, lang):
        self.ar = lang == "ar"
        if self.ar and not features.check("raqm"):
            raise RuntimeError("Arabic shaping unavailable")
        self.report = json.loads((folder / "report.json").read_text())
        self.keys = json.loads((folder / "motion.json").read_text())
        r = self.report
        self.frames = r["frames"]
        self.display = [
            dict(f, tailPath=f.get("tailAxis") or f.get("tailEstimate"))
            for f in display_frames(self.frames, self.keys)
        ]
        self.count = len(self.keys["sample"])
        self.events = r["events"]
        self.wide = r["width"] / r["height"] > 1.1
        self.x = 24
        self.sw = 756 if self.wide else 600
        self.mx = 42 + self.sw
        self.mw = 700 if not self.wide else 600
        self.rx = self.mx + self.mw + 18
        self.base = np.full((1080, 1920, 3), BG, np.uint8)
        b = self.base
        panel(b, 0, 0, 1920, 86)
        for side in (-1, 1):
            for pts, col, w in [
                ([(0, 67), (21, 50), (26, 16), (10, 29), (0, 26)], CYAN, 3),
                ([(20, 31), (10, 41), (5, 53), (0, 56)], WHITE, 3),
                ([(17, 43), (10, 44)], GOLD, 3),
            ]:
                cv2.polylines(
                    b,
                    [np.array([(54 + side * x, y) for x, y in pts], np.int32)],
                    False,
                    col,
                    w,
                    cv2.LINE_AA,
                )
        text(b, 104, 42, "L Y N X", 34)
        line(b, (260, 24), (260, 62), LINE, 2)
        text(b, 293, 42, self.t("FELINE BEHAVIOUR ANALYSIS|تحليل سلوك القطط"), 27)
        text(b, 1604, 42, "30 FPS", 20, DIM, "r")
        panel(b, 24, 106, self.sw, 622 if self.wide else 950, (15, 10, 5))
        panel(b, self.rx, 106, 1896 - self.rx, 622)
        self.row(150, "ESTIMATED STATE|الحالة التقديرية", 21, DIM)
        for j, key in enumerate(
            [
                "Head tilt|ميل الرأس",
                "Ears   L / R|الأذنان",
                "Eyes|العينان",
                "Mouth|الفم",
                "Posture|الوضعية",
                "Motion|الحركة",
                "Tail|الذيل",
                "Sound|الصوت",
            ]
        ):
            y = 297 + j * 48
            line(b, (self.rx + 29, y - 24), (1866, y - 24))
            self.row(y, key, 22, DIM, False, 140)
        line(b, (self.rx + 29, 659), (1866, 659))
        ax = 24 if self.wide else self.mx
        panel(b, ax, 746, 1896 - ax, 310)
        text(b, ax + 26, 781, self.t("ACOUSTIC ANALYSIS|تحليل الإشارة الصوتية"), 23)
        text(
            b,
            1868,
            781,
            str(len(self.events)) + self.t("   POSSIBLE CALLS|   مواء محتمل"),
            20,
            CYAN,
            "r",
        )
        self.x0 = ax + 93
        self.dx = 1866 - self.x0
        if r["wave"]:
            spec = cv2.imread(str(folder / "spectrum.png"))
            b[900:1014, self.x0 : 1866] = cv2.resize(spec, (self.dx, 114))
            text(b, self.x0 - 15, 868, "AMP", 16, DIM, "r")
            text(b, self.x0 - 15, 911, "2 kHz", 16, DIM, "r")
            text(b, self.x0 - 15, 1010, "0", 16, DIM, "r")
            amp = np.interp(
                np.linspace(0, len(r["wave"]) - 1, self.dx),
                np.arange(len(r["wave"])),
                r["wave"],
            )
            for k, v in enumerate(amp):
                h = round(26 * math.sqrt(v / 255))
                line(b, (self.x0 + k, 869 - h), (self.x0 + k, 869 + h), CYAN)
            last = -100
            for k, e in enumerate(self.events):
                l, h = self.pos(e["start"]), min(1866, self.pos(e["end"]) + 1)
                b[843:1014, l:h] = b[843:1014, l:h] * 0.77 + np.array(GOLD) * 0.23
                line(b, (l, 841), (h, 841), GOLD, 2)
                if l - last > 60:
                    text(b, l, 824, f"M{k + 1:02}", 16, GOLD, "l", 45)
                    last = l
        else:
            text(
                b,
                (ax + 1896) // 2,
                911,
                self.t("No audio track|لا مسار صوتي"),
                27,
                DIM,
                "c",
            )
        for k in range(9):
            ts = k * r["duration"] / 8
            text(
                b,
                self.pos(ts),
                1034,
                f"{int(ts // 60):02}:{int(ts % 60):02}",
                15,
                DIM,
                "c",
                56,
            )
        self.mask = np.zeros((622, 700), np.uint8)
        cv2.ellipse(self.mask, (350, 318), (309, 270), 0, 0, 360, 255, -1)
        self.back = np.full((622, 700, 3), (30, 21, 8), np.uint8)
        for j in range(0, 701, 35):
            line(self.back, (j, 0), (j, 621), (48, 37, 15))
            line(self.back, (0, j), (699, j), (48, 37, 15))
        self.lut = (
            np.clip(np.arange(256)[:, None] * [1.04, 0.84, 0.34] + [21, 13, 3], 0, 255)
            .astype("uint8")
            .reshape(256, 1, 3)
        )
        self.event_index = 0

    def t(self, s):
        return s.split("|")[int(self.ar)]

    def tr(self, s):
        return self.t(ATLAS["labels"].get(s, "—|—"))

    def pitch_summary(self, ev):
        pitch = ev["pitch"]
        if pitch["startHz"] is None:
            return self.tr("unclear")
        lo, hi = pitch["startHz"], pitch["endHz"]
        return f"من {lo} إلى {hi} هرتز" if self.ar else f"{lo} to {hi} Hz"

    def row(self, y, s, size, color=WHITE, opposite=False, limit=410):
        right = self.ar != opposite
        text(
            self.base,
            1866 if right else self.rx + 29,
            y,
            self.t(s),
            size,
            color,
            "r" if right else "l",
            limit,
        )

    def pos(self, t):
        return self.x0 + round(self.dx * min(1, t / self.report["duration"]))

    def render(self, i, frame):
        keys = self.keys
        time = i / FPS
        n = keys["sample"][i]
        r = self.frames[math.floor(n + 0.5)]
        while (
            self.event_index + 1 < len(self.events)
            and self.events[self.event_index + 1]["start"] <= time
        ):
            self.event_index += 1
        ev = self.events[self.event_index] if self.events else None
        active = ev and ev["start"] <= time < ev["end"]
        img = self.base.copy()
        if ev and "sequence" in ev:
            seq = self.report["sequences"][ev["sequence"]]
            if seq["start"] <= time <= seq["end"] + 1:
                title = seq["ar" if self.ar else "en"]["title"]
                text(img, 1300, 771, title, 22, GOLD, "c", 530)
                gaps = seq["gaps"]
                pauses = ("، " if self.ar else " / ").join(
                    f"{gap:.2f}" for gap in gaps[:3]
                )
                if len(gaps) > 3:
                    pauses += " ..."
                timing = (
                    self.t("Gap |الفاصل " if len(gaps) == 1 else "Gaps |الفواصل ")
                    + pauses
                    + self.t(" s| ث")
                )
                if seq["before"]["tail"]:
                    timing += self.t(
                        "    Earlier tail direction   |    اتجاه الذيل سابقًا   "
                    ) + self.tr(seq["before"]["tail"])
                text(img, 1300, 799, timing, 18, CYAN, "c", 530)
        text(img, 1865, 42, f"{int(time // 60):02}:{time % 60:05.2f}", 30, WHITE, "r")
        face = between(self.display, n, "face")
        joints = between(self.frames, n, "poseNodes") or between(
            self.frames, n, "bones"
        )
        tail = between(self.display, n, "tailPath")
        regions = between(self.frames, n, "legRegions")
        if regions:
            text(img, 1480, 42, self.tr("legLegend"), 21, VIOLET, "r", 530)
        fa = keys["face"][i]
        vis = keys["visible"][i]
        focus = keys["focus"][i]
        # Fit the whole source without cropping. Keep its time base independent of UI speed.
        h, w = frame.shape[:2]
        sh = 622 if self.wide else 950
        scale = min(self.sw / w, sh / h)
        W, H = round(w * scale), round(h * scale)
        source = img[106 : 106 + sh, 24 : 24 + self.sw]
        left, top = (self.sw - W) // 2, (sh - H) // 2
        source[top : top + H, left : left + W] = cv2.resize(frame, (W, H))

        def overlay(out):
            x, y, X, Y = np.array(keys["box"][i]) * scale + [left, top, left, top]
            for a, b, d, e in [
                (x, y, 1, 1),
                (X, y, -1, 1),
                (X, Y, -1, -1),
                (x, Y, 1, -1),
            ]:
                for col, size in [(BG, 5), (CYAN, 2)]:
                    line(out, (a, b), (a + 24 * d, b), col, size)
                    line(out, (a, b), (a, b + 24 * e), col, size)

        layer(source, vis * 0.83, overlay)
        pose_vis = 1 if joints and all(joints[3:5]) else vis
        if joints:
            pts = transform(joints, scale, [left, top])
            layer(
                source,
                pose_vis * 0.95,
                lambda out: skeleton(
                    out, pts, r, True, transform(regions, scale, [left, top])
                ),
            )
        if tail:
            axis = transform(tail, scale, [left, top])

            layer(source, keys["tail"][i], lambda out: draw_tail(out, axis, r))
        if ev:
            start, end = ev["start"], max(ev["end"], ev["start"] + 1.32)

            def subtitle(out):
                x = self.sw // 2
                y = sh - 125
                out[y - 81 : y + 82, 24:-24] = (
                    out[y - 81 : y + 82, 24:-24] * 0.1 + np.array(CARD) * 0.9
                )
                line(out, (24, y - 81), (24, y + 81), GOLD, 4)
                text(
                    out,
                    x,
                    y - 52,
                    self.t(
                        "IMAGINED DIALOGUE|حوار تخيّلي"
                        if ev["dialogue"]
                        else "SOUND DESCRIPTION|وصف الصوت"
                    ),
                    20,
                    GOLD,
                    "c",
                )
                text(
                    out,
                    x,
                    y,
                    self.tr(ev["line"]).strip("[]") if self.ar else self.tr(ev["line"]),
                    41,
                    WHITE,
                    "c",
                    self.sw - 70,
                )
                role = self.tr("role" + ev["basis"][0].upper() + ev["basis"][1:])
                info = [role, self.tr(ev["tone"])]
                if vote := ev.get("voting"):
                    if vote["agreement"] >= 2:
                        info.append(self.tr("voteCount") + f" {vote['agreement']}/3")
                    elif vote["agreement"] == 1 and ev["basis"] != "voteSplit":
                        info.append(self.tr("roleVoteSplit"))
                    if vote["audioMatch"]:
                        info.append(
                            self.tr("voteAudioMatch")
                            + " "
                            + self.tr(vote["audioMatch"])
                        )
                text(
                    out,
                    x,
                    y + 50,
                    "  ·  ".join(info),
                    21,
                    CYAN,
                    "c",
                    self.sw - 70,
                )

            layer(
                source,
                min(1, (time - start + 0.035) / 0.1, (end - time) / 0.16),
                subtitle,
            )
        cx, cy, z = keys["auto"][i]
        s = math.exp(z)
        shift = np.array([350 - s * cx, 318 - s * cy])
        gray = cv2.warpAffine(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            np.array([[s, 0, shift[0]], [0, s, shift[1]]]),
            (700, 622),
        )
        edge = cv2.absdiff(gray, cv2.GaussianBlur(gray, (5, 5), 1))
        value = cv2.addWeighted(gray, 0.64, edge, 3.8, 0)
        value[::3] = value[::3] * 0.71
        g = self.back.copy()
        cv2.copyTo(cv2.applyColorMap(value, self.lut), self.mask, g)
        if joints:
            layer(
                g,
                pose_vis * (1 - focus),
                lambda out: skeleton(
                    out,
                    transform(joints, s, shift),
                    r,
                    areas=transform(regions, s, shift),
                ),
            )
        if tail:
            layer(
                g,
                keys["tail"][i] * (1 - focus),
                lambda out: draw_tail(out, transform(tail, s, shift), r),
            )
        if face:
            layer(g, fa, lambda out: mesh(out, transform(face, s, shift)))
        for k in range(120):
            a = k * math.pi / 60
            line(
                g,
                *[
                    (350 + 309 * f * math.cos(a), 318 + 270 * f * math.sin(a))
                    for f in (1, 1.016 if k % 5 else 1.045)
                ],
                (162, 139, 87),
            )
        panel(img, self.mx, 106, self.mw, 622)
        hh = round(622 * self.mw / 700)
        yy = 106 + (622 - hh) // 2
        img[yy : yy + hh, self.mx : self.mx + self.mw] = cv2.resize(g, (self.mw, hh))
        text(
            img,
            self.mx + 22,
            140,
            self.t(
                "FACE MODEL|نموذج الوجه"
                if focus > 0.5 and r.get("face")
                else "REACQUIRING|استعادة التتبّع"
                if focus > 0.5
                else "BODY POSE|وضعية الجسم"
                if r.get("count")
                else "SEARCHING|جارٍ البحث"
            ),
            21,
            CYAN,
        )
        text(
            img,
            self.mx + self.mw - 22,
            140,
            self.tr("corroborated")
            if focus > 0.5 and r.get("faceSupported")
            else "48 / 48"
            if focus > 0.5 and r.get("face")
            else f"{sum(p is not None for p in (r.get('bones') or []))} / 17",
            19,
            DIM,
            "r",
        )
        text(
            img,
            1866 if self.ar else self.rx + 29,
            213,
            self.tr("calling" if active else r.get("state", "none")),
            48,
            GOLD,
            "r" if self.ar else "l",
            1830 - self.rx,
        )
        posture = r.get("posture")
        if posture == "partial" and r.get("poseNodes") and r["poseNodes"][17]:
            posture = (
                "torsoEstimate"
                if {3, 4}.intersection(r.get("inferredJoints", ()))
                else "torsoOnly"
            )
        rows = [
            str(r["tilt"]) + "°" if r.get("face") else "—",
            "  /  ".join(str(v) + "°" for v in r["ears"]) if r.get("face") else "—",
            self.tr(r.get("eyes")),
            self.tr(r.get("mouth")),
            self.tr(posture),
            self.tr(r.get("movement")),
            self.tr(r.get("tail", r.get("tailHint", "tailMissing")))
            + ("   " + self.tr("tailLikely") if r.get("tailEstimate") else "")
            + (self.t("   tracked|   تتبّع") if r.get("tailTracked") else "")
            if r.get("count")
            else "—",
            self.tr(ev["tone"])
            if active
            else self.t(
                "No call|لا مواء" if self.report["wave"] else "No audio|لا صوت"
            ),
        ]
        for j, val in enumerate(rows):
            text(
                img,
                self.rx + 29 if self.ar else 1866,
                297 + j * 48,
                val,
                26,
                WHITE,
                "l" if self.ar else "r",
                1710 - self.rx,
            )
        note = (
            self.tr(ev["source"]) + "    " + self.pitch_summary(ev)
            if ev and ev["start"] <= time <= max(ev["end"], ev["start"] + 1.32)
            else self.t("Angles relative to screen|الزوايا نسبة إلى الشاشة")
            if r.get("face")
            else self.t("Face not resolved|لم تتضح ملامح الوجه")
        )
        text(
            img,
            1866 if self.ar else self.rx + 29,
            691,
            note,
            20,
            GREEN,
            "r" if self.ar else "l",
            1830 - self.rx,
        )
        x = self.pos(time)
        line(img, (x, 841), (x, 1016), WHITE, 2)
        return img


def encode(folder, lang, destination, progress):
    movie = Movie(folder, lang)
    clip = str(folder / "clip.mp4")
    cap = cv2.VideoCapture(clip)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        clip,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(movie.count):
                    progress(int(99 * i / movie.count))
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Incomplete video")
                    proc.stdin.write(memoryview(movie.render(i, frame)))
                proc.stdin.close()
                if proc.wait(timeout=120):
                    raise RuntimeError("Encoding failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        cap.release()
