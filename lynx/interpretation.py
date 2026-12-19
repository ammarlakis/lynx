"""Conservative pitch measurements and auditable, non-diagnostic caption rules."""

import json
import math
from pathlib import Path

import numpy as np

from lynx.fusion import assess

LABELS = json.loads(
    (Path(__file__).resolve().parents[1] / "web/model.json").read_text()
)["labels"]
RATE = 16000
HOP = 320
WINDOW = 800
MIN_SUPPORT = 0.45
CHANGE_ST = 1.0
REPEAT_SECONDS = 6.0


def periodicity(frame):
    """YIN-style lag search. Reject weak, noisy or ambiguous periodicity."""
    spectrum = np.fft.rfft(frame.astype(float))
    spectrum[:8] = 0
    spectrum[121:] = 0
    v = np.fft.irfft(spectrum)
    w = len(v) - 102
    sq = np.r_[0, np.cumsum(v * v)]
    diff = np.maximum(
        0, (sq[w:] - sq[:103]) + sq[w] - 2 * np.correlate(v, v[:w], mode="valid")
    )
    if sq[-1] < 1e-6:
        return None
    curve = np.ones_like(diff)
    curve[1:] = diff[1:] * np.arange(1, len(diff)) / (np.cumsum(diff[1:]) + 1e-12)
    minima = np.flatnonzero((curve[1:-1] < curve[:-2]) & (curve[1:-1] <= curve[2:])) + 1
    minima = minima[minima >= 12]
    if not len(minima):
        return None
    best = curve[minima].min()
    if best > 0.36:
        return None
    k = minima[curve[minima] <= min(0.36, best + 0.1)][0]
    a, b, c = curve[k - 1 : k + 2]
    lag = k + 0.5 * (a - c) / (a + c - 2 * b)
    return round(RATE / lag)


def pitch(samples):
    """Median pitch in time thirds, retaining unvoiced gaps in the trace."""
    values = []
    for i in range(0, len(samples) - WINDOW + 1, HOP):
        values.append(periodicity(samples[i : i + WINDOW]))
    valid = [v for v in values if v]
    if valid:
        # Discard octave flips, never manufacture replacement frequencies.
        center = float(np.median(valid))
        values = [
            x if x and 0.67 * center <= x <= 1.5 * center else None for x in values
        ]
    valid = [v for v in values if v]
    support = len(valid) / max(1, len(values))
    thirds = [
        [v for v in chunk if v]
        for chunk in np.array_split(np.array(values, dtype=object), 3)
    ]
    result = {
        "trace": values,
        "stepMs": 20,
        "offsetMs": 25,
        "coverage": round(support, 3),
        "startHz": None,
        "endHz": None,
        "semitones": None,
        "tone": "unclear",
    }
    if support < MIN_SUPPORT or len(valid) < 5 or min(map(len, thirds)) < 2:
        return result
    first, middle, last = [float(np.median(chunk)) for chunk in thirds]
    change = 12 * math.log2(last / first)
    # Large bends do not become "steady" simply because the endpoints match.
    bend = 12 * math.log2(middle / first)
    if (
        abs(bend) >= CHANGE_ST
        and abs(change - bend) >= CHANGE_ST
        and bend * (change - bend) < 0
    ):
        tone = "arch" if bend > 0 else "dip"
    else:
        tone = (
            "rise"
            if change >= CHANGE_ST
            else "fall"
            if change <= -CHANGE_ST
            else "flat"
        )
    result.update(
        startHz=round(first),
        middleHz=round(middle),
        endHz=round(last),
        semitones=round(change, 2),
        tone=tone,
    )
    return result


def refine_bounds(events, samples):
    """Follow a continuous tone past a detector edge, never into another call."""
    for index, event in enumerate(events):
        for key, direction in (("start", -1), ("end", 1)):
            edge = round(event[key] * RATE)
            if direction < 0:
                limit = events[index - 1]["end"] if index else 0
            else:
                limit = (
                    events[index + 1]["start"]
                    if index + 1 < len(events)
                    else len(samples) / RATE
                )
            last = None
            extension = 0
            # Start two hops inside the detection. Stop at a break in voicing.
            for hop in range(-2, 61):
                i = edge + direction * hop * HOP
                if (
                    i < WINDOW // 2
                    or i + WINDOW // 2 > len(samples)
                    or direction * (round(limit * RATE) - i) < WINDOW
                ):
                    break
                hz = periodicity(samples[i - WINDOW // 2 : i + WINDOW // 2])
                if not hz or (last and abs(hz - last) > 0.15 * last):
                    break
                last = hz
                extension = hop
            if extension >= 4:
                event.setdefault("detectedBounds", [event["start"], event["end"]])
                event[key] = round((edge + direction * HOP * extension) / RATE, 2)


def front_facing(frame):
    if not frame.get("face"):
        return False
    points = np.array(frame["face"])
    left = points[[4, 5]].mean(0)
    right = points[[8, 9]].mean(0)
    axis = right - left
    offset = (points[16] - (left + right) / 2) @ axis
    return abs(offset) < 0.2 * (axis @ axis)


def explain(events, samples, records, *, voters=None, progress=None):
    """Keep vocal attribution, possible function and imagined wording separate."""
    previous = None
    for index, event in enumerate(events):
        start, end = event["start"], event["end"]
        segment = samples[round(start * RATE) : round(end * RATE)]
        track = pitch(segment)
        tone = track["tone"]
        rows = [f for f in records if start <= f["t"] <= end]
        front = sum(
            1
            for f in rows
            if f.get("mouth") == "open"
            and front_facing(f)
            and (not voters or (f.get("count") == 1 and f.get("gap", 0) >= 0.135))
        )
        matched = event["source"] == "matched"
        mixed = event.get("acoustics", {}).get("ambiguous", False)
        if voters:
            if progress:
                progress(95 + int(4 * index / len(events)))
            vote = assess(voters, segment, event, rows, front)
            event["voting"] = vote
            directed = vote["possibleContact"]
            if previous is not None and any(
                f.get("trackCut") or f.get("count", 0) > 1
                for f in records
                if previous < f["t"] <= end
            ):
                previous = None
        else:
            directed = (
                matched
                and not mixed
                and front >= 2
                and not any(f.get("count", 0) > 1 for f in rows)
            )
        pause = round(start - previous, 2) if previous is not None else None
        repeated = directed and pause is not None and 0 <= pause < REPEAT_SECONDS
        if directed:
            previous = end
        if voters and not directed:
            basis = vote["reason"]
        elif mixed:
            basis = "uncertainAudio"
        elif not matched:
            basis = "audioOnly"
        elif not directed:
            basis = "noDirection"
        elif tone == "unclear":
            basis = "weakPitch"
        elif repeated:
            basis = "repeatContact"
        else:
            basis = "contact"
        # Prosody affects delivery only. It cannot identify a request or emotion.
        caption = (
            ("repeat" if repeated else "call") + tone.title()
            if basis in ("contact", "repeatContact")
            else "description" + tone.title()
        )
        event.update(
            tone=tone,
            pitch=track,
            duration=round(end - start, 2),
            basis=basis,
            frontMouthFrames=front,
            previousContactGap=pause,
            line=caption,
            dialogue=basis in ("contact", "repeatContact"),
        )

        event["interpretation"] = {}
        for idx, lang in enumerate(("en", "ar")):
            reasoning = LABELS[basis].split("|")[idx]
            if voters and directed:
                reasoning += " " + LABELS[vote["reason"]].split("|")[idx]
            if event["dialogue"]:
                reasoning += " " + LABELS["cue" + tone.title()].split("|")[idx]
            event["interpretation"][lang] = {
                "caption": LABELS[caption].split("|")[idx],
                "explanation": reasoning,
            }
