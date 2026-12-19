"""Align broad audio classifications to local energy and visible jaw motion."""

import numpy as np

from lynx.interpretation import RATE, explain, front_facing, pitch, refine_bounds


def runs(indices, gap):
    if len(indices):
        for chunk in np.split(indices, np.flatnonzero(np.diff(indices) > gap) + 1):
            yield int(chunk[0]), int(chunk[-1])


def jaw_cycle(records, a, b):
    """A closed-open-closed mouth on one continuous, frontal track."""
    if a == 0 or b + 1 == len(records):
        return False
    before, after = records[a - 1], records[b + 1]
    return (
        before.get("mouth") == after.get("mouth") == "closed"
        and records[a]["t"] - before["t"] <= 0.3
        and after["t"] - records[b]["t"] <= 0.3
        and all(
            r.get("count") == 1 and not r.get("trackCut") and front_facing(r)
            for r in records[a - 1 : b + 2]
        )
    )


def detect_calls(samples, spectrum, records, scores, dt, *, voters=None, progress=None):
    """YAMNet scores every 100 ms. Spectral bins are 20 Hz apart at 20 ms hops."""
    if not len(scores) or not len(spectrum):
        return []
    cat, call, speech, music = scores.T
    present = np.array([r["t"] for r in records if r["count"]])
    if not present.size:
        return []
    # Exclude low rumble and use the strongest few bins so a shifting harmonic
    # does not split a single call. Avoid letting the loudest call set all edges.
    band = spectrum[:, 14:61]
    energy = np.sqrt(np.sum(np.partition(band, -3, axis=1)[:, -3:] ** 2, axis=1))
    noise = max(0.012, float(np.percentile(energy, 25)))
    jaw = [r for r in records if r.get("mouth") == "open" and r.get("gap", 0) >= 0.135]
    duration = len(samples) / RATE
    proposals = []
    active = (call >= 0.18) | ((call >= 0.04) & (cat >= 0.12))
    # Retain low score neighbours of a real peak, not isolated low scores.
    nearby = (call >= 0.035) & (cat >= 0.035)
    for a, b in runs(np.flatnonzero(nearby | active), 4):
        if not active[a : b + 1].any():
            continue
        strong = call[a : b + 1].max() >= 0.18
        lo = max(0, 5 * a - (10 if strong else 4))
        background = np.percentile(music[max(0, a - 40) : b + 41], 95) > 0.25
        if background:
            lo = max(lo, 5 * a)
        hi = min(len(energy), 5 * b + (9 if background else 39))
        # Reject the leading edge of nearby speech when the classifier fires
        # early because its receptive field is almost a second wide.
        region = energy[lo:hi].copy()
        ix = np.minimum(np.arange(lo, hi) // 5, len(scores) - 1)
        region[(speech[ix] > 0.75) & (call[ix] < 0.04) & (ix < a)] = 0
        floor = max(noise * (1.45 if strong else 2.4), np.percentile(region, 95) * 0.16)
        # A continuous call can occupy almost the entire clip.
        if strong:
            floor = max(0.012, min(floor, 0.56 * region.max()))
        if background:
            floor *= 0.65
        for i, j in runs(np.flatnonzero(region >= floor), 10 if background else 6):
            if j - i < 6 or (region[i : j + 1] >= floor).mean() < 0.42:
                continue
            start = max(0, (lo + i - 1) / 50)
            end = min(duration, (lo + j + 1) / 50)
            support = call[max(a, int(start * 10) - 5) : min(b + 1, int(end * 10) + 5)]
            if not len(support):
                continue
            if np.all(speech[int(start * 10) : int(end * 10) + 1] > 0.7) and not any(
                start <= row["t"] <= end for row in jaw
            ):
                continue
            if start > b / 10 + (0.08 if background else 0.35):
                continue

            value = float(support.max())
            if value < 0.18 and (j - i < 10 or region[i : j + 1].max() < noise * 3):
                continue
            proposals.append((start, end, value, False))
    # A quiet, sustained vocalization can have a weak classifier response.
    # Require more than a mouth opening and a coincident click or breath.
    for a, b in runs(np.flatnonzero([r.get("gap", 0) >= 0.135 for r in records]), 1):
        start = max(0, records[a]["t"] - dt / 2)
        end = min(duration, records[b]["t"] + dt * 0.75)
        if b - a < 1 or not 0.18 <= end - start <= 2.6:
            continue
        region = slice(int(start * 10), int(end * 10) + 1)
        if music[region].max() > 0.45:
            continue
        envelope = energy[int(start * 50) : int(end * 50) + 1]
        if envelope.max() < noise * 2:
            continue
        track = pitch(samples[round(start * RATE) : round(end * RATE)])
        value = float(call[region].max())
        if (
            speech[region].max() <= 0.45
            and track["coverage"] >= 0.6
            and (track["startHz"] or 0) >= 240
        ):
            proposals.append((start, end, value, False))
        elif (
            voters
            and jaw_cycle(records, a, b)
            and (envelope >= noise * 4).sum() >= 3
            and track["coverage"] >= 0.5
            and sum(hz is not None for hz in track["trace"]) >= 5
        ):
            # Keep for inspection only. Even unanimous votes cannot identify
            # the source of a competing voice or a coincident pitched sound.
            proposals.append((start, end, value, True))
    events = []
    for start, end, value, review in proposals:
        margin = 1.6 if value >= 0.5 else 0.5
        if not np.any((present >= start - margin) & (present <= end + margin)):
            continue
        if any(start <= e["end"] + 0.10 and end >= e["start"] - 0.10 for e in events):
            continue
        events.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "acoustics": {"callScore": round(value, 3)},
            }
        )
        if review:
            events[-1]["acoustics"]["visualCandidate"] = True
    events.sort(key=lambda e: e["start"])
    refine_bounds(events, samples)
    for event in events:
        start, end = event["start"], event["end"]
        region = slice(int(start * 10), int(end * 10) + 1)
        lo, hi = int(start * 50), int(end * 50) + 1
        e = energy[lo:hi]
        bins = spectrum[lo:hi, 11:61].argmax(1) + 11
        event["hz"] = int(np.median(bins[e >= 0.15 * e.max()]) * 20)
        overlap = sum(start <= f["t"] <= end for f in jaw)
        event["source"] = "matched" if overlap >= 2 else "audio"
        # A concurrent speech label can also reflect a very human-like meow.
        # Keep the candidate but withhold imagined dialogue on ambiguous audio.
        info = event["acoustics"]
        info.update(
            jawSamples=overlap,
            backgroundMusic=bool(
                np.percentile(music[max(0, region.start - 40) : region.stop + 40], 95)
                > 0.25
            ),
            speechScore=round(float(speech[region].max()), 3),
            musicScore=round(float(music[region].max()), 3),
            bandContrastDb=round(float(20 * np.log10(max(1, e.max() / noise))), 1),
        )
        info["ambiguous"] = bool(
            info.get("visualCandidate")
            or info["callScore"] < 0.18
            or info["speechScore"] > 0.7
            or info["musicScore"] > 0.65
        )
    explain(events, samples, records, voters=voters, progress=progress)
    return events
