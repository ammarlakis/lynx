"""Combine three audio comparisons with observations during the same call."""

from collections import Counter


def dominant(values, minimum):
    counts = Counter(v for v in values if v not in (None, "partial", "unknown"))
    if counts:
        label, n = counts.most_common(1)[0]
        if n >= minimum and n >= 0.6 * counts.total():
            return label
    return None


def visual_cues(rows, frontal):
    """Use measurements, never the interpolated mesh or projected tail."""
    single = [r for r in rows if r.get("count") == 1]
    faces = [r for r in single if r.get("face")]
    # Ear angles are relative to the inference image. A rolled head can make
    # upright ears appear lateral, even after the tracker's quarter turn.
    pairs = [
        tuple(r["earPose"])
        for r in faces
        if r.get("earPose")
        and abs((r.get("tilt", 0) + 90 * r.get("faceTurn", 0) + 180) % 360 - 180) <= 25
    ]
    ears = dominant((a if a == b else "asymmetric" for a, b in pairs), 2)
    eyes = dominant((r.get("eyes") for r in faces), 2)
    tail = dominant((r.get("tail") for r in single if not r.get("tailTracked")), 2)
    posture = dominant(
        (
            r.get("posture")
            for r in single
            if not {3, 4, 7, 10, 13, 16}.intersection(r.get("trackedJoints", ()))
        ),
        3,
    )
    movement = dominant((r.get("movement") for r in single), 3)
    support, caution = [], []
    # Eyes and ears share the same landmarks and count as a single cue.
    if ears == "upright" and eyes in ("open", "wide"):
        support.append("earsEyes")
    elif frontal >= 3 and eyes in ("open", "wide") and movement == "steady":
        support.append("steadyFace")
    if ears == "sideways":
        caution.append("ears")
    if tail == "tailUp":
        support.append("tail")
    if tail == "tailDown":
        caution.append("tail")
    if posture == "walk" or (
        posture in ("stand", "sit", "raised") and movement == "steady"
    ):
        support.append("posture")
    if posture == "low":
        caution.append("posture")
    return {
        "frontalJawSamples": frontal,
        "ears": ears,
        "eyes": eyes,
        "tail": tail,
        "posture": posture,
        "movement": movement,
        "support": support,
        "caution": caution,
    }


def assess(voters, segment, event, rows, frontal):
    """The three labels describe audio. The only behavioural hypothesis is contact."""
    try:
        votes = voters.predict(segment)
    except ValueError:
        # A silent or out-of-range segment must never inherit an earlier vote.
        votes = {}
    counts = Counter(votes.values())
    agreement = max(counts.values(), default=0)
    leader = counts.most_common(1)[0][0] if agreement >= 2 else None
    visual = visual_cues(rows, frontal)
    mixed = event.get("acoustics", {}).get("ambiguous", False)
    interrupted = any(r.get("count", 0) > 1 for r in rows) or any(
        r.get("trackCut") for r in rows[1:]
    )
    if event.get("acoustics", {}).get("visualCandidate"):
        reason = "reviewJaw"
    elif mixed:
        reason = "uncertainAudio"
    elif interrupted:
        reason = "unclearCaller"
    elif len(votes) != 3:
        reason = "voteUnavailable"
    elif not leader:
        reason = "voteSplit"
    elif event["source"] != "matched":
        reason = "audioOnly"
    elif frontal < 2:
        reason = "noDirection"
    elif visual["caution"]:
        reason = "voteConflict"
    elif agreement == 2 and not visual["support"]:
        reason = "voteLimited"
    else:
        reason = "voteAligned" if agreement == 3 else "voteSupported"
    return {
        "votes": votes,
        "agreement": agreement,
        "leader": leader,
        "audioMatch": leader
        if agreement == 3 and not mixed and not interrupted
        else None,
        "visual": visual,
        "reason": reason,
        "possibleContact": reason in ("voteAligned", "voteSupported"),
    }
