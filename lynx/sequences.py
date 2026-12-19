"""Group neighbouring calls and explain behavioural hypotheses in both languages."""

import itertools
from statistics import median

from lynx.fusion import dominant
from lynx.interpretation import REPEAT_SECONDS, front_facing


def apparent_growth(records, start):
    """Compare two sustained views. Zoom or camera motion can mimic approach."""
    before = [
        f
        for f in records
        if start - 10 <= f["t"] < start and f.get("count") == 1 and f.get("box")
    ]
    early = [f for f in before if f["t"] < start - 2][:10]
    late = [f for f in before if f["t"] >= start - 1.5]
    if (
        min(len(early), len(late)) < 4
        or sum(f.get("movement") == "moving" for f in early) < 3
    ):
        return None

    def size(frames):
        return median(
            ((x2 - x1) * (y2 - y1)) ** 0.5
            for x1, y1, x2, y2 in (f["box"] for f in frames)
        )

    initial = size(early)
    return round(size(late) / initial, 2) if initial else None


def body_context(rows):
    """Keep unknown postures separate from observed poses and tail directions."""

    tail = dominant((f.get("tail") for f in rows if not f.get("tailTracked")), 2)
    sightings = [f["t"] for f in rows if f.get("tail") and not f.get("tailTracked")]
    return {
        "posture": dominant((f.get("posture") for f in rows), 3),
        "movement": dominant((f.get("movement") for f in rows), 3),
        "tail": tail,
        "tailSamples": len(sightings),
        "tailTrackedSamples": sum(bool(f.get("tailTracked")) for f in rows),
        "tailTime": next(
            (
                f["t"]
                for f in rows
                if f.get("tail")
                and not f.get("tailTracked")
                and (not tail or f["tail"] == tail)
            ),
            None,
        ),
        "movingOnFeet": sum(
            f.get("movement") == "moving"
            and f.get("posture") in ("stand", "level", "walk")
            for f in rows
        ),
    }


def describe(calls, records):
    start, end = calls[0]["start"], calls[-1]["end"]
    gaps = [round(b["start"] - a["end"], 2) for a, b in itertools.pairwise(calls)]
    rhythm = "pair"
    if len(gaps) > 1:
        if max(gaps) <= min(gaps) * 1.2:
            rhythm = "regular"
        elif all(a > b for a, b in itertools.pairwise(gaps)):
            rhythm = "closer"
        else:
            rhythm = "variable"

    rows = [f for f in records if start <= f["t"] <= end]
    multiple = any(f.get("count", 0) > 1 for f in rows)
    matched = sum(e["source"] == "matched" for e in calls)
    directed = [
        e["source"] == "matched"
        and not e.get("acoustics", {}).get("ambiguous")
        and e["frontMouthFrames"] >= 2
        and e.get("voting", {}).get("possibleContact", True)
        for e in calls
    ]
    held = 0
    for i, (a, b) in enumerate(itertools.pairwise(calls)):
        if not directed[i]:
            continue
        between = [f for f in rows if a["end"] < f["t"] < b["start"]]
        if len(between) >= 3 and sum(front_facing(f) for f in between) >= 0.5 * len(
            between
        ):
            held += 1

    before = [
        f for f in records if start - 10 <= f["t"] < start and f.get("count") == 1
    ]
    prior = body_context(before)
    during = body_context(rows)
    growth = apparent_growth(before, start)
    low = during["posture"] == "low" or during["tail"] == "tailDown"
    approach = (
        directed[0]
        and held
        and growth
        and growth >= 1.45
        and prior["movingOnFeet"] >= 3
    )
    greeting = approach and prior["tail"] == "tailUp" and prior["tailSamples"] >= 3
    if multiple:
        title = "Unclear caller|مصدر النداءات غير واضح"
        reason = "More than one cat was detected. These calls may come from different cats.|رُصدت أكثر من قطة وقد تكون النداءات صادرة عن قطط مختلفة."
    elif low:
        title = "Mixed body cues, unclear intent|إشارات جسدية غير حاسمة"
        reason = "The body looks low or the tail points down in the image. A change of viewing angle can produce this pattern. Check the full posture before assuming a greeting.|يبدو الجسم منخفضًا أو يتجه الذيل للأسفل في الصورة. قد تفسّر زاوية التصوير ذلك. تحقّق من وضعية الجسم كاملة قبل اعتبار المواء تحية."
    elif greeting:
        title = "Possible greeting and bid for attention|ربما تحيّة وطلب اهتمام"
        reason = "Before the calls, the cat appears to approach on foot with the tail pointing up in the image. A forward-facing call, a pause still facing the camera and another call fit a greeting followed by a request for attention. Perspective can exaggerate tail height.|قبل المواء تبدو القطة وكأنها تقترب مشيًا وذيلها يتجه لأعلى في الصورة. تموء باتجاه الكاميرا وتظلّ مواجهة لها خلال الوقفة ثم تموء مجددًا. قد تكون تحيّة يتبعها طلب اهتمام. قد تجعل زاوية التصوير الذيل يبدو أعلى."
    elif approach:
        title = "Possible bid for attention|ربما تطلب الاهتمام"
        reason = "Body movement and increasing size suggest an approach before the first call. The cat keeps facing the camera during the pause. Camera motion can mimic an approach.|توحي حركة الجسم وزيادة حجمه الظاهر باقتراب القطة قبل النداء الأول. تظلّ القطة مواجهة للكاميرا خلال الوقفة. قد توحي حركة الكاميرا أيضًا بالاقتراب."
    elif sum(directed) >= 2:
        if rhythm == "closer":
            title = "Possibly seeking a response|ربما تنتظر ردًا"
            reason = "Repeated calls facing the camera come closer together. This may indicate persistence. Timing alone cannot establish urgency.|تتقلّص الفواصل بين النداءات مع تكرار المواء باتجاه الكاميرا. قد يدل ذلك على الإلحاح، لكن التوقيت وحده لا يثبت أن الأمر عاجل."
        elif held:
            title = "Possible social check-in|ربما تحاول التواصل"
            reason = "The cat calls facing the camera more than once and keeps facing it through much of a pause. This fits an attempt to keep the interaction going.|تموء القطة باتجاه الكاميرا أكثر من مرة وتظلّ مواجهة لها خلال جزء كبير من إحدى الوقفات. قد تكون تحاول مواصلة التفاعل."
        else:
            title = "Possible repeated bid for attention|ربما تكرّر طلب الاهتمام"
            reason = "Several calls coincide with a forward-facing open mouth. The listener and the reason for calling are unclear.|تزامنت عدة نداءات مع فتح الفم باتجاه الكاميرا. لا يمكن تحديد المخاطَب أو سبب النداء."
    else:
        title = "Repeated sounds, unclear intent|أصوات متكررة وقصد غير واضح"
        reason = "The timing links these sounds, but the visible behaviour gives too little support for a social interpretation.|يجمع التوقيت بين هذه الأصوات لكن السلوك الظاهر لا يكفي لترجيح أنها نداءات للتواصل."
    if not multiple and not low and (sum(directed) >= 2 or approach):
        alternative = "She could also be asking for something familiar. Watch whether she rubs against you or leads you somewhere.|قد تطلب أيضًا شيئًا اعتادت عليه. لاحظ إن كانت تتمسّح بك أم تقودك إلى مكان معيّن."
    else:
        alternative = ""
    if matched < len(calls):
        caveat = "Some sounds lack a visible mouth match.|لم يظهر فتح الفم بالتزامن مع بعض الأصوات."
    else:
        caveat = ""
    result = {
        "start": start,
        "end": end,
        "gaps": gaps,
        "rhythm": rhythm,
        "mouthMatches": matched,
        "frontalCalls": sum(directed),
        "facingPauses": held,
        "multipleCats": multiple,
        "sizeRatio": growth,
        "before": prior,
        "during": during,
    }
    for i, lang in enumerate(("en", "ar")):
        result[lang] = {
            "title": title.split("|")[i],
            "reason": reason.split("|")[i],
            "note": " ".join(s.split("|")[i] for s in (caveat, alternative) if s),
        }
    return result


def summarize(events, records):
    """Use end-to-onset pauses. Singletons keep only their individual reading."""
    sequences = []
    first = 0
    for i, event in enumerate(events):
        event.pop("sequence", None)
        event["body"] = body_context(
            [r for r in records if event["start"] <= r["t"] <= event["end"]]
        )
        if i + 1 < len(events):
            following = events[i + 1]["start"]
            cut = "voting" in event and any(
                f.get("trackCut") and event["start"] < f["t"] <= following
                for f in records
            )
            if not cut and 0 <= round(following - event["end"], 2) < REPEAT_SECONDS:
                continue
        if i > first:
            group = events[first : i + 1]
            for e in group:
                e["sequence"] = len(sequences)
            sequences.append(dict(first=first, last=i, **describe(group, records)))
        first = i + 1
    return sequences
