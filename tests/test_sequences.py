"""Checks of timing and heuristic behaviour, independent of any recording."""

import json
import unittest

import numpy as np

from lynx.interpretation import refine_bounds
from lynx.sequences import summarize
from tests.test_interpretation import face, note


def call(t, matched=True):
    return {
        "start": t,
        "end": t + 1,
        "source": "matched" if matched else "audio",
        "frontMouthFrames": 2 if matched else 0,
    }


class SequenceTests(unittest.TestCase):
    def test_timing(self):
        calls = [call(0), call(6), call(12.05, False), call(20)]
        records = [dict(face(t), mouth="closed") for t in (2, 3, 4)]
        (seq,) = summarize(calls, records)
        self.assertEqual(seq["gaps"], [5, 5.05])
        self.assertEqual(seq["rhythm"], "regular")
        self.assertEqual(seq["facingPauses"], 1)
        self.assertEqual(seq["mouthMatches"], 2)
        self.assertNotIn("sequence", calls[-1])
        self.assertIn("social", seq["en"]["title"])
        self.assertTrue(seq["ar"]["note"])
        json.dumps(seq, allow_nan=False)

    def test_tentative_approach(self):
        records = [
            dict(
                face(t / 5),
                box=[0, 0, size, size],
                movement="moving",
                posture="stand",
                tail="tailUp",
            )
            for t, size in enumerate([10] * 25 + [25] * 60)
        ]
        calls = [call(10), call(15, False)]
        (seq,) = summarize(calls, records)
        self.assertIn("greeting", seq["en"]["title"])
        for r in records:
            r.pop("tail")
        (seq,) = summarize(calls, records)
        self.assertNotIn("greeting", seq["en"]["title"])
        self.assertIn("attention", seq["en"]["title"])
        for r in records[50:]:
            r["posture"] = "low"
        (seq,) = summarize(calls, records)
        self.assertIn("Mixed", seq["en"]["title"])
        records[70]["count"] = 2
        (seq,) = summarize(calls, records)
        self.assertTrue(seq["multipleCats"])
        self.assertNotIn("greeting", seq["en"]["title"])

    def test_weak_evidence(self):
        self.assertEqual(summarize([], []), [])
        self.assertEqual(summarize([call(0), call(7)], []), [])
        (seq,) = summarize([call(0, False), call(5, False), call(7, False)], [])
        self.assertEqual(seq["rhythm"], "closer")
        self.assertIn("unclear", seq["en"]["title"])
        self.assertNotIn("response", seq["en"]["title"])

    def test_tone_bounds(self):
        signal = np.r_[
            np.zeros(3200), note(400, 330, 1.5), np.zeros(3200), note(400, 330, 1)
        ]
        e = call(0.35)
        refine_bounds([e], signal)
        self.assertAlmostEqual(e["start"], 0.2, delta=0.04)
        self.assertAlmostEqual(e["end"], 1.7, delta=0.04)
        self.assertEqual(e["detectedBounds"], [0.35, 1.35])

    def test_separate_events(self):
        calls = [call(0), call(1.5)]
        refine_bounds(calls, note(340, 350, 2.5))
        self.assertLess(calls[0]["end"], calls[1]["start"])
        e = call(1)
        refine_bounds([e], np.zeros(48000))
        self.assertEqual(e, call(1))
