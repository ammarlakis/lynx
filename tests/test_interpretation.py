"""Known test signals, not a validation of cat intent."""

import json
import unittest

import numpy as np

from lynx.interpretation import RATE, explain, pitch


def note(start, end, duration=1.2):
    phase = (
        np.cumsum(np.linspace(start, end, round(duration * RATE))) * 2 * np.pi / RATE
    )
    return 0.25 * np.sin(phase) + 0.1 * np.sin(2 * phase)


def face(t):
    p = np.zeros((48, 2))
    p[[8, 9], 0] = 120
    p[16] = [60, 90]
    return {"t": t, "face": p.tolist(), "count": 1, "mouth": "open"}


def event(start=0, source="matched"):
    return {"start": start, "end": start + 1.2, "source": source}


class TestInterpretation(unittest.TestCase):
    def test_pitch_contour(self):
        for start, end, tone in [
            (300, 500, "rise"),
            (500, 300, "fall"),
            (390, 390, "flat"),
        ]:
            p = pitch(note(start, end))
            self.assertEqual(p["tone"], tone)
            self.assertGreater(p["coverage"], 0.9)

    def test_stronger_harmonic(self):
        phase = np.arange(RATE) * 2 * np.pi * 350 / RATE
        p = pitch(0.21 * np.sin(phase) + 0.4 * np.sin(3 * phase))
        self.assertAlmostEqual(p["startHz"], 350, delta=4)

    def test_unknown(self):
        for x in [
            np.zeros(RATE),
            np.random.default_rng(10).normal(size=RATE),
            np.zeros(22),
        ]:
            p = pitch(x)
            self.assertEqual(p["tone"], "unclear")
            self.assertIsNone(p["semitones"])

    def test_repeated_long_notes_keep_contour(self):
        rows = [face(t) for t in [0.3, 0.5, 2.1, 2.5]]
        events = [event(), event(2)]
        explain(events, np.r_[note(300, 500), np.zeros(12800), note(500, 300)], rows)
        self.assertEqual([e["line"] for e in events], ["callRise", "repeatFall"])
        self.assertEqual(events[1]["previousContactGap"], 0.8)
        self.assertTrue(events[1]["interpretation"]["ar"]["explanation"])
        json.dumps(events, allow_nan=False)

    def test_insufficient_evidence(self):
        for source, rows, signal, basis in [
            ("matched", [face(0.25)], note(350, 550), "noDirection"),
            ("matched", [face(0.25), face(0.5)], np.zeros(20000), "weakPitch"),
            ("audio", [face(0.25), face(0.5)], note(350, 330), "audioOnly"),
            (
                "matched",
                [face(0.25), {**face(0.5), "count": 2}],
                note(320, 400),
                "noDirection",
            ),
        ]:
            e = event(source=source)
            explain([e], signal, rows)
            self.assertFalse(e["dialogue"])
            self.assertEqual(e["basis"], basis)

    def test_bends(self):
        self.assertEqual(pitch(np.r_[note(320, 500), note(500, 320)])["tone"], "arch")
        self.assertEqual(pitch(np.r_[note(480, 320), note(320, 480)])["tone"], "dip")
