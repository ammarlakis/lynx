"""Run from this directory with python -m unittest."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lynx.calls import runs
from lynx.engine import Models, expression, posture, sound


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = Models()

    def test_face_is_opt_in(self):
        self.assertIsNone(
            self.models.face(np.zeros((64, 64, 3)), np.zeros(2), np.ones(2) * 64)
        )

    def test_blank(self):
        self.assertEqual(self.models.detect(np.zeros((390, 640, 3), np.uint8)), [])

    def test_no_sound_no_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls, wave = sound(
                self.models,
                np.zeros(32000, np.float32),
                [{"count": 1, "t": 0.4, "mouth": "open", "gap": 0.3}],
                0.125,
                Path(tmp),
                lambda _: None,
            )
            self.assertEqual(calls, [])
            self.assertEqual(max(wave), 0)

    def test_no_cat_no_event(self):
        class Fake:
            def audio(self, frame):
                return np.ones(521)

        with tempfile.TemporaryDirectory() as tmp:
            samples = np.sin(np.arange(32000) * 0.15).astype("float32")
            calls, _ = sound(
                Fake(),
                samples,
                [{"count": 0, "t": 0.0}],
                0.133,
                Path(tmp),
                lambda _: None,
            )
            self.assertEqual(calls, [])

    def test_low_confidence(self):
        self.assertEqual(expression(np.zeros((48, 2)), np.zeros((17, 3))), {})
        self.assertEqual(
            posture(np.zeros((17, 3)), np.zeros(2), np.ones(2) * 640)[1], "partial"
        )

    def test_visible_stance(self):
        q = np.zeros((17, 3))
        q[[3, 4, 7, 13]] = [
            [100, 100, 0.9],
            [300, 90, 0.9],
            [100, 285, 0.9],
            [300, 270, 0.9],
        ]
        self.assertEqual(posture(q, np.zeros(2), np.ones(2) * 400)[1], "stand")

    def test_short_gaps(self):
        self.assertEqual(list(runs([0, 2, 3, 7, 8], 2)), [(0, 3), (7, 8)])
        self.assertEqual(list(runs([], 1)), [])


if __name__ == "__main__":
    unittest.main()
