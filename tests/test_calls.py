"""Audio windows and mouth samples with known temporal alignment."""

import unittest

import numpy as np

from lynx.calls import detect_calls
from tests.test_interpretation import face, note


class TestCallDetection(unittest.TestCase):
    def setUp(self):
        self.samples = np.zeros(32000)
        self.samples[8000:16000] = note(460, 340, 0.5)
        self.sp = np.zeros((101, 121))
        self.sp[25:50, 21] = 1
        self.scores = np.zeros((20, 4))
        self.scores[3:13, :2] = [0.8, 0.7]
        self.rows = [dict(face(t), gap=0.24) for t in (0.6, 0.74, 0.87)]

    def detect(self):
        return detect_calls(self.samples, self.sp, self.rows, self.scores, 0.13)

    def test_trim_window_and_measure_call(self):
        (call,) = self.detect()
        self.assertLessEqual(abs(call["start"] - 0.5), 0.03)
        self.assertLessEqual(abs(call["end"] - 1), 0.03)
        self.assertEqual(call["tone"], "fall")
        self.assertEqual(call["acoustics"]["jawSamples"], 3)
        self.assertTrue(call["dialogue"])

    def test_loud_transient_and_open_mouth_alone(self):
        self.samples[:] = 0
        self.samples[11000] = 0.9
        self.sp[:] = 0
        self.sp[34] = 10
        self.assertEqual(self.detect(), [])

    def test_strong_sound_bridges_a_short_visual_dropout(self):
        self.rows = [{"t": 1.95, "count": 1}]
        (call,) = self.detect()
        self.assertEqual(call["source"], "audio")
        self.assertFalse(call["dialogue"])
        self.scores[:, 1] *= 0.5
        self.assertEqual(self.detect(), [])

    def test_single_jaw_frame_does_not_assign_a_speaker(self):
        self.rows = self.rows[:1]
        (call,) = self.detect()
        self.assertEqual(call["source"], "audio")

    def test_competing_audio_withholds_dialogue(self):
        for channel in (2, 3):
            self.scores[:, 2:] = 0
            self.scores[:, channel] = 0.85
            (call,) = self.detect()
            self.assertEqual(call["basis"], "uncertainAudio")
            self.assertFalse(call["dialogue"])
            self.assertTrue(call["interpretation"]["ar"]["explanation"])

    def test_silence_between_calls_splits_a_broad_classification(self):
        self.sp[65:90, 21] = 1
        self.samples[20800:28800] = note(410, 380, 0.5)
        self.scores[12:19, :2] = [0.9, 0.8]
        first, second = self.detect()
        self.assertGreater(second["start"] - first["end"], 0.20)
