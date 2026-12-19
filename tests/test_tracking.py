"""Known movements and failures, independent of any particular cat."""

import unittest

import numpy as np

from lynx.motion import bridge
from lynx.sequences import body_context
from lynx.tail import stabilize
from lynx.tracking import (
    Tracker,
    anatomy,
    prune_occlusions,
    refine_postures,
    transport,
    view,
)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(
            0, 255, (192, 192, 3), dtype=np.uint8
        )
        self.tracker = Tracker()
        self.frame(0)
        self.points = [None] * 17
        self.points[7] = [50.0, 100.0]
        self.points[10] = [120.0, 120.0]
        self.tracker.remember(self.points)

    def frame(self, t, image=None):
        self.tracker.append(self.image if image is None else image)
        self.tracker.predict({"t": t, "box": [10, 10, 180, 180], "count": 1})

    def test_motion_and_color(self):
        shifted = np.roll(self.image, (2, 4), axis=(0, 1))
        p = np.array([[80.0, 80.0]])
        out = transport([view(self.image), view(shifted)], p, 170)
        np.testing.assert_allclose(out, [[84, 82]], atol=0.5)
        # Identical intensity texture with different patch colours.
        recolored = shifted.copy()
        recolored[:, :, 0] = 0
        recolored[:, :, 2] = 255
        gray, _, scale = view(shifted)
        out = transport([view(self.image), (gray, recolored, scale)], p, 170)
        self.assertTrue(np.isnan(out).all())

    def test_paw_jump_and_expiration(self):
        q = np.zeros((17, 3))
        q[7] = [150, 30, 0.97]
        self.frame(0.13)
        result = self.tracker.body(q)
        self.assertIn(7, self.tracker.last["rejectedJoints"])
        self.assertIn(7, self.tracker.last["trackedJoints"])
        np.testing.assert_allclose(result[7, :2], self.points[7], atol=0.5)
        self.tracker.remember(self.points)
        self.frame(0.32)
        self.assertLess(self.tracker.body(np.zeros_like(q))[7, 2], 0.48)

    def test_swapped_paws(self):
        self.frame(0.13)
        q = np.zeros((17, 3))
        q[7] = [120, 120, 0.95]
        q[10] = [50, 100, 0.9]
        out = self.tracker.body(q)
        self.assertEqual(self.tracker.last["swappedPaws"], [7, 10])
        self.assertLess(out[7, 0], out[10, 0])

    def test_turn_cut(self):
        self.frame(0.13, np.zeros_like(self.image))
        self.assertTrue(self.tracker.last["trackCut"])
        self.assertTrue(np.isnan(self.tracker.joints).all())
        face = {"face": [[1, 1], [9, 9]], "t": 0}
        self.assertFalse(
            bridge(
                [
                    face,
                    {"t": 0.13, "box": [1, 1, 9, 9], "trackCut": True},
                    {**face, "t": 0.26},
                ]
            )
        )

    def test_tail_needs_independent_matches(self):
        sample = {"t": 0, "tailAxis": [[10, 90], [10, 10]]}
        rows = [sample, {**sample, "t": 0.13, "tailTracked": True}]
        stabilize(rows)
        self.assertTrue(all("tail" not in row for row in rows))
        rows = [{"t": i, "tail": "tailUp", "tailTracked": i > 0} for i in range(5)]
        self.assertEqual(body_context(rows)["tailSamples"], 1)
        self.assertIsNone(body_context(rows)["tail"])

    def test_camera_pan_is_not_walking(self):
        rows = []
        for i in range(5):
            bones = [None] * 17
            bones[4] = [30 + i, 60]
            bones[7] = [80 + i, 95]
            bones[10] = [98 + i, 95]
            rows.append(
                {
                    "t": i * 0.13,
                    "count": 1,
                    "box": [10 + i, 10, 115 + i, 115],
                    "posture": "stand",
                    "movement": "moving",
                    "bones": bones,
                }
            )
        refine_postures(rows)
        self.assertFalse(any(f.get("stepping") for f in rows))
        rows[2]["bones"][7][0] -= 30
        refine_postures(rows)
        self.assertEqual(rows[2]["posture"], "walk")

    def test_reject_tail_as_hind_paw(self):
        q = np.zeros((17, 3))
        q[4] = [50, 65, 0.9]
        q[16] = [60, 22, 0.95]
        anatomy(q, 170)
        self.assertEqual(q[16, 2], 0)

    def test_hide_unconnected_paw_and_rear_leg_on_tail(self):
        points = [None] * 17
        points[11:13] = [[55, 85], [61, 40]]
        points[16] = [12, 99]
        row = {"bones": points, "t": 0, "box": [0, 0, 110, 110], "trackedJoints": [11]}
        prune_occlusions([row])
        self.assertFalse(any(points))
        self.assertEqual(row["trackedJoints"], [])
