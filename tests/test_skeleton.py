"""Display geometry must stay independent of the behaviour measurements."""

import unittest

import cv2
import numpy as np

from lynx.skeleton import finish, follow, skeleton_points, torso
from lynx.tracking import view


def sample(t):
    return {"count": 1, "box": [0, 0, 257, 257], "t": t, "bones": [None] * 17}


class SkeletonTests(unittest.TestCase):
    def outline(self):
        row = sample(0)
        row["bones"][:3] = [[48, 118], [48, 138], [42, 128]]
        mask = np.zeros((257, 257), np.uint8)
        cv2.ellipse(mask, (126, 128), (104, 40), 0, 0, 360, 1, -1)
        return torso(row, mask, np.array([128.5, 128.5]), 257)

    def test_silhouette_requires_a_head_and_thick_body(self):
        row = sample(0)
        mask = np.zeros((257, 257), np.uint8)
        mask[124:132, 10:230] = 1
        row["bones"][:3] = [[48, 126], [48, 130], [42, 128]]
        self.assertIsNone(torso(row, mask, np.array([128.5, 128.5]), 257))
        self.assertEqual(len(self.outline()), 8)

    def test_outline_support_does_not_invent_limbs(self):
        frames = [sample(i / 8) for i in range(3)]
        frames[0]["torso"] = frames[2]["torso"] = self.outline()
        finish(frames)
        skeleton_points(frames)
        f = frames[1]
        self.assertTrue(f["torsoInterpolated"])
        self.assertEqual(f["inferredJoints"], [3, 4])
        self.assertEqual(f["bones"], [None] * 17)
        self.assertEqual(f["poseNodes"][5:17], [None] * 12)
        self.assertTrue(all(f["poseNodes"][17:23]))

    def test_isolated_outline_and_cut(self):
        frames = [sample(0), sample(0.1)]
        for row in frames:
            row["torso"] = self.outline()
        frames[1]["trackCut"] = True
        finish(frames)
        self.assertFalse(any("torso" in f for f in frames))

    def test_limb_bridging(self):
        for end, x, cut, count, expected in [
            (0.25, 111, False, 1, [106.0, 170.0]),
            (0.25, 225, False, 1, None),
            (0.55, 111, False, 1, None),
            (0.25, 111, True, 1, None),
            (0.25, 111, False, 0, None),
        ]:
            frames = [sample(0), sample(end / 2), sample(end)]
            frames[0]["bones"][7] = [101, 170]
            frames[2]["bones"][7] = [x, 170]
            frames[1].update(trackCut=cut, count=count)
            skeleton_points(frames)
            self.assertEqual(frames[1]["poseNodes"][7], expected)
            self.assertIsNone(frames[1]["bones"][7])

    def test_motion_can_recover_the_opening_in_reverse(self):
        frames = [sample(0), sample(0.13)]
        frames[1]["bones"][3:5] = [[80, 120], [180, 120]]
        frames[0]["bones"][4] = [174, 120]
        skeleton_points(frames)
        image = np.random.default_rng(42).integers(
            0, 256, (257, 257, 3), dtype=np.uint8
        )
        cache = {i: view(np.roll(image, int(6 * i), axis=1)) for i in (0, 0.5, 1)}
        follow(frames, cache, 1, 0, -1)
        self.assertTrue(frames[0]["torsoFlow"])
        np.testing.assert_allclose(frames[0]["poseNodes"][3], [74, 120], atol=1)
        self.assertEqual(frames[0]["inferredJoints"], [3])
