"""Ambiguous detections may continue a track but cannot establish one."""

import unittest

import numpy as np

from lynx.acquisition import associate, unrotate
from lynx.limbs import profile_tail
from lynx.skeleton import anchored_torso, coat_mask, skeleton_points, torso


def box(x, confidence=0.8):
    return np.array([x, 10]), np.array([x + 100, 90]), confidence


class AcquisitionTests(unittest.TestCase):
    def test_rolled_head_gap_does_not_invent_a_spine(self):
        for cut, expected in [(False, False), (True, True)]:
            frames = [{"t": t, "count": 1, "bones": [None] * 17} for t in (0, 0.3, 0.6)]
            for f in (frames[0], frames[-1]):
                f.update(faceTurn=2, face=[[15, 15]] * 48)
            frames[1].update(
                trackCut=cut,
                torso=[[10 + i * 10, 10] for i in range(8)],
                torsoInterpolated=True,
            )
            skeleton_points(frames)
            self.assertEqual(bool(frames[1]["poseNodes"][4]), expected)
            self.assertEqual("torsoInterpolated" in frames[1], expected)

    def test_spine_stops_before_a_fluffy_tail(self):
        row = {"bones": [[40, 118], [40, 138], [36, 128]] + [None] * 14}
        mask = np.zeros((257, 257), np.uint8)
        mask[99:158, 16:148] = 1
        mask[121:136, 136:205] = 1
        mask[108:149, 176:239] = 1
        points = torso(row, mask, np.array([128.5, 128.5]), 257)
        self.assertTrue(104 < points[3][0] < 152)

    def test_quarter_turns_on_nonsquare_frame(self):
        im = np.arange(5 * 9).reshape(5, 9)
        for turn in (1, 2, 3):
            rotated = np.rot90(im, turn)
            y, x = np.indices(rotated.shape)
            u, v = unrotate(np.column_stack([x.ravel(), y.ravel()]), im.shape, turn).T
            np.testing.assert_array_equal(im[v, u], rotated.ravel())

    def test_weak_box_needs_a_nearby_cat_in_either_direction(self):
        weak = [[box(2, 0.01)], [], [box(10, 0.02)], [box(220, 0.11)]]
        none = associate([[]] * 4, weak, [False] * 4, 0.13)
        self.assertFalse(any(candidates for candidates, _ in none))
        found = associate([[], [box(3)], [], []], weak, [False] * 4, 0.13)
        self.assertEqual(
            [source for _, source in found], ["adjacent", None, "adjacent", None]
        )
        self.assertFalse(found[-1][0])

    def test_cut_multiple_and_timeout(self):
        weak = [[], [box(2, 0.1)]]
        for first, cut, dt in [
            ([box(1)], True, 0.13),
            ([box(1), box(101)], False, 0.13),
            ([box(1)], False, 2),
        ]:
            found = associate([first, []], weak, [False, cut], dt)
            self.assertFalse(found[1][0])

    def test_search_box_requires_compatible_endpoints(self):
        for end, expected in [(5, "bracketed"), (155, None)]:
            found = associate([[box(1)], [], [box(end)]], [[]] * 3, [False] * 3, 0.13)
            self.assertEqual(found[1][1], expected)
            if expected:
                self.assertEqual(found[1][0][0][2], 0)
                self.assertEqual(found[1][0][0][0][0], 3)

    def test_bright_background_cannot_seed_a_spine(self):
        patch = np.full((257, 257, 3), 255, np.uint8)
        empty = np.zeros((257, 257), bool)
        self.assertFalse(coat_mask(patch, empty).any())
        patch[:88] = patch[166:] = 0
        mask = coat_mask(patch, empty)
        peaks = np.array(
            [
                [45, 115, 0.45],
                [45, 130, 0.4],
                [42, 123, 0.4],
                [85, 122, 0.35],
                [204, 124, 0.35],
            ]
        )
        self.assertIsNotNone(anchored_torso(peaks, mask, np.array([128.5] * 2), 257))
        self.assertIsNone(anchored_torso(peaks, empty, np.array([128.5] * 2), 257))

    def test_tail_needs_an_edge_pair_and_rear_landmarks(self):
        p = np.full((17, 2), np.nan)
        p[3:5] = [[27, 60], [88, 60]]
        p[11:14] = [[82, 69], [82, 86], [78, 101]]
        image = np.zeros((129, 129, 3), np.uint8)
        limits = np.array([[0, 0], [129, 129]])
        half = np.array([57, 52])
        self.assertFalse(profile_tail(p, image, limits, half))
        image[56:65, 85:120] = 180
        candidates = profile_tail(p, image, limits, half)
        self.assertTrue(any(abs(tip[1] - 60) < 5 for _, tip in candidates))
        p[11:] = np.nan
        self.assertFalse(profile_tail(p, image, limits, half))
