"""Geometry and temporal gates for tentative locations of hidden body parts."""

import unittest

import cv2
import numpy as np

from lynx.limbs import capture, choose_paths, estimate, limb_peaks, recover_legs, zones
from lynx.motion import timeline


def sample(i, tail=True):
    points = [[134, 216], [122, 216], [128, 222], [128, 174], [128, 87]] + [None] * 12
    row = {
        "t": i / 8,
        "count": 1,
        "box": [14, 14, 242, 242],
        "poseNodes": points + [None] * 6,
        "bones": points.copy(),
        "inferredJoints": [4],
        "torso": True,
    }
    mask = np.zeros((257, 257), np.uint8)
    cv2.ellipse(mask, (128, 151), (39, 78), 0, 0, 360, 1, -1)
    if tail:
        cv2.rectangle(mask, (118, 21), (138, 92), 1, -1)
    crop = np.repeat((mask * 185)[:, :, None], 3, axis=2)
    capture(row, np.zeros((17, 3)), crop, mask, (257, 257))
    return row


class TestLimbs(unittest.TestCase):
    def test_tail_and_attachment_areas_are_display_only(self):
        rows = [sample(i) for i in range(5)]
        estimate(rows)
        f = rows[2]
        self.assertEqual(f["tailHint"], "tailUp")
        self.assertNotIn("tail", f)
        self.assertNotIn("tailAxis", f)
        self.assertEqual(f["tailEstimate"][0], f["poseNodes"][4])
        self.assertNotIn("_evidence", f)
        front1, front2, rear1, rear2 = f["legRegions"]
        self.assertLess(front2[0], 128)
        self.assertGreater(front1[0], 128)
        self.assertGreater(front2[1], rear2[1])
        self.assertGreater(front1[1], rear1[1])
        self.assertEqual(f["poseNodes"][5:17], [None] * 12)
        self.assertEqual(f["bones"][5:], [None] * 12)
        keys = timeline({"frames": rows, "width": 257, "height": 257, "duration": 0.6})
        self.assertGreater(max(keys["tail"]), 0.9)

    def test_round_body_has_no_extra_tail(self):
        rows = [sample(i, False) for i in range(4)]
        estimate(rows)
        self.assertFalse(any(f.get("tailEstimate") for f in rows))

    def test_unrelated_images_cannot_validate_each_other(self):
        for change in ({"trackCut": True}, {"count": 2}, {"t": 0.9}):
            rows = [sample(0), sample(1)]
            rows[1].update(change)
            estimate(rows)
            for f in rows:
                self.assertNotIn("legRegions", f)
                self.assertNotIn("tailEstimate", f)
                self.assertNotIn("_evidence", f)

    def test_conflicting_peak_on_tail_is_not_a_paw(self):
        row = sample(0)
        p = np.full((17, 2), np.nan)
        p[3:5] = [[64, 83], [64, 39]]
        peaks = np.zeros((17, 3))
        peaks[13] = [65, 12, 0.91]
        peaks[10] = [51, 111, 0.42]
        self.assertEqual(set(limb_peaks(row, p, peaks, np.ones((129, 129)))), {10})
        self.assertFalse(limb_peaks(row, p, peaks, np.zeros((129, 129))))
        self.assertIsNone(zones(p, np.ones((129, 129))))

    def test_nearby_bend_recovers_a_missing_middle_joint(self):
        rows = [sample(i) for i in (0, 1)]
        rows[0]["bones"][5:8] = [[118, 173], [112, 191], [118, 214]]
        rows[1]["poseNodes"][5:8] = [[119, 174], None, [119, 215]]
        recover_legs(rows, {})
        self.assertEqual(rows[1]["limbEstimates"], [6])
        self.assertIsNone(rows[1]["bones"][6])
        self.assertLess(rows[1]["poseNodes"][6][0], 119)
        self.assertIsNone(rows[1]["poseNodes"][10])

    def test_selection_rejects_a_one_frame_flip(self):
        up = np.array([0.0, -0.25])
        side = np.array([0.25, 0.0])
        paths = choose_paths(
            [sample(i) for i in range(3)],
            {0: [(0.9, up)], 1: [(0.85, side), (0.8, up)], 2: [(0.9, up)]},
        )
        np.testing.assert_array_equal(paths[1], up)

    def test_short_gap_only_between_compatible_directions(self):
        rows = [sample(0), sample(1), sample(2, False), sample(3), sample(4)]
        estimate(rows)
        self.assertTrue(rows[2]["tailBridged"])
        self.assertNotIn("tailAxis", rows[2])
