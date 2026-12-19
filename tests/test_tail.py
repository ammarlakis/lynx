import unittest

import numpy as np

from lynx.tail import projection, stabilize


class TestTail(unittest.TestCase):
    def test_silhouette(self):
        mask = np.zeros((257, 257), np.uint8)
        mask[95:215, 85:175] = 1
        root = np.array([130.0, 102.0])
        head = np.array([130.0, 196.0])
        self.assertIsNone(projection(mask, root, head))
        mask[30:102, 121:139] = 1
        tip = projection(mask, root, head)
        self.assertTrue(abs(tip[0] - 130) < 10 and tip[1] <= 35)
        mask[:30, 121:139] = 1
        self.assertIsNone(projection(mask, root, head))

    def test_stability(self):
        def sample(t, p):
            return {"t": t, "tailAxis": [[100, 100], p]}

        rows = [
            sample(0, [100, 50]),
            sample(0.25, [101, 49]),
            sample(0.4, [150, 101]),
            sample(1.3, [160, 104]),
        ]
        stabilize(rows)
        self.assertEqual(rows[0]["tail"], "tailUp")
        self.assertEqual(rows[1]["tail"], "tailUp")
        self.assertNotIn("tailAxis", rows[2])
        self.assertNotIn("tail", rows[3])
