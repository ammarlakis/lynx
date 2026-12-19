"""Framing continuity and MP4 integration checks with synthetic input."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lynx.motion import between, timeline
from lynx.movie import encode


def fixture(sequence):
    frames = []
    for i, mode in enumerate(sequence):
        r = {"t": i / 7.5, "count": int(mode != "-")}
        if mode != "-":
            r.update(box=[12, 10, 224, 174], bones=[None] * 17)
        if mode == "F":
            r.update(
                face=[[75 + j % 8 * 10, 54 + j // 8 * 9] for j in range(48)],
                ears=[37, 32],
                tilt=6,
                eyes="wide",
                mouth="open",
            )
        frames.append(r)
    return {
        "frames": frames,
        "duration": len(frames) / 7.5,
        "height": 180,
        "width": 320,
        "wave": [],
        "events": [],
    }


class TestTracking(unittest.TestCase):
    def test_isolated_miss_keeps_framing(self):
        report = fixture("FFFFFBFFFFF")
        path = timeline(report)
        self.assertIn("5", path["bridges"])
        self.assertNotIn("face", report["frames"][5])
        self.assertGreater(min(path["focus"]), 0.99)
        self.assertEqual(len(path["sample"]), 44)

    def test_one_glimpse_does_not_snap_to_face(self):
        self.assertEqual(max(timeline(fixture("BBBBBFBBBBB"))["focus"]), 0)

    def test_face_body_loss_reacquisition(self):
        keys = timeline(fixture("FFFFFFBBBBBBB-------FFFFFF"))
        self.assertLess(max(abs(np.diff(keys["focus"]))), 0.1)
        self.assertLess(max(abs(np.diff(keys["face"]))), 0.23)
        self.assertEqual(keys["face"][60], 0)
        self.assertEqual(keys["visible"][60], 0)
        self.assertGreater(keys["face"][-1], 0.9)
        self.assertTrue(np.isfinite(keys["auto"]).all())

    def test_points_interpolate_and_occluded_joints_hide(self):
        self.assertEqual(
            between(
                [{"bones": [[0, 6], None]}, {"bones": [[8, 4], [1, 1]]}], 0.25, "bones"
            ),
            [[2, 5.5], None],
        )

    def test_silent_wide_video(self):
        r = fixture("FFFFF---")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "report.json").write_text(json.dumps(r))
            (folder / "motion.json").write_text(json.dumps(timeline(r)))
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:s=320x180:r=30",
                    "-frames:v",
                    "32",
                    str(folder / "clip.mp4"),
                ],
                check=True,
            )
            out = folder / "out.mp4"
            encode(folder, "ar", out, lambda _: None)
            data = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "stream=codec_name,width,height,nb_frames",
                        "-of",
                        "json",
                        str(out),
                    ]
                )
            )
            self.assertEqual(
                data["streams"],
                [
                    {
                        "codec_name": "h264",
                        "width": 1920,
                        "height": 1080,
                        "nb_frames": "32",
                    }
                ],
            )
