"""Check timing, attribution and vote gates without downloading training data."""

import json
import unittest
from unittest.mock import Mock

import numpy as np

from lynx.calls import detect_calls
from lynx.engine import MODELS
from lynx.interpretation import LABELS, explain
from lynx.sequences import summarize
from lynx.voters import CONTEXTS, Voters, mono8, spectral, tree_scores
from tests.test_interpretation import event, face, note

BRUSH, FOOD, ALONE = CONTEXTS


def ballots(a=BRUSH, b=BRUSH, c=FOOD):
    return {"yamnet": a, "perch": b, "acoustic": c}


def frames(offset=0, **kwargs):
    return [{**face(offset + t), "gap": 0.21, **kwargs} for t in (0.25, 0.5, 0.75)]


class FusionTests(unittest.TestCase):
    def reading(self, rows, votes=None, source="matched", mixed=False):
        e = dict(event(source=source), acoustics={"ambiguous": mixed})
        model = Mock()
        model.predict.return_value = votes if votes is not None else ballots()
        explain([e], note(330, 490), rows, voters=model)
        json.dumps(e, allow_nan=False)
        role = "role" + e["basis"][0].upper() + e["basis"][1:]
        for key in (e["basis"], e["line"], role, e["voting"]["reason"]):
            self.assertEqual(len(LABELS[key].split("|")), 2)
        return e

    def test_unanimity_is_a_sound_match_only(self):
        e = self.reading(frames(), ballots(FOOD, FOOD, FOOD))
        self.assertEqual(e["voting"]["audioMatch"], FOOD)
        self.assertEqual(e["voting"]["agreement"], 3)
        self.assertTrue(e["dialogue"])
        self.assertEqual(e["line"], "callRise")
        self.assertIn("three models", e["interpretation"]["en"]["explanation"])

    def test_two_votes_require_additional_support(self):
        self.assertEqual(self.reading(frames())["basis"], "voteLimited")
        for cues, support in [
            ({"earPose": ["upright"] * 2, "eyes": "wide"}, "earsEyes"),
            ({"tail": "tailUp"}, "tail"),
            ({"posture": "sit", "movement": "steady"}, "posture"),
            ({"posture": "walk", "movement": "moving"}, "posture"),
        ]:
            with self.subTest(cues=cues):
                e = self.reading(frames(**cues))
                self.assertTrue(e["dialogue"])
                self.assertEqual(e["voting"]["visual"]["support"], [support])
                self.assertIsNone(e["voting"]["audioMatch"])

    def test_caution_overrides_even_three_matching_votes(self):
        for cues, key in [
            ({"earPose": ["sideways"] * 2, "tail": "tailUp"}, "ears"),
            ({"posture": "low", "tail": "tailUp"}, "posture"),
            ({"tail": "tailDown", "posture": "walk"}, "tail"),
        ]:
            e = self.reading(frames(**cues), ballots(ALONE, ALONE, ALONE))
            self.assertFalse(e["dialogue"])
            self.assertEqual(e["basis"], "voteConflict")
            self.assertEqual(e["voting"]["visual"]["caution"], [key])

    def test_unknown_and_inferred_positions_do_not_vote(self):
        for rows in [
            frames(tail="tailUp", tailTracked=True),
            frames(tailHint="tailUp", tailEstimate=[[0, 10], [0, 0]]),
            frames(posture="stand", movement="steady", trackedJoints=[4]),
            frames(earPose=["upright"] * 2, eyes="wide", tilt=38),
            frames(earPose=["upright"] * 2, eyes="narrow"),
            [*frames()[:2], frames(tail="tailUp")[-1]],
        ]:
            self.assertEqual(self.reading(rows)["basis"], "voteLimited")

    def test_attribution_and_ties(self):
        clear = ballots(FOOD, FOOD, FOOD)
        rows = frames(tail="tailUp")
        split = self.reading(rows, ballots(BRUSH, FOOD, ALONE))
        self.assertIsNone(split["voting"]["leader"])
        self.assertEqual(split["basis"], "voteSplit")
        self.assertFalse(split["dialogue"])
        self.assertEqual(self.reading([], clear, source="audio")["basis"], "audioOnly")
        self.assertEqual(self.reading(frames(gap=0.11), clear)["basis"], "noDirection")
        self.assertEqual(self.reading(rows, {})["basis"], "voteUnavailable")
        for e in [
            self.reading(rows, clear, mixed=True),
            self.reading(frames(count=2), clear),
            self.reading(frames(trackCut=True), clear),
        ]:
            self.assertFalse(e["dialogue"])
            self.assertIsNone(e["voting"]["audioMatch"])

    def test_each_call_gets_only_its_samples_and_rows(self):
        calls = [event(), event(2)]
        model = Mock()
        model.predict.side_effect = [ballots(), ballots()]
        samples = np.r_[note(340, 500), np.zeros(12800), note(450, 330)]
        rows = frames(tail="tailUp") + frames(2, tail="tailDown")
        explain(calls, samples, rows, voters=model)
        self.assertEqual(model.predict.call_count, 2)
        np.testing.assert_array_equal(
            model.predict.call_args_list[1].args[0], samples[32000:]
        )
        self.assertEqual([e["dialogue"] for e in calls], [True, False])
        (seq,) = summarize(calls, rows)
        self.assertEqual(seq["frontalCalls"], 1)
        self.assertIn("unclear", seq["en"]["title"])
        rows.insert(3, {"t": 1.5, "trackCut": True, "count": 1})
        self.assertEqual(summarize(calls, rows), [])

    def test_missing_vote_does_not_seed_a_repeat(self):
        calls = [event(), event(2)]
        model = Mock()
        model.predict.side_effect = [ValueError("Silent input"), ballots()]
        samples = np.r_[np.zeros(32000), note(350, 480)]
        explain(calls, samples, frames() + frames(2, tail="tailUp"), voters=model)
        self.assertEqual(calls[0]["basis"], "voteUnavailable")
        self.assertEqual(calls[1]["basis"], "contact")
        self.assertIsNone(calls[1]["previousContactGap"])

    def test_sustained_frontal_view_with_open_eyes(self):
        e = self.reading(frames(eyes="open", movement="steady"))
        self.assertTrue(e["dialogue"])
        self.assertEqual(e["voting"]["visual"]["support"], ["steadyFace"])
        self.assertFalse(
            self.reading(frames(eyes="open", movement="steady")[:2])["dialogue"]
        )

    def test_jaw_cycle_can_trigger_review_but_never_dialogue(self):
        model = Mock()
        model.predict.return_value = ballots(FOOD, FOOD, FOOD)
        samples = np.zeros(32000)
        samples[8000:16000] = note(190, 180, 0.5)
        spectrum = np.zeros((101, 121))
        spectrum[25:50, 19] = 1
        scores = np.zeros((20, 4))
        rows = [dict(face(t), gap=0.24) for t in (0.6, 0.74, 0.87)]
        rows.insert(0, dict(face(0.47), mouth="closed", gap=0.01))
        rows.append(dict(face(1), mouth="closed", gap=0.03))
        args = samples, spectrum, rows, scores, 0.13
        self.assertEqual(detect_calls(*args), [])
        (e,) = detect_calls(*args, voters=model)
        self.assertTrue(e["acoustics"]["visualCandidate"])
        self.assertTrue(e["acoustics"]["ambiguous"])
        self.assertFalse(e["dialogue"])
        self.assertEqual(e["basis"], "reviewJaw")
        self.assertIsNone(e["voting"]["audioMatch"])
        rows.pop()
        self.assertEqual(detect_calls(*args, voters=model), [])
        model.predict.assert_called_once()


class AudioTests(unittest.TestCase):
    def test_features_and_bad_segments(self):
        x = mono8(note(350, 550), 16000)
        self.assertEqual(len(x), 9600)
        v = spectral(x)
        self.assertEqual(v.shape, (228,))
        self.assertTrue(np.isfinite(v).all())
        for data in [np.zeros(16000), np.ones(40), np.full(16000, np.nan)]:
            with self.assertRaises(ValueError):
                mono8(data, 16000)

    def test_tree_traversal(self):
        weights = {
            k: np.array(v)
            for k, v in {
                "roots": [0],
                "left": [1, -1, -1],
                "right": [2, -1, -1],
                "feature": [0, -2, -2],
                "cut": [2.5, 0, 0],
                "leaf": np.eye(3),
            }.items()
        }
        self.assertEqual(tree_scores(np.array([2.5]), weights).argmax(), 1)
        self.assertEqual(tree_scores(np.array([3.0]), weights).argmax(), 2)

    @unittest.skipUnless(
        (MODELS / "voters-v1.npz").exists(), "Voting weights not installed"
    )
    def test_installed_voters(self):
        votes = Voters(MODELS).predict(note(400, 300))
        self.assertEqual(set(votes), {"yamnet", "perch", "acoustic"})
        self.assertTrue(set(votes.values()).issubset(CONTEXTS))
