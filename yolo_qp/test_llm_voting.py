import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from build_frame_viewer import read_batches
from llm_perframe import TrackRetention, ask_json, batch_prompt, parse_batch


class VoteTest(unittest.TestCase):
    def test_ballot_can_include_more_tracks_than_the_output_budget(self):
        frames = {1: [{"id": i, "cls": "car", "conf": 0.9} for i in range(1, 5)]}
        scene = {"scene_type": "Street", "summary": "Cars"}
        self.assertIn("Include multiple distinct IDs", batch_prompt(frames, [1], scene))
        ballot, dropped = parse_batch({"important_by_frame": {"1": [1, 2, 3, 4, 4]}}, frames, [1])
        self.assertEqual((ballot, dropped), ({1: [1, 2, 3, 4]}, 1))

    def test_retention_with_one_vote_has_no_time_limit_and_respects_budget(self):
        tracks = [{"id": i, "cls": "car"} for i in range(1, 5)]
        state = TrackRetention(max_obj=3)
        self.assertEqual(state.select(1, tracks, {1: 1, 2: 1, 3: 1}), [1, 2, 3])
        for frame in range(2, 25):
            self.assertEqual(state.select(frame, tracks, {1: 1, 2: 1, 3: 1, 4: 1}), [1, 2, 3])
        self.assertEqual(state.select(25, tracks, {1: 1}), [1, 2, 3])
        self.assertEqual(state.select(26, tracks, {1: 1}), [1, 2, 3])
        self.assertEqual(state.select(27, tracks, {1: 1, 4: 1}), [1, 4])

    def test_confirmed_active_track_keeps_its_slot_against_new_unanimous_tracks(self):
        state = TrackRetention(max_obj=3)
        detections = [{"id": i, "cls": "car"} for i in (18, 19, 20)]
        person = {"id": 7, "cls": "person"}
        self.assertEqual(state.select(433, [person, *detections],
                                      {7: 2, 18: 3, 19: 3, 20: 2}), [7, 18, 19])
        self.assertEqual(state.select(434, [person, *detections],
                                      {7: 2, 18: 3, 19: 3, 20: 3}), [7, 18, 19])
        self.assertEqual(state.select(435, [person, *detections],
                                      {7: 1, 18: 3, 19: 3, 20: 3}), [7, 18, 19])

    def test_retention_resets_on_class_change_and_missing_detection(self):
        car = {"id": 4, "cls": "car"}
        person = {"id": 4, "cls": "person"}
        state = TrackRetention(max_obj=3)
        self.assertEqual(state.select(1, [car], {4: 2}), [4])
        self.assertEqual(state.select(2, [car], {}), [4])
        self.assertEqual(state.select(3, [car], {}), [4])
        self.assertEqual(state.select(4, [car], {}), [])
        self.assertEqual(state.select(5, [car], {4: 2}), [4])
        self.assertEqual(state.select(6, [person], {}), [])
        self.assertEqual(state.select(7, [car], {4: 2}), [4])
        self.assertEqual(state.select(9, [car], {}), [])

    def test_one_attempt_does_not_retry_invalid_json(self):
        with patch("llm_perframe.generate", return_value=("invalid JSON", None)) as generate:
            with self.assertRaises(SystemExit):
                ask_json(None, None, "Select a track", 40, max_attempts=1)
            generate.assert_called_once()

    def test_viewer_reads_separate_votes_and_legacy_traces(self):
        events = []
        for vote in (1, 2, 3):
            events.extend([
                {"frames": [1], "vote": vote, "event": "request", "input": "Same question"},
                {"frames": [1], "vote": vote, "event": "response", "output": f"Answer {vote}"},
            ])
        events.extend([
            {"frames": [1], "event": "consensus",
             "votes_by_frame": {"1": {"4": 1}}, "held_by_frame": {"1": [4]},
             "passes": 3, "minimum_votes": 2},
            {"frames": [2], "event": "request", "input": "Legacy question"},
            {"frames": [2], "event": "response", "output": "Legacy answer"},
        ])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text("\n".join(json.dumps({"stage": "local_batch", **e}) for e in events))
            voted, legacy = read_batches(path)

        self.assertEqual(voted["prompt"], "Same question")
        self.assertEqual([run["response"] for run in voted["runs"]],
                         ["Answer 1", "Answer 2", "Answer 3"])
        self.assertEqual(voted["voting"]["votes_by_frame"], {"1": {"4": 1}})
        self.assertEqual(voted["voting"]["held_by_frame"], {"1": [4]})
        self.assertEqual(legacy["runs"], [{"number": 1, "response": "Legacy answer"}])
        self.assertNotIn("voting", legacy)
