import unittest

from llm_perframe import SelectionHistory, batch_prompt


class SelectionHistoryTest(unittest.TestCase):
    def setUp(self):
        car = {"id": 1, "cls": "car", "conf": 0.9}
        person = {"id": 2, "cls": "person", "conf": 0.8}
        bicycle = {"id": 3, "cls": "bicycle", "conf": 0.7}
        truck = {"id": 9, "cls": "truck", "conf": 0.8}
        self.frames = {
            1: [car, car, truck], 2: [person], 3: [car, person],
            4: [car, person], 5: [car, person, bicycle],
        }

    def test_rates_use_previous_appearances_per_track(self):
        history = SelectionHistory(recent_limit=1)
        history.record_batch(self.frames, [1, 2, 3], {1: [1, 9]})
        history.record_batch(self.frames, [4], {4: [1]})

        scene = {"scene_type": "Street", "summary": "People and vehicles"}
        prompt = batch_prompt(self.frames, [5], scene, history)

        self.assertIn("id1 car: visible 75.0% (3/4), selected 66.7% (2/3)", prompt)
        self.assertIn("id2 person: visible 75.0% (3/4), selected 0.0% (0/3)", prompt)
        self.assertIn("Previous selections for continuity:\nframe 4: id1 car", prompt)
        self.assertIn("id1 car (conf 0.90; selected before: yes)", prompt)
        self.assertIn("id2 person (conf 0.80; selected before: no)", prompt)
        self.assertIn("id3 bicycle (conf 0.70; selected before: no)", prompt)
        self.assertNotIn("frame 1:", prompt)
        self.assertIn("id3 bicycle: visible 0.0% (0/4), selected n/a", prompt)
        self.assertNotIn("id9 truck:", prompt)

    def test_disabling_recent_frame_list_preserves_track_rates(self):
        history = SelectionHistory(recent_limit=0)
        self.assertEqual(history.prompt_context(self.frames, [1]), "")
        history.record_batch(self.frames, [1], {1: [1]})
        context = history.prompt_context(self.frames, [2, 3])
        self.assertIn("id1 car: visible 100.0% (1/1), selected 100.0% (1/1)", context)
        self.assertNotIn("Previous selections", context)

    def test_visibility_denominator_includes_frames_without_detections(self):
        history = SelectionHistory(recent_limit=0)
        history.record_batch(self.frames, [1, 3], {1: [1]})
        context = history.prompt_context(self.frames, [4, 5])
        self.assertIn("id1 car: visible 66.7% (2/3), selected 50.0% (1/2)", context)

    def test_reused_id_with_a_different_class_has_separate_history(self):
        frames = {1: [{"id": 4, "cls": "person", "conf": 0.9}],
                  2: [{"id": 4, "cls": "car", "conf": 0.9}],
                  3: [{"id": 4, "cls": "car", "conf": 0.9}]}
        scene = {"scene_type": "Street", "summary": "People and vehicles"}
        history = SelectionHistory(recent_limit=6)
        history.record_batch(frames, [1], {1: [4]})

        prompt = batch_prompt(frames, [2], scene, history)
        self.assertIn("id4 car (conf 0.90; selected before: no)", prompt)
        self.assertNotIn("id4 person", prompt)

        history.record_batch(frames, [2], {2: [4]})
        prompt = batch_prompt(frames, [3], scene, history)
        self.assertIn("id4 car (conf 0.90; selected before: yes)", prompt)
        self.assertIn("id4 car: visible 50.0% (1/2), selected 100.0% (1/1)", prompt)
