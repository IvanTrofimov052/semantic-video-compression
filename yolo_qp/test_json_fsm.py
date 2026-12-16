import unittest

from json_fsm import BatchFsm


class FixtureTokenizer:
    tokens = list(dict.fromkeys('{"important_by_frame":[]}0123456789,'))
    tokens += [",3", "10", '],"']

    def __len__(self):
        return len(self.tokens)

    def decode(self, tokens):
        return "".join(self.tokens[token] for token in tokens)


class BatchFsmTest(unittest.TestCase):
    def setUp(self):
        self.fsm = BatchFsm([1, 2], FixtureTokenizer(),
                            {1: [1, 3, 10, 11], 2: [15]}, max_obj=3)
        self.start = self.fsm._enter(0)

    def test_allowed_tokens_can_extend_an_id_or_add_another_id(self):
        state = self.fsm._walk(self.start, '{"important_by_frame":{"1":[1')
        allowed = {self.fsm.dec[i] for i in self.fsm.allowed(state)}
        self.assertTrue({",", ",3", "0", "1", "]"} <= allowed)

    def test_duplicates_are_forbidden_but_shared_prefixes_remain_valid(self):
        state = self.fsm._walk(self.start, '{"important_by_frame":{"1":[1,1')
        allowed = {self.fsm.dec[i] for i in self.fsm.allowed(state)}
        self.assertTrue({"0", "1"} <= allowed)
        self.assertTrue({",", "]"}.isdisjoint(allowed))
        state = self.fsm._walk(self.start, '{"important_by_frame":{"1":[],"2":[15')
        self.assertFalse(any(self.fsm.dec[i].startswith(",") for i in self.fsm.allowed(state)))

    def test_id_arrays_accept_multiple_tracks_and_enforce_frame_limits(self):
        for array in ("[]", "[1,3]", "[10,11,1]"):
            with self.subTest(array=array):
                result = self.fsm._walk(
                    self.start, f'{{"important_by_frame":{{"1":{array},"2":[15]}}}}')
                self.assertTrue(self.fsm.final(result))
        for array in ("[10,11,1,3]", "[9]", "[1,]", "[1,12]", "[1,1]", "[10,10]"):
            with self.subTest(array=array):
                result = self.fsm._walk(
                    self.start, f'{{"important_by_frame":{{"1":{array},"2":[15]}}}}')
                self.assertIsNone(result)
