"""EOS configuration precedence without constructing a model or a device."""

import unittest
from types import SimpleNamespace

from infinilm.infer_engine import InferEngine


class EosTokenIdTest(unittest.TestCase):
    def test_eos_precedence(self):
        for generation_eos, model_eos, expected in [
            (0, 7, [0]),
            (0, 0, [0]),
            (None, 0, [0]),
            (None, 7, [7]),
            (None, None, []),
            (7, 0, [7]),
            ([0, 7], 8, [0, 7]),
            ([], 8, [8]),
            (None, [0, 8], [0, 8]),
            (2, 8, [2]),
        ]:
            with self.subTest(generation_eos=generation_eos, model_eos=model_eos):
                engine = SimpleNamespace(
                    hf_generation_config={"eos_token_id": generation_eos},
                    hf_config={"eos_token_id": model_eos},
                )
                self.assertEqual(InferEngine.eos_token_id.fget(engine), expected)

    def test_eos_unspecified(self):
        engine = SimpleNamespace(hf_generation_config={}, hf_config={})
        self.assertEqual(InferEngine.eos_token_id.fget(engine), [])


if __name__ == "__main__":
    unittest.main()
