"""/completions must map the budget ValueError to 400 like the chat paths.

Deepseek round-4 finding: the last amend only touched the chat entries and
inference_server's /completions kept raising 500 for over-budget prompts.
"""

import unittest


class TestCompletionsValueErrorMapping(unittest.TestCase):
    def _handler_source(self, name):
        import inspect

        from infinilm.server import inference_server

        handler = getattr(inference_server.InferenceServer, name)
        return inspect.getsource(handler)

    def test_completions_maps_value_error_to_400(self):
        src = self._handler_source("_completions")
        self.assertIn("except RequestBudgetError", src)
        self.assertIn("invalid_request_error", src)
        self.assertIn("status_code=400", src)

    def test_all_three_entrypoints_share_the_mapping(self):
        for name in ("_completions", "_chat", "_stream_chat"):
            with self.subTest(handler=name):
                src = self._handler_source(name)
                self.assertIn("except RequestBudgetError", src)
                self.assertIn("invalid_request_error", src)


if __name__ == "__main__":
    unittest.main()
