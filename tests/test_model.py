import unittest
from types import SimpleNamespace
from unittest.mock import patch

from model import LocalModel


class LocalModelTests(unittest.TestCase):
    def test_interactive_chat_tolerates_missing_usage_but_benchmark_does_not(self) -> None:
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message={"role": "assistant", "content": "done"},
                    finish_reason="stop",
                )
            ],
            model="fake-model",
            usage=None,
        )
        model = object.__new__(LocalModel)

        with patch.object(LocalModel, "_create_completion", return_value=response):
            self.assertEqual(model.chat([])["content"], "done")
            with self.assertRaisesRegex(RuntimeError, "token usage"):
                model.complete([])

    def test_sampling_settings_cannot_replace_benchmark_controls(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            LocalModel("fake-model", sampling_settings={"max_tokens": 10})


if __name__ == "__main__":
    unittest.main()
