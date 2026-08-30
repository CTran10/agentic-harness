import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from model import LocalModel, ModelTurn, _bounded_provider_metadata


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

    def test_complete_preserves_provider_reasoning_and_enhanced_metrics(self) -> None:
        response = SimpleNamespace(
            id="response-1",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="done",
                        model_extra={
                            "reasoning_content": "provider-visible reasoning"
                        },
                    ),
                    finish_reason="stop",
                )
            ],
            model="fake-model",
            usage=SimpleNamespace(
                prompt_tokens=5,
                completion_tokens=3,
                total_tokens=8,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
            ),
            model_extra={
                "stats": {
                    "time_to_first_token": 0.25,
                    "generation_time": 1.5,
                    "tokens_per_second": 2.0,
                }
            },
            model_info={"context_length": 8192},
            runtime={"name": "mlx"},
        )
        model = object.__new__(LocalModel)

        with patch.object(LocalModel, "_create_completion", return_value=response):
            turn = model.complete([])

        self.assertEqual(turn.reasoning_content, "provider-visible reasoning")
        self.assertEqual(turn.reasoning_output_tokens, 2)
        self.assertEqual(turn.provider_metrics["time_to_first_token_seconds"], 0.25)
        self.assertEqual(turn.provider_metrics["generation_time_seconds"], 1.5)
        self.assertEqual(turn.provider_metrics["model_info"], {"context_length": 8192})

    def test_complete_rejects_malformed_or_inconsistent_usage_counters(self) -> None:
        cases = (
            (
                SimpleNamespace(
                    prompt_tokens=-1,
                    completion_tokens=1,
                    total_tokens=0,
                    completion_tokens_details=None,
                ),
                "nonnegative bounded integer",
            ),
            (
                SimpleNamespace(
                    prompt_tokens=1,
                    completion_tokens=1,
                    total_tokens=3,
                    completion_tokens_details=None,
                ),
                "internally inconsistent",
            ),
            (
                SimpleNamespace(
                    prompt_tokens=1,
                    completion_tokens=1,
                    total_tokens=2,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
                ),
                "reasoning token usage exceeded",
            ),
            (
                SimpleNamespace(
                    prompt_tokens=2_147_483_648,
                    completion_tokens=0,
                    total_tokens=2_147_483_648,
                    completion_tokens_details=None,
                ),
                "nonnegative bounded integer",
            ),
        )
        response = SimpleNamespace(
            id="response-usage",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="done"),
                    finish_reason="stop",
                )
            ],
            model="fake-model",
            stats=None,
            model_info=None,
            runtime=None,
            model_instance_id=None,
        )
        model = object.__new__(LocalModel)

        for usage, error_pattern in cases:
            with self.subTest(error_pattern=error_pattern):
                response.usage = usage
                with (
                    patch.object(LocalModel, "_create_completion", return_value=response),
                    self.assertRaisesRegex(RuntimeError, error_pattern),
                ):
                    model.complete([])

    def test_preflight_proves_model_identity_load_state_and_runtime_context(self) -> None:
        model = object.__new__(LocalModel)
        model.model = "local-model"
        model.client = _FakeClient(
            [
                _inventory("local-model", state="not-loaded", max_context_length=32_768),
                _inventory("local-model", state="loaded", max_context_length=32_768),
            ]
        )
        turn = _turn(
            response_model="local-model",
            provider_metrics={"model_info": {"context_length": 8_192}},
        )

        with patch.object(LocalModel, "complete", return_value=turn):
            receipt = model.preflight(context_limit=8_192)

        self.assertEqual(receipt["response_model"], "local-model")
        self.assertEqual(receipt["provider_load_state"], "loaded")
        self.assertEqual(receipt["provider_context_length"], 8_192)
        self.assertEqual(receipt["provider_context_source"], "warmup.model_info.context_length")

    def test_preflight_rejects_missing_or_mismatched_response_model(self) -> None:
        for response_model in (None, "different-model"):
            with self.subTest(response_model=response_model):
                model = object.__new__(LocalModel)
                model.model = "local-model"
                model.client = _FakeClient(
                    [
                        _inventory("local-model", state="loaded"),
                        _inventory("local-model", state="loaded"),
                    ]
                )
                with (
                    patch.object(
                        LocalModel,
                        "complete",
                        return_value=_turn(response_model=response_model),
                    ),
                    self.assertRaisesRegex(RuntimeError, "response model"),
                ):
                    model.preflight()

    def test_preflight_rejects_model_that_is_missing_or_not_loaded_after_warmup(self) -> None:
        model = object.__new__(LocalModel)
        model.model = "local-model"
        model.client = _FakeClient([_inventory("different-model", state="loaded")])
        with self.assertRaisesRegex(RuntimeError, "not present"):
            model.preflight()

        model.client = _FakeClient(
            [
                _inventory("local-model", state="not-loaded"),
                _inventory("local-model", state="not-loaded"),
            ]
        )
        with (
            patch.object(
                LocalModel,
                "complete",
                return_value=_turn(response_model="local-model"),
            ),
            self.assertRaisesRegex(RuntimeError, "not loaded after warm-up"),
        ):
            model.preflight()

        model.client = _FakeClient(
            [
                _inventory("local-model", state="loaded"),
                _inventory("different-model", state="loaded"),
            ]
        )
        with (
            patch.object(
                LocalModel,
                "complete",
                return_value=_turn(response_model="local-model"),
            ),
            self.assertRaisesRegex(RuntimeError, "disappeared"),
        ):
            model.preflight()

    def test_preflight_rejects_oversized_context_and_uses_inventory_fallback(self) -> None:
        model = object.__new__(LocalModel)
        model.model = "local-model"
        model.client = _FakeClient(
            [
                _inventory("local-model", state="loaded", max_context_length=16_384),
                _inventory("local-model", state="loaded", max_context_length=16_384),
            ]
        )
        with (
            patch.object(
                LocalModel,
                "complete",
                return_value=_turn(
                    response_model="local-model",
                    provider_metrics={"model_info": {"context_length": 4_096}},
                ),
            ),
            self.assertRaisesRegex(RuntimeError, "exceeds the provider context length"),
        ):
            model.preflight(context_limit=8_192)

        model.client = _FakeClient(
            [
                _inventory("local-model", state="loaded", max_context_length=16_384),
                _inventory("local-model", state="loaded", max_context_length=16_384),
            ]
        )
        with patch.object(
            LocalModel,
            "complete",
            return_value=_turn(response_model="local-model"),
        ):
            receipt = model.preflight(context_limit=8_192)
        self.assertEqual(receipt["provider_context_length"], 16_384)
        self.assertEqual(
            receipt["provider_context_source"],
            "inventory.max_context_length",
        )

    def test_preflight_rejects_an_unverifiable_configured_context(self) -> None:
        model = object.__new__(LocalModel)
        model.model = "local-model"
        model.client = _FakeClient(
            [
                _inventory("local-model", state="loaded"),
                _inventory("local-model", state="loaded"),
            ]
        )

        with (
            patch.object(
                LocalModel,
                "complete",
                return_value=_turn(response_model="local-model"),
            ),
            self.assertRaisesRegex(RuntimeError, "could not be verified"),
        ):
            model.preflight(context_limit=8_192)

    def test_provider_metadata_is_bounded_without_losing_canonical_metrics(self) -> None:
        response = SimpleNamespace(
            id="r" * 10_000,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="done"),
                    finish_reason="stop",
                )
            ],
            model="fake-model",
            usage=SimpleNamespace(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                completion_tokens_details=None,
            ),
            stats={
                "time_to_first_token": 0.25,
                "oversized": ["x" * 10_000 for _ in range(100)],
            },
            model_info={
                "context_length": 8_192,
                "nested": {"deeper": {"again": {"too_deep": "y" * 10_000}}},
            },
            runtime={"supported_formats": ["z" * 10_000 for _ in range(100)]},
            model_instance_id="i" * 10_000,
        )
        model = object.__new__(LocalModel)

        with patch.object(LocalModel, "_create_completion", return_value=response):
            turn = model.complete([])

        receipt = turn.provider_metrics["provider_metadata_receipt"]
        copied = {
            name: turn.provider_metrics[name]
            for name in ("stats", "model_info", "runtime", "model_instance_id", "response_id")
            if name in turn.provider_metrics
        }
        self.assertEqual(turn.provider_metrics["time_to_first_token_seconds"], 0.25)
        self.assertEqual(turn.provider_metrics["model_info"]["context_length"], 8_192)
        self.assertTrue(receipt["truncated"])
        self.assertLessEqual(receipt["serialized_bytes"], 16_384)
        self.assertEqual(len(receipt["sha256"]), 64)
        self.assertEqual(
            receipt["serialized_bytes"],
            len(json.dumps(copied, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        )

    def test_provider_metadata_enforces_each_structural_limit_before_size_fallback(self) -> None:
        cases = (
            (
                SimpleNamespace(
                    stats={f"key-{index}": index for index in range(60)},
                    model_info=None,
                    runtime=None,
                    model_instance_id=None,
                    id=None,
                ),
                lambda copied: self.assertLessEqual(len(copied["stats"]), 48),
            ),
            (
                SimpleNamespace(
                    stats=None,
                    model_info=None,
                    runtime=None,
                    model_instance_id=None,
                    id="x" * 200,
                ),
                lambda copied: self.assertEqual(len(copied["response_id"]), 128),
            ),
            (
                SimpleNamespace(
                    stats=None,
                    model_info=None,
                    runtime={"a": {"b": {"c": {"d": {"e": 1}}}}},
                    model_instance_id=None,
                    id=None,
                ),
                lambda copied: self.assertEqual(
                    copied["runtime"],
                    {"a": {"b": {"c": {}}}},
                ),
            ),
        )

        for response, assertion in cases:
            with self.subTest(response=response):
                copied, receipt = _bounded_provider_metadata(response)
                assertion(copied)
                self.assertTrue(receipt["truncated"])
                self.assertLess(receipt["serialized_bytes"], 16_384)


class _FakeClient:
    def __init__(self, inventories: list[SimpleNamespace]) -> None:
        self.models = SimpleNamespace(list=lambda: inventories.pop(0))

    def with_options(self, **_options: object) -> "_FakeClient":
        return self


def _inventory(
    identifier: str,
    *,
    state: str | None = None,
    max_context_length: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        data=[
            SimpleNamespace(
                id=identifier,
                state=state,
                max_context_length=max_context_length,
            )
        ]
    )


def _turn(
    *,
    response_model: str | None,
    provider_metrics: dict[str, object] | None = None,
) -> ModelTurn:
    return ModelTurn(
        message={"role": "assistant", "content": "OK"},
        response_model=response_model,
        finish_reason="stop",
        input_tokens=2,
        output_tokens=1,
        total_tokens=3,
        provider_metrics=provider_metrics or {},
    )


if __name__ == "__main__":
    unittest.main()
