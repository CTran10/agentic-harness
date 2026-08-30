import unittest

from benchmark.context_efficiency import baseline_context_efficiency


class ContextEfficiencyTests(unittest.TestCase):
    def test_baseline_proxies_keep_explicit_denominators(self) -> None:
        events = [
            _tool_event(1, 1, "read_file", 10, "a" * 64, ["a" * 64]),
            _tool_event(2, 2, "read_file", 10, "a" * 64, ["a" * 64]),
            _tool_event(3, 2, "search_code", 5, "b" * 64, ["b" * 64]),
            _tool_event(4, 3, "apply_patch", 2, "c" * 64, ["a" * 64]),
        ]

        metrics = baseline_context_efficiency(events)

        self.assertEqual(metrics["status"], "complete")
        self.assertEqual(metrics["context_acquisition_calls"], 3)
        self.assertEqual(metrics["observed_context_acquisition_calls"], 3)
        self.assertEqual(metrics["observed_context_exposure_estimated_tokens"], 25)
        self.assertEqual(metrics["context_expansion_depth_proxy"], 2)
        self.assertEqual(metrics["exact_duplicate_result_calls"], 1)
        self.assertEqual(metrics["exact_duplicate_exposure_estimated_tokens"], 10)
        self.assertEqual(metrics["duplicate_information_ratio_proxy"], 0.4)
        self.assertEqual(metrics["exposed_path_count"], 2)
        self.assertEqual(metrics["subsequently_acted_on_path_count"], 1)
        self.assertEqual(metrics["context_utilization_ratio_proxy"], 0.5)
        self.assertIsNone(metrics["context_precision"])
        self.assertIsNone(metrics["context_recall"])
        self.assertIsNone(metrics["retrieval_churn"])

    def test_incomplete_exposure_never_produces_complete_ratios(self) -> None:
        events = [
            _tool_event(1, 1, "read_file", 10, "a" * 64, ["a" * 64]),
            {
                "type": "tool_call",
                "sequence": 2,
                "parent_model_sequence": 2,
                "name": "search_code",
                "resource_exposure": {"schema_version": 1, "status": "error"},
            },
        ]

        metrics = baseline_context_efficiency(events)

        self.assertEqual(metrics["status"], "partial")
        self.assertEqual(metrics["measurement_error_calls"], 1)
        self.assertEqual(metrics["observed_context_exposure_estimated_tokens"], 10)
        self.assertIsNone(metrics["duplicate_information_ratio_proxy"])
        self.assertIsNone(metrics["context_utilization_ratio_proxy"])


def _tool_event(
    sequence: int,
    parent_sequence: int,
    name: str,
    estimated_tokens: int,
    region_hash: str,
    path_hashes: list[str],
) -> dict[str, object]:
    return {
        "type": "tool_call",
        "sequence": sequence,
        "parent_model_sequence": parent_sequence,
        "name": name,
        "resource_exposure": {
            "schema_version": 1,
            "status": "recorded",
            "path_sha256s": path_hashes,
            "region_sha256": region_hash,
            "estimated_tokens": estimated_tokens,
            "token_estimation_method": "ceil_characters_divided_by_3",
        },
    }


if __name__ == "__main__":
    unittest.main()
