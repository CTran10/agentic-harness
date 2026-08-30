import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.telemetry import PeakMemorySampler, _process_tree_rss


class PeakMemorySamplerTests(unittest.TestCase):
    def test_reports_absolute_samples_and_peak_above_start(self) -> None:
        samples = iter((1_000, 1_500))
        sampler = PeakMemorySampler(
            interval_seconds=60.0,
            reader=lambda: next(samples),
        )

        sampler.start()
        sampler.stop()

        self.assertEqual(
            sampler.as_dict(),
            {
                "status": "sampled",
                "source": "injected_memory_reader",
                "scope": "injected",
                "unit": "bytes",
                "start_bytes": 1_000,
                "peak_bytes": 1_500,
                "end_bytes": 1_500,
                "average_bytes": 1_250.0,
                "sample_count": 2,
                "failed_sample_count": 0,
                "last_error": None,
                "peak_above_start_bytes": 500,
                "host_total_bytes": None,
            },
        )

    def test_records_unavailable_sampling_instead_of_claiming_success(self) -> None:
        sampler = PeakMemorySampler(
            interval_seconds=60.0,
            reader=lambda: None,
        )

        sampler.start()
        sampler.stop()

        payload = sampler.as_dict()
        self.assertEqual(payload["status"], "unavailable")
        self.assertEqual(payload["sample_count"], 0)
        self.assertEqual(payload["failed_sample_count"], 2)
        self.assertEqual(payload["last_error"], "memory reader returned no sample")

    @patch("benchmark.telemetry.subprocess.run")
    def test_process_tree_rss_includes_descendants_and_converts_kibibytes(
        self,
        run,
    ) -> None:
        run.return_value = SimpleNamespace(
            returncode=0,
            stdout="10 1 100\n11 10 50\n12 11 25\n20 1 80\n",
            stderr="",
        )

        self.assertEqual(_process_tree_rss(10), 175 * 1024)

    @patch("benchmark.telemetry.subprocess.run")
    def test_process_tree_rss_surfaces_ps_failures(self, run) -> None:
        run.return_value = SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="permission denied",
        )

        with self.assertRaisesRegex(OSError, "permission denied"):
            _process_tree_rss(10)


if __name__ == "__main__":
    unittest.main()
