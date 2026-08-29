import unittest

from benchmark.telemetry import PeakMemorySampler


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
                "source": "injected_memory_reader",
                "scope": "injected",
                "unit": "bytes",
                "start_bytes": 1_000,
                "peak_bytes": 1_500,
                "end_bytes": 1_500,
                "peak_above_start_bytes": 500,
                "host_total_bytes": None,
            },
        )


if __name__ == "__main__":
    unittest.main()
