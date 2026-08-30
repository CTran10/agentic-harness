from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

from benchmark.bcov_registration import (
    policy_hash,
    register_configurations,
    resolve_clean_code_revision,
    validate_registration_receipt,
)
from benchmark.cli import _registration_limits, build_parser
from benchmark.config import ModelSettings
from harness import HarnessConfiguration, ResourceLimits, build_system_prompt


class BcovRegistrationTests(unittest.TestCase):
    def test_model_settings_own_validated_provider_and_api_identity(self) -> None:
        settings = ModelSettings(
            identifier="local-model",
            provider="custom-provider",
            api_version="custom-chat-v2",
        )

        self.assertEqual(settings.as_dict()["provider"], "custom-provider")
        self.assertEqual(settings.as_dict()["api_version"], "custom-chat-v2")
        with self.assertRaisesRegex(ValueError, "provider"):
            ModelSettings(identifier="local-model", provider=" ")
        with self.assertRaisesRegex(ValueError, "API version"):
            ModelSettings(identifier="local-model", api_version="")
        with self.assertRaisesRegex(ValueError, "/api/v0"):
            ModelSettings(
                identifier="local-model",
                base_url="http://127.0.0.1:1234/v1",
            )

    def test_run_and_registration_cli_accept_the_same_provider_identity(self) -> None:
        parser = build_parser()
        run_arguments = parser.parse_args(
            [
                "run",
                "--tasks",
                "/tmp/tasks.json",
                "--provider",
                "custom-provider",
                "--api-version",
                "custom-chat-v2",
            ]
        )
        registration_arguments = parser.parse_args(
            [
                "bcov",
                "register",
                "--bcov-executable",
                "/tmp/bcov",
                "--bcov-project",
                "/tmp/project",
                "--output-dir",
                "/tmp/output",
                "--model-revision",
                "model-revision",
                "--provider",
                "custom-provider",
                "--api-version",
                "custom-chat-v2",
            ]
        )

        self.assertEqual(run_arguments.provider, registration_arguments.provider)
        self.assertEqual(run_arguments.api_version, registration_arguments.api_version)

    def test_cli_accepts_a_complete_explicit_limit_profile(self) -> None:
        arguments = build_parser().parse_args(
            [
                "bcov",
                "register",
                "--bcov-executable",
                "/tmp/bcov",
                "--bcov-project",
                "/tmp/project",
                "--output-dir",
                "/tmp/output",
                "--model-revision",
                "model-revision",
                "--max-model-turns",
                "20",
                "--max-tool-calls",
                "60",
                "--max-total-tokens",
                "100000",
                "--max-wall-clock-seconds",
                "900",
            ]
        )

        self.assertEqual(_registration_limits(arguments), ResourceLimits())

    def test_registers_exact_prompts_and_writes_the_runtime_map(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "bcov-project"
            project.mkdir()
            executable = root / "bcov"
            _write_fake_bcov(executable)
            output = root / "registration"
            settings = ModelSettings(
                identifier="local-model",
                revision="local-model-q4-sha256-1234",
                provider="custom-provider",
                api_version="custom-chat-v2",
                quantization="q4_k_m",
                context_limit=32_768,
                sampling_settings={"seed": 42, "top_p": 0.9},
            )
            configurations = [
                HarnessConfiguration(name="baseline"),
                HarnessConfiguration(name="context_only", context_engineering=True),
            ]

            receipt = register_configurations(
                bcov_executable=executable,
                bcov_project=project,
                output_directory=output,
                configurations=configurations,
                limits=ResourceLimits(max_total_tokens=20_000),
                model_settings=settings,
                code_revision="a" * 40,
            )
            repeated = register_configurations(
                bcov_executable=executable,
                bcov_project=project,
                output_directory=output,
                configurations=configurations,
                limits=ResourceLimits(max_total_tokens=20_000),
                model_settings=settings,
                code_revision="a" * 40,
            )

            configuration_map = cast(dict[str, str], receipt["configuration_map"])
            saved_map = json.loads(
                (output / "bcov-config-map.json").read_text(encoding="utf-8")
            )
            records = cast(dict[str, dict[str, str]], receipt["configurations"])
            baseline_prompt = Path(records["baseline"]["prompt_source"])
            baseline_prompt_text = baseline_prompt.read_text(encoding="utf-8")
            baseline_manifest = json.loads(
                Path(records["baseline"]["manifest"]).read_text(encoding="utf-8")
            )
            context_manifest = json.loads(
                Path(records["context_only"]["manifest"]).read_text(encoding="utf-8")
            )
            prompt_mode = stat.S_IMODE(baseline_prompt.stat().st_mode)
            map_mode = stat.S_IMODE((output / "bcov-config-map.json").stat().st_mode)
            output_mode = stat.S_IMODE(output.stat().st_mode)
            validate_registration_receipt(
                output / "registration-receipt.json",
                configuration_map=configuration_map,
                configurations=configurations,
                limits=ResourceLimits(max_total_tokens=20_000),
                model_settings=settings,
                code_revision="a" * 40,
            )

            with self.assertRaisesRegex(ValueError, "current model"):
                validate_registration_receipt(
                    output / "registration-receipt.json",
                    configuration_map=configuration_map,
                    configurations=configurations,
                    limits=ResourceLimits(max_total_tokens=20_000),
                    model_settings=ModelSettings(
                        identifier="different-model",
                        revision="different-revision",
                        provider=settings.provider,
                        api_version=settings.api_version,
                    ),
                    code_revision="a" * 40,
                )

        self.assertEqual(configuration_map, saved_map)
        self.assertEqual(repeated["configuration_map"], configuration_map)
        self.assertEqual(
            baseline_prompt_text,
            build_system_prompt(configurations[0]),
        )
        self.assertEqual(baseline_manifest["seed"], "42")
        self.assertEqual(baseline_manifest["provider"], "custom-provider")
        self.assertEqual(baseline_manifest["api_version"], "custom-chat-v2")
        self.assertEqual(receipt["model"], settings.as_dict())
        self.assertEqual(receipt["provider"], settings.provider)
        self.assertEqual(receipt["api_version"], settings.api_version)
        self.assertEqual(prompt_mode, 0o600)
        self.assertEqual(map_mode, 0o600)
        self.assertEqual(output_mode, 0o700)
        self.assertNotEqual(
            baseline_manifest["policy_hash"],
            context_manifest["policy_hash"],
        )
        self.assertTrue(all(value.startswith("sys_") for value in configuration_map.values()))

    def test_policy_hash_changes_with_runtime_limits_and_model_request(self) -> None:
        configuration = HarnessConfiguration(name="baseline")
        default = policy_hash(
            configuration,
            ResourceLimits(),
            ModelSettings(identifier="local-model"),
        )
        smaller_budget = policy_hash(
            configuration,
            ResourceLimits(max_tool_calls=10),
            ModelSettings(identifier="local-model"),
        )
        different_sampling = policy_hash(
            configuration,
            ResourceLimits(),
            ModelSettings(identifier="local-model", sampling_settings={"top_p": 0.8}),
        )

        self.assertNotEqual(default, smaller_budget)
        self.assertNotEqual(default, different_sampling)

    def test_custom_configuration_name_cannot_escape_the_manifest_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "bcov-project"
            project.mkdir()
            executable = root / "bcov"
            _write_fake_bcov(executable)
            output = root / "registration"

            receipt = register_configurations(
                bcov_executable=executable,
                bcov_project=project,
                output_directory=output,
                configurations=[HarnessConfiguration(name="../../outside")],
                limits=ResourceLimits(),
                model_settings=ModelSettings(
                    identifier="local-model",
                    revision="local-model-revision",
                ),
                code_revision="a" * 40,
            )
            records = cast(dict[str, dict[str, str]], receipt["configurations"])
            manifest = Path(records["../../outside"]["manifest"])

            self.assertEqual(manifest.parent, output.resolve() / "manifests")
            self.assertFalse((root / "outside.json").exists())

    def test_code_revision_requires_a_clean_git_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _git(root, "init", "-q")
            (root / "tracked.txt").write_text("clean\n", encoding="utf-8")
            _git(root, "add", "tracked.txt")
            _git(
                root,
                "-c",
                "user.name=Benchmark",
                "-c",
                "user.email=benchmark@example.invalid",
                "commit",
                "-qm",
                "baseline",
            )
            expected = _git(root, "rev-parse", "HEAD")

            self.assertEqual(resolve_clean_code_revision(root), expected)

            (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                resolve_clean_code_revision(root)


def _write_fake_bcov(path: Path) -> None:
    path.write_text(
        f"""#!{sys.executable}
import hashlib
import json
import sys
from pathlib import Path

arguments = sys.argv[1:]
if arguments[2:4] == ["prompts", "register"]:
    component = arguments[4]
    version = arguments[5]
    source = Path(arguments[6]).read_text(encoding="utf-8")
    print(json.dumps({{
        "id": f"{{component}}:v{{version}}",
        "prompt_hash": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }}))
elif arguments[2:4] == ["config", "import"]:
    manifest = json.loads(Path(arguments[4]).read_text(encoding="utf-8"))
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    print(json.dumps({{"configuration": {{
        **manifest,
        "id": "sys_" + hashlib.sha256(encoded).hexdigest()[:12],
    }}}}))
else:
    raise SystemExit(2)
""",
        encoding="utf-8",
    )
    path.chmod(0o700)


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


if __name__ == "__main__":
    unittest.main()
