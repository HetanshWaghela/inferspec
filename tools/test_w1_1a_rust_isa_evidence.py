"""Focused tests for the pre-Cargo W1.1a Rust ISA evidence launcher."""

from __future__ import annotations

import errno
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = ROOT / "tools/w1_1a_rust_isa_evidence.py"
SPEC = importlib.util.spec_from_file_location("w1_1a_rust_isa_evidence", LAUNCHER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load W1.1a launcher module")
LAUNCHER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LAUNCHER
SPEC.loader.exec_module(LAUNCHER)


def clean_environment() -> dict[str, str]:
    """Return an environment without W1.1a-controlled variables."""

    environment = dict(os.environ)
    for name in tuple(environment):
        if (
            name in LAUNCHER.EXACT_REJECTED_OVERRIDE_NAMES
            or LAUNCHER.is_target_rustflags_name(name)
            or name.startswith("INFERSPEC_W1_1A_")
        ):
            environment.pop(name, None)
    return environment


def host_target_environment_name() -> str:
    """Return Cargo's target-rustflags spelling for the local Rust host."""

    environment = clean_environment()
    rustc = LAUNCHER.resolve_command("rustc", environment)
    host = LAUNCHER.rustc_host(LAUNCHER.run_capture([rustc, "-Vv"], environment))
    return f"CARGO_TARGET_{host.upper().replace('-', '_')}_RUSTFLAGS"


class AmbientAdmissionTests(unittest.TestCase):
    """The launcher rejects override names by presence, not by their values."""

    def test_every_named_channel_is_rejected_when_empty(self) -> None:
        names = [*sorted(LAUNCHER.EXACT_REJECTED_OVERRIDE_NAMES), host_target_environment_name()]
        for name in names:
            with self.subTest(name=name):
                environment = {"PATH": os.environ.get("PATH", ""), name: ""}
                with self.assertRaises(LAUNCHER.AdmissionError) as raised:
                    LAUNCHER.require_clean_admission(environment)
                self.assertEqual(raised.exception.name, name)

    def test_every_named_channel_stops_before_cargo_starts(self) -> None:
        names = [*sorted(LAUNCHER.EXACT_REJECTED_OVERRIDE_NAMES), host_target_environment_name()]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            marker = temporary / "cargo-started"
            fake_cargo = temporary / "cargo"
            fake_cargo.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
            fake_cargo.chmod(fake_cargo.stat().st_mode | stat.S_IXUSR)
            for name in names:
                with self.subTest(name=name):
                    marker.unlink(missing_ok=True)
                    environment = clean_environment()
                    environment["PATH"] = str(temporary)
                    environment[name] = ""
                    completed = subprocess.run(
                        [sys.executable, str(LAUNCHER_PATH)],
                        check=False,
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    self.assertEqual(completed.returncode, 2)
                    self.assertIn("admission-rejected", completed.stderr)
                    self.assertIn(name, completed.stderr)
                    self.assertFalse(marker.exists())

    def test_target_rustflags_matcher_is_anchored_and_canonical(self) -> None:
        for name in [
            host_target_environment_name(),
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS",
            "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS",
        ]:
            with self.subTest(name=name):
                self.assertTrue(LAUNCHER.is_target_rustflags_name(name))
        for name in [
            "CARGO_TARGET__RUSTFLAGS",
            "CARGO_TARGET_AARCH64-APPLE-DARWIN_RUSTFLAGS",
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS_EXTRA",
            "cargo_target_aarch64_apple_darwin_rustflags",
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTDOCFLAGS",
        ]:
            with self.subTest(name=name):
                self.assertFalse(LAUNCHER.is_target_rustflags_name(name))


class RequestAndEnvironmentTests(unittest.TestCase):
    """Fixed requests and launcher-owned environment controls remain request scoped."""

    def test_only_fixed_locked_root_and_candle_requests_are_defined(self) -> None:
        root, candle = LAUNCHER.REQUESTS
        self.assertEqual(root.arguments, ("test", "--workspace", "--all-features", "--locked"))
        self.assertEqual(root.policy, LAUNCHER.POLICY_GENERIC)
        self.assertEqual(
            candle.arguments,
            (
                "test",
                "--manifest-path",
                str(ROOT / "adapters/candle/Cargo.toml"),
                "--all-features",
                "--locked",
                "--target",
                LAUNCHER.CANDLE_TARGET,
            ),
        )
        self.assertEqual(candle.policy, LAUNCHER.POLICY_CANDLE_FP16)
        self.assertEqual(
            LAUNCHER.CANDLE_GENERIC_CONTROL_REQUEST.policy,
            LAUNCHER.POLICY_CANDLE_GENERIC_CONTROL,
        )

    def test_target_fp16_flags_belong_only_to_the_positive_candle_exception(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            witness = Path(directory)
            environment = clean_environment()
            generic = LAUNCHER.controlled_environment(
                environment,
                "/toolchain/rustc",
                witness,
                "root",
                "request",
                LAUNCHER.POLICY_GENERIC,
            )
            candle = LAUNCHER.controlled_environment(
                environment,
                "/toolchain/rustc",
                witness,
                "candle",
                "request",
                LAUNCHER.POLICY_CANDLE_FP16,
            )
            control = LAUNCHER.controlled_environment(
                environment,
                "/toolchain/rustc",
                witness,
                "candle-control",
                "request",
                LAUNCHER.POLICY_CANDLE_GENERIC_CONTROL,
            )
        target_name = "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"
        self.assertNotIn(target_name, generic)
        self.assertEqual(candle[target_name], "-C target-cpu=generic -C target-feature=+fp16")
        self.assertNotIn(target_name, control)

    def test_checked_in_candle_lockfile_matches_the_accepted_byte_digest(self) -> None:
        self.assertEqual(LAUNCHER.candle_lock_digest(), LAUNCHER.CANDLE_LOCK_SHA256)

    def test_candle_summary_records_the_required_repeatability_test(self) -> None:
        result = LAUNCHER.CargoResult(0, f"test {LAUNCHER.REPEATABILITY_TEST} ... ok\n", "")
        entry = LAUNCHER.build_report_entry(
            "/toolchain/cargo", LAUNCHER.REQUESTS[1], result, []
        )
        self.assertEqual(
            entry["same_engine_repeatability"],
            {"status": "passed", "test": LAUNCHER.REPEATABILITY_TEST},
        )

    def test_repeatability_attestation_rejects_ignored_or_incidental_output(self) -> None:
        for stdout in [
            f"test {LAUNCHER.REPEATABILITY_TEST} ... ignored\n",
            f"diagnostic mentioned {LAUNCHER.REPEATABILITY_TEST}\n",
        ]:
            with self.subTest(stdout=stdout):
                self.assertFalse(LAUNCHER.repeatability_test_passed(stdout))

    def test_generic_control_summary_persists_the_expected_failure_identity(self) -> None:
        result = LAUNCHER.CargoResult(
            101,
            "",
            "error: could not compile `gemm-f16`\nerror: instruction requires: fullfp16\n",
        )
        entry = LAUNCHER.build_report_entry(
            "/toolchain/cargo", LAUNCHER.CANDLE_GENERIC_CONTROL_REQUEST, result, []
        )
        self.assertEqual(
            entry["expected_failure"],
            {
                "crate": "gemm-f16",
                "diagnostic": "fullfp16",
                "stage": "cargo-candle-generic-control",
                "status": "observed",
            },
        )

    def test_generic_control_rejects_an_unrelated_fullfp16_failure(self) -> None:
        result = LAUNCHER.CargoResult(101, "error: instruction requires: fullfp16\n", "")
        records = [{"kind": "compilation", "verdict": "accepted"}]
        with self.assertRaisesRegex(LAUNCHER.CargoFailure, "gemm-f16"):
            LAUNCHER.require_generic_candle_control(result, records)

    def test_control_report_records_its_expected_cargo_failure_stage(self) -> None:
        result = LAUNCHER.CargoResult(
            101,
            "",
            "error: could not compile `gemm-f16`\nerror: instruction requires: fullfp16\n",
        )
        record = {"kind": "compilation", "request": "fixed-request", "verdict": "accepted"}
        identifier = mock.Mock()
        identifier.hex = "fixed-request"
        with tempfile.TemporaryDirectory() as directory:
            report_directory = Path(directory) / "report"
            report_directory.mkdir()
            with (
                mock.patch.dict(LAUNCHER.os.environ, clean_environment(), clear=True),
                mock.patch.object(LAUNCHER.tempfile, "mkdtemp", return_value=str(report_directory)),
                mock.patch.object(LAUNCHER, "resolve_command", side_effect=["/cargo", "/rustc"]),
                mock.patch.object(LAUNCHER, "run_capture", return_value="host: test-host\n"),
                mock.patch.object(LAUNCHER, "candle_context_evidence", return_value={}),
                mock.patch.object(LAUNCHER, "run_cargo_request", return_value=result),
                mock.patch.object(LAUNCHER, "read_records", return_value=[record]),
                mock.patch.object(LAUNCHER.uuid, "uuid4", return_value=identifier),
            ):
                report_path = LAUNCHER.run_evidence(generic_candle_control=True)
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["outcome"], "generic-candle-control-confirmed")
        self.assertEqual(report["failure_stage"], "cargo-candle-generic-control")
        builds = report["builds"]
        self.assertIsInstance(builds, list)
        self.assertEqual(builds[0]["expected_failure"]["status"], "observed")

    def test_rejected_report_records_the_admission_failure_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report_directory = Path(directory) / "report"
            report_directory.mkdir()
            environment = clean_environment()
            environment["CARGO_BUILD_TARGET"] = ""
            with (
                mock.patch.dict(LAUNCHER.os.environ, environment, clear=True),
                mock.patch.object(LAUNCHER.tempfile, "mkdtemp", return_value=str(report_directory)),
                self.assertRaises(LAUNCHER.AdmissionError),
            ):
                LAUNCHER.run_evidence()
            report = json.loads((report_directory / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["outcome"], "rejected")
        self.assertEqual(report["failure_stage"], "admission")
        self.assertEqual(report["reason"], "CARGO_BUILD_TARGET")


class EffectiveArgumentsTests(unittest.TestCase):
    """The effective Rustc argv predicate admits only the reviewed profiles."""

    @staticmethod
    def compilation(*arguments: str) -> list[str]:
        return ["--crate-name", "example", "--emit=metadata", *arguments]

    def test_accepts_exactly_one_generic_target_cpu(self) -> None:
        for arguments in [
            self.compilation("-C", "target-cpu=generic"),
            self.compilation("-Ctarget-cpu=generic"),
            self.compilation("--codegen", "target-cpu=generic"),
            self.compilation("--codegen=target-cpu=generic"),
        ]:
            with self.subTest(arguments=arguments):
                LAUNCHER.validate_compilation_arguments(arguments)

    def test_candle_target_and_host_support_profiles_are_distinct(self) -> None:
        target = self.compilation(
            "--target",
            LAUNCHER.CANDLE_TARGET,
            "-C",
            "target-cpu=generic",
            "-C",
            "target-feature=+fp16",
        )
        branch, effective = LAUNCHER.effective_compilation_arguments(
            target, LAUNCHER.POLICY_CANDLE_FP16
        )
        self.assertEqual(branch, "candle-target-fp16")
        self.assertEqual(effective, target)
        branch, effective = LAUNCHER.effective_compilation_arguments(
            self.compilation(), LAUNCHER.POLICY_CANDLE_FP16
        )
        self.assertEqual(branch, "candle-host-support")
        self.assertEqual(effective[-2:], ["-C", "target-cpu=generic"])
        control = self.compilation(
            f"--target={LAUNCHER.CANDLE_TARGET}", "-Ctarget-cpu=generic"
        )
        self.assertEqual(
            LAUNCHER.effective_compilation_arguments(control, LAUNCHER.POLICY_CANDLE_GENERIC_CONTROL)[0],
            "candle-target-generic-control",
        )

    def test_generic_root_rejects_targets_and_autocfg_stdin_llvm_ir_is_a_probe(self) -> None:
        local_target = self.compilation(
            "--target", LAUNCHER.CANDLE_TARGET, "-Ctarget-cpu=generic"
        )
        with self.assertRaises(LAUNCHER.WitnessViolation):
            LAUNCHER.effective_compilation_arguments(local_target, LAUNCHER.POLICY_GENERIC)
        autocfg_probe = [
            "--crate-name",
            "autocfg_probe",
            "--emit=llvm-ir",
            "--target",
            LAUNCHER.CANDLE_TARGET,
            "-Ctarget-cpu=generic",
            "-",
        ]
        self.assertEqual(LAUNCHER.compiler_kind(autocfg_probe), "probe")

    def test_rejects_missing_duplicate_or_strengthening_controls(self) -> None:
        generic_failures = [
            self.compilation(),
            self.compilation("-C", "target-cpu=generic", "-C", "target-cpu=generic"),
            self.compilation("-C", "target-cpu=native"),
            self.compilation("-C", "target-cpu=generic", "-C", "target-cpu=native"),
            self.compilation("-C", "target-cpu=host"),
            self.compilation("-C", "target-cpu=generic", "-C", "target-feature=+neon"),
            self.compilation("-Ctarget-cpu=generic", "-Ctarget-feature=-neon"),
            self.compilation("--codegen=target-cpu=generic", "--codegen=target-feature=+sse4.2"),
            self.compilation("-C", "target-cpu=generic", "@uninspectable.rsp"),
        ]
        for arguments in generic_failures:
            with self.subTest(arguments=arguments):
                with self.assertRaises(LAUNCHER.WitnessViolation):
                    LAUNCHER.effective_compilation_arguments(arguments, LAUNCHER.POLICY_GENERIC)

    def test_rejects_wrong_target_and_every_bad_candle_feature_profile(self) -> None:
        failures = [
            self.compilation("--target", "x86_64-apple-darwin", "-Ctarget-cpu=generic"),
            self.compilation(
                "--target",
                LAUNCHER.CANDLE_TARGET,
                "--target",
                LAUNCHER.CANDLE_TARGET,
                "-Ctarget-cpu=generic",
                "-Ctarget-feature=+fp16",
            ),
            self.compilation("--target", LAUNCHER.CANDLE_TARGET, "-Ctarget-cpu=generic"),
            self.compilation(
                "--target",
                LAUNCHER.CANDLE_TARGET,
                "-Ctarget-cpu=generic",
                "-Ctarget-feature=+fp16,+neon",
            ),
            self.compilation(
                "--target",
                LAUNCHER.CANDLE_TARGET,
                "-Ctarget-cpu=generic",
                "-Ctarget-feature=+fp16",
                "-Ctarget-feature=+fp16",
            ),
            self.compilation("-Ctarget-cpu=generic"),
        ]
        for arguments in failures:
            with self.subTest(arguments=arguments):
                with self.assertRaises(LAUNCHER.WitnessViolation):
                    LAUNCHER.effective_compilation_arguments(arguments, LAUNCHER.POLICY_CANDLE_FP16)

    def test_probes_are_recorded_but_are_not_compilation_predicates(self) -> None:
        self.assertEqual(LAUNCHER.compiler_kind(["-vV"]), "probe")
        self.assertEqual(LAUNCHER.compiler_kind(["--print", "cfg"]), "probe")
        self.assertEqual(
            LAUNCHER.compiler_kind(self.compilation("--print=cfg", "-C", "target-cpu=native")),
            "compilation",
        )

    def test_witness_records_preserve_raw_and_effective_argv_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            record = {
                "effective_rustc_argv": ["/toolchain/rustc", "--crate-name", "space value"],
                "raw_rustc_argv": ["/toolchain/rustc", "--crate-name", "space value"],
                "raw_wrapper_argv": [str(LAUNCHER.SCRIPT), "/toolchain/rustc"],
            }
            LAUNCHER.write_witness_record(path, record)
            records = LAUNCHER.read_records(path)
            self.assertEqual(records, [record])
            self.assertEqual(json.dumps(records), json.dumps([record]))


class WitnessRecordTests(unittest.TestCase):
    """The wrapper records raw and rejected argv for every hostile ISA profile."""

    @staticmethod
    def compilation(*arguments: str) -> list[str]:
        return ["--crate-name", "example", "--emit=metadata", *arguments]

    def witness_environment(self, directory: Path, policy: str, request: str) -> dict[str, str]:
        """Build a controlled environment for a non-executing direct witness test."""

        return LAUNCHER.controlled_environment(
            clean_environment(),
            "/owned/rustc",
            directory,
            "focused-witness",
            request,
            policy,
        )

    def rejected_record(
        self, arguments: list[str], policy: str, request: str
    ) -> dict[str, object]:
        """Run one invalid candidate and return its persisted rejected witness record."""

        with tempfile.TemporaryDirectory() as directory:
            witness_directory = Path(directory)
            status = LAUNCHER.run_witness(
                ["/owned/rustc", *arguments],
                self.witness_environment(witness_directory, policy, request),
            )
            records = LAUNCHER.read_records(witness_directory)
        self.assertEqual(status, LAUNCHER.WITNESS_FAILURE)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIsInstance(record, dict)
        if not isinstance(record, dict):
            self.fail("witness record must be an object")
        self.assertEqual(record["verdict"], "rejected")
        self.assertEqual(record["raw_rustc_argv"], ["/owned/rustc", *arguments])
        self.assertEqual(record["effective_rustc_argv"], ["/owned/rustc", *arguments])
        return record

    def test_every_hostile_profile_reaches_a_rejected_raw_and_effective_argv_record(self) -> None:
        cases = [
            (
                "root-target-exception",
                self.compilation(
                    "--target", LAUNCHER.CANDLE_TARGET, "-Ctarget-cpu=generic", "-Ctarget-feature=+fp16"
                ),
                LAUNCHER.POLICY_GENERIC,
                "root-request",
                "generic request must not select a Rust target",
            ),
            (
                "host-cpu",
                self.compilation("-Ctarget-cpu=host"),
                LAUNCHER.POLICY_GENERIC,
                "root-request",
                "compilation requires exactly one target-cpu=generic",
            ),
            (
                "extra-fp16-feature",
                self.compilation(
                    "--target",
                    LAUNCHER.CANDLE_TARGET,
                    "-Ctarget-cpu=generic",
                    "-Ctarget-feature=+fp16,+neon",
                ),
                LAUNCHER.POLICY_CANDLE_FP16,
                "candle-request",
                "compilation requires exactly one target-feature=+fp16",
            ),
            (
                "missing-fp16-feature",
                self.compilation(
                    "--target", LAUNCHER.CANDLE_TARGET, "-Ctarget-cpu=generic"
                ),
                LAUNCHER.POLICY_CANDLE_FP16,
                "candle-request",
                "compilation requires exactly one target-feature=+fp16",
            ),
            (
                "duplicate-fp16-feature",
                self.compilation(
                    "--target",
                    LAUNCHER.CANDLE_TARGET,
                    "-Ctarget-cpu=generic",
                    "-Ctarget-feature=+fp16",
                    "-Ctarget-feature=+fp16",
                ),
                LAUNCHER.POLICY_CANDLE_FP16,
                "candle-request",
                "compilation requires exactly one target-feature=+fp16",
            ),
            (
                "wrong-target",
                self.compilation("--target=x86_64-apple-darwin", "-Ctarget-cpu=generic"),
                LAUNCHER.POLICY_CANDLE_FP16,
                "candle-request",
                "Candle target compilation must select aarch64-apple-darwin exactly once",
            ),
        ]
        for name, arguments, policy, request, error in cases:
            with self.subTest(name=name):
                record = self.rejected_record(arguments, policy, request)
                self.assertEqual(record["error"], error)

    def test_single_and_nested_wrapper_argv_are_recorded_before_execution(self) -> None:
        arguments = self.compilation("-Ctarget-cpu=generic")
        for name, wrapper_arguments in [
            ("single", ["/owned/rustc", *arguments]),
            ("nested", [str(LAUNCHER.SCRIPT), "/owned/rustc", *arguments]),
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                witness_directory = Path(directory)
                environment = self.witness_environment(
                    witness_directory, LAUNCHER.POLICY_GENERIC, "root-request"
                )
                with mock.patch.object(
                    LAUNCHER.os,
                    "execv",
                    side_effect=OSError(errno.ENOENT, "not found"),
                ):
                    status = LAUNCHER.run_witness(wrapper_arguments, environment)
                records = LAUNCHER.read_records(witness_directory)
            self.assertEqual(status, LAUNCHER.WITNESS_FAILURE)
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertIsInstance(record, dict)
            if not isinstance(record, dict):
                self.fail("witness record must be an object")
            self.assertEqual(record["verdict"], "accepted")
            self.assertEqual(record["raw_wrapper_argv"], [str(LAUNCHER.SCRIPT), *wrapper_arguments])
            self.assertEqual(record["raw_rustc_argv"], ["/owned/rustc", *arguments])
            self.assertEqual(record["effective_rustc_argv"], ["/owned/rustc", *arguments])

    def test_duplicate_nested_wrapper_is_rejected_and_recorded(self) -> None:
        arguments = [str(LAUNCHER.SCRIPT), str(LAUNCHER.SCRIPT), "/owned/rustc", *self.compilation()]
        with tempfile.TemporaryDirectory() as directory:
            witness_directory = Path(directory)
            status = LAUNCHER.run_witness(
                arguments,
                self.witness_environment(
                    witness_directory, LAUNCHER.POLICY_GENERIC, "root-request"
                ),
            )
            records = LAUNCHER.read_records(witness_directory)
        self.assertEqual(status, LAUNCHER.WITNESS_FAILURE)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIsInstance(record, dict)
        if not isinstance(record, dict):
            self.fail("witness record must be an object")
        self.assertEqual(record["verdict"], "rejected")
        self.assertEqual(record["error"], "nested witness depth is not accepted")


class CargoConfigurationInjectionTests(unittest.TestCase):
    """A real Cargo config strengthening reaches and is rejected by the witness."""

    def test_native_target_cpu_from_cargo_config_reaches_raw_argv_witness(self) -> None:
        environment = clean_environment()
        cargo = LAUNCHER.resolve_command("cargo", environment)
        rustc = LAUNCHER.resolve_command("rustc", environment)
        host = LAUNCHER.rustc_host(LAUNCHER.run_capture([rustc, "-Vv"], environment))
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            cargo_home = temporary / "cargo-home"
            cargo_home.mkdir()
            (cargo_home / "config.toml").write_text(
                f"[target.{host}]\nrustflags = [\"-C\", \"target-cpu=native\"]\n",
                encoding="utf-8",
            )
            project = temporary / "project"
            source = project / "src"
            source.mkdir(parents=True)
            (project / "Cargo.toml").write_text(
                "[package]\nname = \"w1-1a-config-injection\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
                encoding="utf-8",
            )
            (source / "lib.rs").write_text("pub fn answer() -> u32 { 42 }\n", encoding="utf-8")
            witness_directory = temporary / "witness"
            controlled = LAUNCHER.controlled_environment(
                environment,
                rustc,
                witness_directory,
                "config-injection",
                "test-request",
                LAUNCHER.POLICY_GENERIC,
            )
            controlled["CARGO_HOME"] = str(cargo_home)
            request = LAUNCHER.BuildRequest(
                "config-injection",
                ("check", "--manifest-path", str(project / "Cargo.toml")),
                LAUNCHER.POLICY_GENERIC,
            )
            result = LAUNCHER.run_cargo_request(cargo, request, controlled, temporary / "target")
            records = LAUNCHER.read_records(witness_directory)
        self.assertNotEqual(result.status, 0)
        rejected = [record for record in records if record.get("verdict") == "rejected"]
        self.assertTrue(rejected)
        self.assertEqual(rejected[0]["kind"], "compilation")
        self.assertIn("target-cpu=native", rejected[0]["raw_rustc_argv"])
        self.assertEqual(rejected[0]["error"], "compilation requires exactly one target-cpu=generic")


if __name__ == "__main__":
    unittest.main()
