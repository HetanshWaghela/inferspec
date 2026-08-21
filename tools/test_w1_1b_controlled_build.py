"""Focused hostile-environment tests for the W1.1b controlled-build collector."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parent.parent
COLLECTOR_PATH = ROOT / "tools/w1_1b_controlled_build.py"
SPEC = importlib.util.spec_from_file_location("w1_1b_controlled_build", COLLECTOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load W1.1b controlled-build collector")
COLLECTOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COLLECTOR
SPEC.loader.exec_module(COLLECTOR)


def clean_environment() -> dict[str, str]:
    """Return an environment with every W1.1b caller override removed."""

    environment = dict(os.environ)
    for name in tuple(environment):
        if COLLECTOR.rejected_override_name({name: environment[name]}) is not None:
            environment.pop(name)
    return environment


class AdmissionTests(unittest.TestCase):
    """Every forbidden control is rejected by presence before a Cargo request."""

    def test_named_channels_are_rejected_even_when_empty(self) -> None:
        names = [
            *sorted(COLLECTOR.EXACT_REJECTED_NAMES),
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS",
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER",
            "CARGO_TARGET_AARCH64_APPLE_DARWIN_AR",
            "CARGO_REGISTRIES_PRIVATE_TOKEN",
            "CARGO_PROFILE_DEV_OPT_LEVEL",
            "CARGO_CFG_TARGET_FEATURE",
            "RUSTC_BOOTSTRAP",
            "RUSTC_FORCE_INCREMENTAL",
            "RUSTUP_DIST_SERVER",
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_CONFIG_GLOBAL",
            "CC_AARCH64_APPLE_DARWIN",
            "CMAKE_OSX_ARCHITECTURES",
            "DYLD_INSERT_LIBRARIES",
        ]
        for name in names:
            with self.subTest(name=name):
                with self.assertRaises(COLLECTOR.AdmissionError) as raised:
                    COLLECTOR.require_clean_admission({"PATH": "/usr/bin", name: ""})
                self.assertEqual(raised.exception.name, name)

    def test_common_near_matches_do_not_overreach(self) -> None:
        for name in [
            "CARGO_TERM_COLOR",
            "CARGO_TARGET_AARCH64-APPLE-DARWIN_RUSTFLAGS",
            "CARGO_TARGET__LINKER",
            "DY",  # not a dyld channel
            "CCACHE_DIR",  # not a compiler selection/control variable
        ]:
            with self.subTest(name=name):
                self.assertIsNone(COLLECTOR.rejected_override_name({name: "x"}))

    def test_collector_rejects_before_tool_resolution(self) -> None:
        environment = clean_environment()
        environment["CARGO_HOME"] = ""
        with (
            mock.patch.dict(COLLECTOR.os.environ, environment, clear=True),
            mock.patch.object(COLLECTOR, "resolve_system_command") as resolve_system,
            mock.patch.object(COLLECTOR, "resolve_rust_tool") as resolve_rust,
        ):
            with self.assertRaises(COLLECTOR.AdmissionError):
                COLLECTOR.run_controlled_build()
        resolve_system.assert_not_called()
        resolve_rust.assert_not_called()

    def test_controlled_child_environment_does_not_inherit_credentials_or_overrides(self) -> None:
        inherited = clean_environment()
        inherited.update(
            {
                "CARGO_REGISTRY_TOKEN": "secret",
                "CC": "hostile-cc",
                "DYLD_LIBRARY_PATH": "/hostile",
                "HOME": "/host-home",
            }
        )
        request = COLLECTOR.REQUESTS[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = COLLECTOR.controlled_environment(
                inherited,
                cargo_home=root / "cargo-home",
                target_dir=root / "target",
                witness_dir=root / "witness",
                request=request,
                rustc="/reviewed/rustc",
                rustdoc="/reviewed/rustdoc",
            )
        for name in ("CARGO_REGISTRY_TOKEN", "CC", "DYLD_LIBRARY_PATH"):
            self.assertNotIn(name, environment)
        self.assertNotEqual(environment["HOME"], inherited["HOME"])
        self.assertEqual(environment["RUSTC"], "/reviewed/rustc")
        self.assertEqual(environment["RUSTDOC"], "/reviewed/rustdoc")
        self.assertEqual(environment["CARGO_HOME"], str(root / "cargo-home"))
        self.assertEqual(environment["PATH"], ":".join(COLLECTOR.SYSTEM_COMMAND_PATH))

    def test_tool_query_environment_ignores_caller_path_and_git_settings(self) -> None:
        environment = COLLECTOR.tool_query_environment()
        self.assertEqual(environment["PATH"], ":".join(COLLECTOR.SYSTEM_COMMAND_PATH))
        self.assertNotIn("GIT_DIR", environment)
        self.assertNotIn("GIT_WORK_TREE", environment)
        self.assertEqual(environment["GIT_CONFIG_GLOBAL"], os.devnull)

    def test_symlinked_tool_is_rejected_before_identity_capture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "tool"
            target.write_text("tool", encoding="utf-8")
            link = root / "tool-link"
            link.symlink_to(target)
            with self.assertRaises(COLLECTOR.ToolError):
                COLLECTOR.regular_file_identity(link)


class WitnessTests(unittest.TestCase):
    """The compiler witness has strict, request-specific effective argv parsing."""

    @staticmethod
    def compilation(*arguments: str) -> list[str]:
        """Return the common fixed shape of a Rust compilation invocation."""

        return ["--crate-name", "example", "--emit=metadata", *arguments]

    def test_reference_requires_exact_generic_cpu_and_no_feature_or_target(self) -> None:
        accepted = self.compilation("-C", "target-cpu=generic")
        self.assertEqual(COLLECTOR.effective_arguments(accepted, COLLECTOR.POLICY_REFERENCE), accepted)
        for arguments in [
            self.compilation(),
            self.compilation("-Ctarget-cpu=native"),
            self.compilation("-Ctarget-cpu=generic", "-Ctarget-feature=+fp16"),
            self.compilation("--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=generic"),
            self.compilation("-Ctarget-cpu=generic", "@hidden.rsp"),
        ]:
            with self.subTest(arguments=arguments):
                with self.assertRaises(COLLECTOR.WitnessViolation):
                    COLLECTOR.effective_arguments(arguments, COLLECTOR.POLICY_REFERENCE)

    def test_candle_target_and_host_support_policies_are_distinct(self) -> None:
        target = self.compilation(
            "--target",
            COLLECTOR.CANDLE_TARGET,
            "-Ctarget-cpu=generic",
            "-Ctarget-feature=+fp16",
        )
        self.assertEqual(COLLECTOR.effective_arguments(target, COLLECTOR.POLICY_CANDLE), target)
        host = self.compilation()
        effective_host = COLLECTOR.effective_arguments(host, COLLECTOR.POLICY_CANDLE)
        self.assertEqual(effective_host[-2:], ["-C", "target-cpu=generic"])
        for arguments in [
            self.compilation("--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=generic"),
            self.compilation(
                "--target",
                COLLECTOR.CANDLE_TARGET,
                "-Ctarget-cpu=generic",
                "-Ctarget-feature=+fp16,+neon",
            ),
            self.compilation(
                "--target",
                COLLECTOR.CANDLE_TARGET,
                "--target",
                COLLECTOR.CANDLE_TARGET,
                "-Ctarget-cpu=generic",
                "-Ctarget-feature=+fp16",
            ),
            self.compilation("--target=x86_64-apple-darwin", "-Ctarget-cpu=generic"),
        ]:
            with self.subTest(arguments=arguments):
                with self.assertRaises(COLLECTOR.WitnessViolation):
                    COLLECTOR.effective_arguments(arguments, COLLECTOR.POLICY_CANDLE)

    def test_rejected_witness_persists_no_raw_command_or_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            witness = Path(directory)
            environment = {
                COLLECTOR.WITNESS_DIRECTORY: str(witness),
                COLLECTOR.WITNESS_REQUEST: "reference",
                COLLECTOR.WITNESS_RUSTC: "/reviewed/rustc",
                COLLECTOR.WITNESS_POLICY: COLLECTOR.POLICY_REFERENCE,
            }
            status = COLLECTOR.run_witness(
                ["/reviewed/rustc", *self.compilation("-Ctarget-cpu=native")], environment
            )
            records = [json.loads(path.read_text(encoding="utf-8")) for path in witness.glob("*.json")]
        self.assertEqual(status, COLLECTOR.WITNESS_FAILURE)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["verdict"], "rejected")
        self.assertNotIn("raw_rustc_argv", record)
        self.assertNotIn("effective_rustc_argv", record)

    def test_nested_launcher_composition_is_stripped_exactly_once(self) -> None:
        """Cargo composes RUSTC_WRAPPER with RUSTC_WORKSPACE_WRAPPER."""

        script = str(COLLECTOR.SCRIPT)
        compilation = self.compilation("-Ctarget-cpu=generic")
        for depth in (1, 2):
            with tempfile.TemporaryDirectory() as directory:
                witness = Path(directory)
                environment = {
                    COLLECTOR.WITNESS_DIRECTORY: str(witness),
                    COLLECTOR.WITNESS_REQUEST: "reference",
                    COLLECTOR.WITNESS_RUSTC: "/reviewed/rustc",
                    COLLECTOR.WITNESS_POLICY: COLLECTOR.POLICY_REFERENCE,
                }
                executed: list[list[str]] = []
                with mock.patch.object(COLLECTOR.os, "execv", side_effect=lambda p, a: executed.append(a)):
                    status = COLLECTOR.run_witness(
                        [script] * depth + ["/reviewed/rustc", *compilation], environment
                    )
                records = [
                    json.loads(path.read_text(encoding="utf-8")) for path in witness.glob("*.json")
                ]
            with self.subTest(depth=depth):
                if depth == 1:
                    self.assertIsNone(status)  # execv replaced the process
                    self.assertEqual(len(executed), 1)
                    self.assertEqual(executed[0][0], "/reviewed/rustc")
                    self.assertEqual(records[-1]["verdict"], "accepted")
                else:
                    self.assertEqual(status, COLLECTOR.WITNESS_FAILURE)
                    self.assertEqual(executed, [])
                    self.assertEqual(records[-1]["verdict"], "rejected")

    def test_unwrapped_foreign_compiler_is_still_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            witness = Path(directory)
            environment = {
                COLLECTOR.WITNESS_DIRECTORY: str(witness),
                COLLECTOR.WITNESS_REQUEST: "reference",
                COLLECTOR.WITNESS_RUSTC: "/reviewed/rustc",
                COLLECTOR.WITNESS_POLICY: COLLECTOR.POLICY_REFERENCE,
            }
            status = COLLECTOR.run_witness(
                ["/hostile/rustc", *self.compilation("-Ctarget-cpu=generic")], environment
            )
        self.assertEqual(status, COLLECTOR.WITNESS_FAILURE)


class SourceAndReportTests(unittest.TestCase):
    """Archive/source rejection and report fields preserve the no-authority boundary."""

    def test_dirty_source_is_rejected_without_exposing_status_paths(self) -> None:
        with mock.patch.object(COLLECTOR, "run_capture", return_value=" M sensitive-path\n"):
            with self.assertRaisesRegex(COLLECTOR.SourceError, "dirty or has untracked"):
                COLLECTOR.require_clean_source("/reviewed/git", clean_environment())

    def test_changed_submodule_is_rejected_before_archive(self) -> None:
        with mock.patch.object(COLLECTOR, "run_capture", return_value="+deadbeef nested\n"):
            with self.assertRaisesRegex(COLLECTOR.SourceError, "unresolved or changed submodule"):
                COLLECTOR.require_clean_submodules("/reviewed/git", clean_environment())

    def test_clean_submodule_inventory_is_reported_only_as_a_digest(self) -> None:
        with mock.patch.object(COLLECTOR, "run_capture", return_value=" deadbeef nested\n"):
            identity = COLLECTOR.require_clean_submodules("/reviewed/git", clean_environment())
        self.assertEqual(len(identity), 64)

    def test_unavailable_report_keeps_current_required_facts_non_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report_directory = Path(directory) / "report"
            report_directory.mkdir()
            environment = clean_environment()
            environment["CARGO_HOME"] = ""
            with (
                mock.patch.dict(COLLECTOR.os.environ, environment, clear=True),
                mock.patch.object(COLLECTOR.tempfile, "mkdtemp", return_value=str(report_directory)),
            ):
                with self.assertRaises(COLLECTOR.AdmissionError):
                    COLLECTOR.run_controlled_build()
            report = json.loads((report_directory / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["outcome"], "unavailable")
        self.assertEqual(report["failure_stage"], "admission")
        self.assertIn("not_an_execution_authority", report["non_authority"])
        self.assertEqual(
            report["required_unavailable"],
            ["native_runtime_loader_closure", "fma_contraction", "fast_math"],
        )


class ControlAndRepeatabilityTests(unittest.TestCase):
    """The retained generic-only control and three-run repeatability evidence."""

    @staticmethod
    def compilation(*arguments: str) -> list[str]:
        """Return the common fixed shape of a Rust compilation invocation."""

        return ["--crate-name", "example", "--emit=metadata", *arguments]

    def test_control_policy_requires_target_generic_and_no_features(self) -> None:
        accepted = self.compilation(
            "--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=generic"
        )
        self.assertEqual(
            COLLECTOR.effective_arguments(accepted, COLLECTOR.POLICY_CANDLE_GENERIC_CONTROL),
            accepted,
        )
        # Host-support compilations for an explicit target carry no --target
        # on their argv and must receive the wrapper-owned generic CPU.
        bare_host = self.compilation()
        effective_host = COLLECTOR.effective_arguments(
            bare_host, COLLECTOR.POLICY_CANDLE_GENERIC_CONTROL
        )
        self.assertEqual(effective_host[-2:], ["-C", "target-cpu=generic"])
        for arguments in [
            self.compilation("--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=generic", "-Ctarget-feature=+fp16"),
            self.compilation("--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=native"),
            self.compilation("-Ctarget-cpu=generic"),
            self.compilation("--target", COLLECTOR.CANDLE_TARGET, "-Ctarget-cpu=generic", "@hidden.rsp"),
            self.compilation("--target", "x86_64-apple-darwin", "-Ctarget-cpu=generic"),
        ]:
            with self.subTest(arguments=arguments):
                with self.assertRaises(COLLECTOR.WitnessViolation):
                    COLLECTOR.effective_arguments(arguments, COLLECTOR.POLICY_CANDLE_GENERIC_CONTROL)

    def test_positive_candle_child_environment_keeps_generic_plus_fp16(self) -> None:
        inherited = clean_environment()
        candle = next(r for r in COLLECTOR.REQUESTS if r.policy == COLLECTOR.POLICY_CANDLE)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = COLLECTOR.controlled_environment(
                inherited,
                cargo_home=root / "cargo-home",
                target_dir=root / "target",
                witness_dir=root / "witness",
                request=candle,
                rustc="/reviewed/rustc",
                rustdoc="/reviewed/rustdoc",
            )
        self.assertEqual(
            environment["CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"],
            "-C target-cpu=generic -C target-feature=+fp16",
        )

    def test_control_child_environment_sets_generic_only_target_flags(self) -> None:
        inherited = clean_environment()
        request = COLLECTOR.CANDLE_GENERIC_CONTROL
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            environment = COLLECTOR.controlled_environment(
                inherited,
                cargo_home=root / "cargo-home",
                target_dir=root / "target",
                witness_dir=root / "witness",
                request=request,
                rustc="/reviewed/rustc",
                rustdoc="/reviewed/rustdoc",
            )
        self.assertEqual(
            environment["CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"],
            "-C target-cpu=generic",
        )

    def test_repeatability_detection_requires_the_exact_passing_line(self) -> None:
        passing = f"test {COLLECTOR.REPEATABILITY_TEST} ... ok\n"
        self.assertTrue(COLLECTOR.repeatability_test_passed(passing))
        self.assertFalse(COLLECTOR.repeatability_test_passed("test other ... ok"))
        self.assertFalse(
            COLLECTOR.repeatability_test_passed(f"test {COLLECTOR.REPEATABILITY_TEST} ... FAILED")
        )
        with self.assertRaises(COLLECTOR.CargoFailure):
            COLLECTOR.require_candle_repeatability(COLLECTOR.CargoResult(0, "test other ... ok", ""))

    def test_generic_control_accepts_only_the_expected_failure_shape(self) -> None:
        records = [{"kind": "compilation", "request": "candle-generic-control", "verdict": "accepted"}]
        diagnostics = (
            "error: this crate requires `std::arch::aarch64::fullfp16`\n"
            " --> vendor/gemm-f16/src/microkernel.rs\n"
        )
        expected = COLLECTOR.CargoResult(101, "", diagnostics)
        COLLECTOR.require_generic_candle_control(expected, records)

        for result in [
            COLLECTOR.CargoResult(0, "ok", ""),
            COLLECTOR.CargoResult(101, "", "error: some unrelated failure"),
            COLLECTOR.CargoResult(101, "", "error inside gemm-f16 but no feature name"),
        ]:
            with self.subTest(status=result.status):
                with self.assertRaises(COLLECTOR.CargoFailure):
                    COLLECTOR.require_generic_candle_control(result, records)
        rejected = [
            {"kind": "compilation", "request": "candle-generic-control", "verdict": "rejected"}
        ]
        with self.assertRaises(COLLECTOR.CargoFailure):
            COLLECTOR.require_generic_candle_control(expected, rejected)

    def test_report_entries_record_evidence_without_raw_output(self) -> None:
        candle = next(r for r in COLLECTOR.REQUESTS if r.policy == COLLECTOR.POLICY_CANDLE)
        passing = COLLECTOR.CargoResult(
            0, f"test {COLLECTOR.REPEATABILITY_TEST} ... ok\n", ""
        )
        records = [{"kind": "compilation", "request": candle.name, "verdict": "accepted"}]
        entry = COLLECTOR.build_report_entry(candle, passing, records)
        self.assertEqual(entry["same_engine_repeatability"]["status"], "passed")
        self.assertEqual(entry["same_engine_repeatability"]["test"], COLLECTOR.REPEATABILITY_TEST)
        self.assertNotIn("expected_failure", entry)
        self.assertEqual(len(entry["witness_digest"]), 64)

        failing_entry = COLLECTOR.build_report_entry(
            candle, COLLECTOR.CargoResult(0, "no repeatability line", ""), records
        )
        self.assertEqual(failing_entry["same_engine_repeatability"]["status"], "absent")

        control = COLLECTOR.CANDLE_GENERIC_CONTROL
        diagnostics = "requires fullfp16 in gemm-f16"
        control_entry = COLLECTOR.build_report_entry(
            control,
            COLLECTOR.CargoResult(101, "", diagnostics),
            records,
        )
        self.assertEqual(control_entry["expected_failure"]["status"], "observed")
        self.assertEqual(control_entry["expected_failure"]["crate"], "gemm-f16")
        self.assertNotIn("same_engine_repeatability", control_entry)


if __name__ == "__main__":
    unittest.main()
