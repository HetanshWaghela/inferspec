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


class FmaProbeTests(unittest.TestCase):
    """The fixed FMA-contraction probe argv, parser, and witness integration."""

    @staticmethod
    def full_assembly() -> str:
        """Return pinned-toolchain-shaped asm covering every fixed class."""

        return "\n".join(
            [
                "\t.subsections_via_symbols",
                "\t.globl\t_w1_1b_fma_probe_probe_explicit_mul_add",
                "_w1_1b_fma_probe_probe_explicit_mul_add:",
                "\tfmadd\ts0, s0, s1, s2",
                "\tret",
                "",
                "\t.globl\t_w1_1b_fma_probe_probe_fused_expression",
                "_w1_1b_fma_probe_probe_fused_expression:",
                "\tfmul\ts0, s0, s1",
                "\tfadd\ts0, s0, s1",
                "\tret",
                "",
                "\t.globl\t_w1_1b_fma_probe_probe_mixed_products",
                "_w1_1b_fma_probe_probe_mixed_products:",
                "\tfmul\ts0, s0, s1",
                "\tfadd\ts0, s0, s2",
                "\tret",
                "",
                "\t.globl\t_w1_1b_fma_probe_probe_square_then_add",
                "_w1_1b_fma_probe_probe_square_then_add:",
                "\tfmul\ts0, s0, s0",
                "\tfadd\ts0, s0, s1",
                "\tret",
                "",
                "\t.globl\t_w1_1b_fma_probe_probe_chained_products",
                "_w1_1b_fma_probe_probe_chained_products:",
                "\tfmul\ts0, s0, s1",
                "\tfadd\ts0, s0, s2",
                "\tret",
                "",
            ]
        )

    def test_probe_arguments_match_the_reviewed_lane_policies(self) -> None:
        checkout = Path("/reviewed-checkout")
        reference = COLLECTOR.fma_probe_arguments(COLLECTOR.POLICY_REFERENCE, checkout)
        self.assertNotIn("--target", reference)
        self.assertIn("target-cpu=generic", reference)
        self.assertNotIn("target-feature=+fp16", " ".join(reference))
        candle = COLLECTOR.fma_probe_arguments(COLLECTOR.POLICY_CANDLE, checkout)
        self.assertEqual(candle[candle.index("--target") + 1], COLLECTOR.CANDLE_TARGET)
        self.assertIn("target-cpu=generic", candle)
        self.assertIn("target-feature=+fp16", candle)
        for arguments in (reference, candle):
            with self.subTest(policy="lane"):
                self.assertEqual(arguments[arguments.index("--crate-name") + 1], COLLECTOR.FMA_PROBE_CRATE_NAME)
                self.assertIn("--emit=asm", arguments)
                self.assertTrue(arguments[-1].endswith("fma_contraction_v0.rs"))
                self.assertIn(str(checkout), arguments[-1])
        with self.assertRaises(COLLECTOR.ControlledBuildError):
            COLLECTOR.fma_probe_arguments(COLLECTOR.POLICY_CANDLE_GENERIC_CONTROL, checkout)

    def test_classification_covers_every_fixed_class_from_real_sections(self) -> None:
        assembly = self.full_assembly()
        self.assertEqual(
            COLLECTOR.classify_fma_probe_asm(assembly),
            {
                "explicit_mul_add": "contracted",
                "fused_expression": "not_contracted",
                "mixed_products": "not_contracted",
                "square_then_add": "not_contracted",
                "chained_products": "not_contracted",
            },
        )

    def test_missing_class_or_unknown_symbols_fail_closed(self) -> None:
        partial = (
            "\t.globl\t_w1_1b_fma_probe_probe_explicit_mul_add\n"
            "_w1_1b_fma_probe_probe_explicit_mul_add:\n"
            "\tfmadd\ts0, s0, s1, s2\n"
        )
        with self.assertRaises(COLLECTOR.CargoFailure):
            COLLECTOR.classify_fma_probe_asm(partial)
        foreign = "\t.globl\t_other_symbol\n_other_symbol:\n\tfmadd\ts0, s0, s1, s2\n"
        with self.assertRaises(COLLECTOR.CargoFailure):
            COLLECTOR.classify_fma_probe_asm(foreign)

    def test_probe_runner_requires_accepted_witnesses_and_digests_records(self) -> None:
        accepted = [
            {
                "kind": "compilation",
                "request": "fma-probe-reference",
                "verdict": "accepted",
                "effective_argv_sha256": "a" * 64,
            }
        ]
        assembly = self.full_assembly()
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory)
            for lane in ("reference", "candle"):
                witness = evidence / "fma-probe-evidence" / f"fma-probe-{lane}" / "witness"
                witness.mkdir(parents=True)
                record = dict(accepted[0], request=f"fma-probe-{lane}")
                (witness / "1-record.json").write_text(json.dumps(record), encoding="utf-8")
            with (
                mock.patch.object(
                    COLLECTOR,
                    "fma_probe_arguments",
                    return_value=("--emit=asm", "-o", "-", "probe.rs"),
                ),
                mock.patch.object(
                    COLLECTOR.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=0, stdout=assembly.encode(), stderr=b""),
                ),
            ):
                entries = COLLECTOR.run_fma_probes("/reviewed/rustc", Path("/checkout"), evidence / "fma-probe-evidence")
        self.assertEqual(len(entries), 2)
        for entry in entries:
            with self.subTest(lane=entry["lane"]):
                self.assertEqual(entry["protocol"], COLLECTOR.FMA_PROBE_PROTOCOL)
                self.assertEqual(entry["classification"]["explicit_mul_add"], "contracted")
                self.assertEqual(len(entry["witness_digest"]), 64)

        rejected = [dict(accepted[0], verdict="rejected")]
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory)
            witness = evidence / "fma-probe-evidence" / "fma-probe-reference" / "witness"
            witness.mkdir(parents=True)
            (witness / "1-record.json").write_text(json.dumps(rejected[0]), encoding="utf-8")
            with (
                mock.patch.object(COLLECTOR, "fma_probe_arguments", return_value=("--emit=asm", "probe.rs")),
                mock.patch.object(
                    COLLECTOR.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=0, stdout=assembly.encode(), stderr=b""),
                ),
            ):
                with self.assertRaises(COLLECTOR.CargoFailure):
                    COLLECTOR.run_fma_probes("/reviewed/rustc", Path("/checkout"), evidence / "fma-probe-evidence")

    def test_fast_math_ir_arguments_match_the_reviewed_lane_policies(self) -> None:
        checkout = Path("/reviewed-checkout")
        reference = COLLECTOR.fast_math_probe_arguments(COLLECTOR.POLICY_REFERENCE, checkout)
        self.assertIn("--emit=llvm-ir", reference)
        self.assertNotIn("--target", reference)
        candle = COLLECTOR.fast_math_probe_arguments(COLLECTOR.POLICY_CANDLE, checkout)
        self.assertEqual(candle[candle.index("--target") + 1], COLLECTOR.CANDLE_TARGET)
        self.assertIn("target-feature=+fp16", candle)
        with self.assertRaises(COLLECTOR.ControlledBuildError):
            COLLECTOR.fast_math_probe_arguments(COLLECTOR.POLICY_CANDLE_GENERIC_CONTROL, checkout)

    def test_fast_math_absence_assertion_detects_reassociation_flags(self) -> None:
        clean = (
            "define float @w1_1b_fma_probe_probe_fused_expression(float %a, float %b, float %c) {\n"
            "  %p = fmul float %a, %b\n"
            "  %s = fadd float %p, %c\n"
            "  ret float %s\n"
            "}\n"
        )
        self.assertEqual(
            COLLECTOR.classify_fast_math_ir(clean),
            {"fma_contraction_source": "absent"},
        )
        for hostile in [
            clean.replace("fmul float", "fmul fast float"),
            clean.replace("fmul float", "fmul reassoc float"),
            clean.replace("fmul float", "fmul contract float"),
            clean.replace("fmul float", "fmul nnan float"),
            clean + 'attributes #0 = { "afn" }\n',
        ]:
            with self.subTest(hostile=hostile.splitlines()[2]):
                self.assertEqual(
                    COLLECTOR.classify_fast_math_ir(hostile),
                    {"fma_contraction_source": "present"},
                )

    def test_fast_math_probe_runner_requires_accepted_witnesses(self) -> None:
        ir = b"define float @probe() {\n  ret float 1.0\n}\n"
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory)
            for lane in ("reference", "candle"):
                witness = evidence / "fast-math-probe-evidence" / f"fast-math-probe-{lane}" / "witness"
                witness.mkdir(parents=True)
                record = {
                    "kind": "compilation",
                    "request": f"fast-math-probe-{lane}",
                    "verdict": "accepted",
                }
                (witness / "1-record.json").write_text(json.dumps(record), encoding="utf-8")
            with (
                mock.patch.object(
                    COLLECTOR,
                    "fast_math_probe_arguments",
                    return_value=("--emit=llvm-ir", "-o", "-", "probe.rs"),
                ),
                mock.patch.object(
                    COLLECTOR.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=0, stdout=ir, stderr=b""),
                ),
            ):
                entries = COLLECTOR.run_fast_math_probes("/reviewed/rustc", Path("/checkout"), evidence / "fast-math-probe-evidence")
        self.assertEqual(len(entries), 2)
        for entry in entries:
            with self.subTest(lane=entry["lane"]):
                self.assertEqual(entry["assertion"], "absent")
                self.assertEqual(entry["artifact"], COLLECTOR.FAST_MATH_PROBE_ARTIFACT)
                self.assertEqual(len(entry["witness_digest"]), 64)

    def test_rust_compiler_identity_matches_the_reviewed_canonical_bytes(self) -> None:
        version_output = (
            "rustc 1.94.0 (4a4ef493e 2026-03-02)\nbinary: rustc\n"
            "commit-hash: 4a4ef493e3a1484c6e321570238084b38d48d6db\n"
            "host: aarch64-apple-darwin\nrelease: 1.94.0\n"
        )
        identity = COLLECTOR.rust_compiler_identity(version_output)
        # Independently computed over the exact documented canonical bytes.
        self.assertEqual(
            identity,
            "649af135864211b7436e639c7706167388c8ad5cc8e8143809ec4b37fd93167a",
        )
        with self.assertRaises(COLLECTOR.ToolError):
            COLLECTOR.rust_compiler_identity("rustc 1.94.0 (x)\nrelease: 1.94.0\n")

    def test_source_tree_identity_covers_exact_archive_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "source.tar"
            archive.write_bytes(b"reviewed archive bytes")
            first = COLLECTOR.source_tree_identity(archive)
            second = COLLECTOR.source_tree_identity(archive)
        self.assertEqual(first, second)
        self.assertEqual(first, COLLECTOR.digest_bytes(b"reviewed archive bytes"))
        self.assertEqual(len(first), 64)

    def test_capability_vector_records_present_and_missing_keys_per_backend(self) -> None:
        def sysctl_side_effect(arguments, **_kwargs):
            key = arguments[-1]
            if key == "hw.optional.arm.FEAT_I8MM":
                raise COLLECTOR.ToolError(f"unknown oid: {key}")
            if key == "hw.optional.neon":
                return "1\n"
            return "1"

        with mock.patch.object(COLLECTOR, "run_capture", side_effect=sysctl_side_effect):
            entries = COLLECTOR.run_capability_probes(Path("/checkout"))
        self.assertEqual(len(entries), 2)
        backends = {entry["backend"] for entry in entries}
        self.assertEqual(
            backends,
            {"reference_scalar_backend", "candle_cpu_apple_aarch64_backend"},
        )
        for entry in entries:
            with self.subTest(backend=entry["backend"]):
                capabilities = entry["capabilities"]
                self.assertEqual(len(capabilities), len(COLLECTOR.CAPABILITY_KEYS))
                self.assertEqual(capabilities["hw.optional.neon"], "present")
                self.assertEqual(capabilities["hw.optional.arm.FEAT_I8MM"], "not_present")
                self.assertEqual(len(entry["vector_digest"]), 64)
        reference_entry = next(e for e in entries if e["lane"] == "reference")
        candle_entry = next(e for e in entries if e["lane"] == "candle")
        self.assertNotEqual(reference_entry["vector_digest"], candle_entry["vector_digest"])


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
