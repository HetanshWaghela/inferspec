#!/usr/bin/env python3
"""Produce W1.1a Rust-ISA evidence before Cargo starts a reviewed build.

This launcher intentionally controls only the Rust compiler argument boundary described in
``plan.md``. It is not a toolchain or binary-provenance verifier, a hermetic build system, or a
replay admission mechanism.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import Mapping, Sequence


SCHEMA = "inferspec.w1.1a.rust-isa-evidence"
VERSION = 0
WITNESS_MARKER = "INFERSPEC_W1_1A_RUSTC_WITNESS"
WITNESS_DIRECTORY = "INFERSPEC_W1_1A_WITNESS_DIRECTORY"
WITNESS_BUILD = "INFERSPEC_W1_1A_WITNESS_BUILD"
WITNESS_REQUEST = "INFERSPEC_W1_1A_WITNESS_REQUEST"
WITNESS_POLICY = "INFERSPEC_W1_1A_WITNESS_POLICY"
WITNESS_RUSTC = "INFERSPEC_W1_1A_WITNESS_RUSTC"
WITNESS_FAILURE = 86
CANDLE_TARGET = "aarch64-apple-darwin"
CANDLE_LOCK_SHA256 = "f52d86732831be6466c12fb8eecc8f9445fc6c9e80c1522a43ad03f459d5e9df"
POLICY_GENERIC = "generic"
POLICY_CANDLE_FP16 = "candle-fp16"
POLICY_CANDLE_GENERIC_CONTROL = "candle-generic-control"
REPEATABILITY_TEST = "three_fresh_stock_subprocesses_are_exactly_repeatable_without_comparison"
GENERIC_CONTROL_FAILURE_STAGE = "cargo-candle-generic-control"
GENERIC_CONTROL_EXPECTED_CRATE = "gemm-f16"
GENERIC_CONTROL_EXPECTED_DIAGNOSTIC = "fullfp16"

EXACT_REJECTED_OVERRIDE_NAMES = frozenset(
    {
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "CARGO_BUILD_RUSTFLAGS",
        "RUSTC",
        "CARGO_BUILD_RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_TARGET",
    }
)


class EvidenceError(Exception):
    """A controlled W1.1a evidence-launcher failure."""


class AdmissionError(EvidenceError):
    """An ambient compiler-control channel was present before Cargo started."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class ToolProbeError(EvidenceError):
    """A required local Cargo or Rust compiler query failed."""


class CargoFailure(EvidenceError):
    """A fixed evidence build did not complete successfully."""


class WitnessViolation(EvidenceError):
    """An observed compiler invocation violated the W1.1a ISA predicate."""


@dataclass(frozen=True)
class BuildRequest:
    """One fixed Cargo request eligible for W1.1a evidence."""

    name: str
    arguments: tuple[str, ...]
    policy: str


@dataclass(frozen=True)
class CargoResult:
    """The exit status and diagnostics of one fixed Cargo request."""

    status: int
    stdout: str
    stderr: str


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
REQUESTS = (
    BuildRequest(
        "root",
        ("test", "--workspace", "--all-features", "--locked"),
        POLICY_GENERIC,
    ),
    BuildRequest(
        "candle",
        (
            "test",
            "--manifest-path",
            str(ROOT / "adapters/candle/Cargo.toml"),
            "--all-features",
            "--locked",
            "--target",
            CANDLE_TARGET,
        ),
        POLICY_CANDLE_FP16,
    ),
)

CANDLE_GENERIC_CONTROL_REQUEST = BuildRequest(
    "candle-generic-control",
    (
        "test",
        "--manifest-path",
        str(ROOT / "adapters/candle/Cargo.toml"),
        "--all-features",
        "--locked",
        "--target",
        CANDLE_TARGET,
    ),
    POLICY_CANDLE_GENERIC_CONTROL,
)


def is_target_rustflags_name(name: str) -> bool:
    """Return whether ``name`` is a canonical Cargo target-rustflags environment name."""

    prefix = "CARGO_TARGET_"
    suffix = "_RUSTFLAGS"
    if not name.startswith(prefix) or not name.endswith(suffix):
        return False
    middle = name[len(prefix) : -len(suffix)]
    if not middle:
        return False
    if not any("A" <= character <= "Z" or "0" <= character <= "9" for character in middle):
        return False
    return all(
        "A" <= character <= "Z" or "0" <= character <= "9" or character == "_"
        for character in middle
    )


def rejected_override_name(environment: Mapping[str, str]) -> str | None:
    """Return the first present ambient compiler-control key, without observing its value."""

    for name in sorted(environment):
        if name in EXACT_REJECTED_OVERRIDE_NAMES or is_target_rustflags_name(name):
            return name
    return None


def require_clean_admission(environment: Mapping[str, str]) -> None:
    """Reject caller-supplied compiler controls before resolving or invoking Cargo."""

    name = rejected_override_name(environment)
    if name is not None:
        raise AdmissionError(name)


def resolve_command(name: str, environment: Mapping[str, str]) -> str:
    """Resolve a required command using the launcher's inherited PATH."""

    resolved = shutil.which(name, path=environment.get("PATH"))
    if resolved is None:
        raise ToolProbeError(f"required command is unavailable: {name}")
    # Keep a rustup proxy's command name intact: resolving ~/.cargo/bin/rustc to the rustup
    # binary changes argv[0] and turns a Rustc query into a rustup query.
    return str(Path(resolved).absolute())


def run_capture(arguments: Sequence[str], environment: Mapping[str, str]) -> str:
    """Run a local tool query and return UTF-8 stdout on success."""

    try:
        completed = subprocess.run(
            list(arguments),
            check=False,
            env=dict(environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise ToolProbeError(f"could not execute {arguments[0]}: {error.strerror}") from error
    if completed.returncode != 0:
        raise ToolProbeError(f"{arguments[0]} query failed with exit status {completed.returncode}")
    return completed.stdout


def rustc_host(version: str) -> str:
    """Extract the exact Rust host triple from a successful ``rustc -Vv`` query."""

    for line in version.splitlines():
        if line.startswith("host: "):
            return line.removeprefix("host: ")
    raise ToolProbeError("rustc -Vv did not report a host target")


def candle_lock_digest() -> str:
    """Return the SHA-256 digest of the checked-in Candle lockfile bytes."""

    lockfile = ROOT / "adapters/candle/Cargo.lock"
    try:
        return hashlib.sha256(lockfile.read_bytes()).hexdigest()
    except OSError as error:
        raise ToolProbeError(f"could not read Candle Cargo.lock: {error.strerror}") from error


def candle_context_evidence(
    rustc: str, version: str, environment: Mapping[str, str]
) -> dict[str, object]:
    """Verify and record the narrow local Apple AArch64 Candle exception preconditions."""

    host = rustc_host(version)
    if host != CANDLE_TARGET:
        raise ToolProbeError("Candle FP16 evidence requires local rustc host aarch64-apple-darwin")
    digest = candle_lock_digest()
    if digest != CANDLE_LOCK_SHA256:
        raise ToolProbeError("Candle Cargo.lock bytes differ from the accepted digest")
    target_cfg = run_capture([rustc, "--print", "cfg", "--target", CANDLE_TARGET], environment)
    sysctl = resolve_command("sysctl", environment)
    fp16 = run_capture([sysctl, "-n", "hw.optional.arm.FEAT_FP16"], environment)
    if fp16.strip() != "1":
        raise ToolProbeError("Apple hardware capability hw.optional.arm.FEAT_FP16 is not exactly 1")
    return {
        "candle_lockfile_sha256": digest,
        "host": host,
        "target_cfg_query": {"argv": [rustc, "--print", "cfg", "--target", CANDLE_TARGET], "stdout": target_cfg},
        "hardware_capability_query": {
            "argv": [sysctl, "-n", "hw.optional.arm.FEAT_FP16"],
            "stdout": fp16,
        },
    }


def controlled_environment(
    inherited: Mapping[str, str],
    rustc: str,
    witness_directory: Path,
    build: str,
    request: str,
    policy: str,
) -> dict[str, str]:
    """Create Cargo's controlled child environment after successful admission."""

    environment = dict(inherited)
    for name in tuple(environment):
        if (
            name in EXACT_REJECTED_OVERRIDE_NAMES
            or is_target_rustflags_name(name)
            or name.startswith("INFERSPEC_W1_1A_")
        ):
            environment.pop(name, None)
    environment["RUSTC"] = rustc
    environment["CARGO_BUILD_RUSTC"] = rustc
    environment["RUSTC_WRAPPER"] = str(SCRIPT)
    environment["CARGO_BUILD_RUSTC_WRAPPER"] = str(SCRIPT)
    environment["RUSTC_WORKSPACE_WRAPPER"] = str(SCRIPT)
    environment["CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"] = str(SCRIPT)
    environment[WITNESS_MARKER] = "1"
    environment[WITNESS_DIRECTORY] = str(witness_directory)
    environment[WITNESS_BUILD] = build
    environment[WITNESS_REQUEST] = request
    environment[WITNESS_POLICY] = policy
    environment[WITNESS_RUSTC] = rustc
    if policy == POLICY_CANDLE_FP16:
        environment["CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"] = (
            "-C target-cpu=generic -C target-feature=+fp16"
        )
    return environment


def compiler_kind(arguments: Sequence[str]) -> str:
    """Classify a Rust compiler invocation without inspecting source or output files."""

    if "--emit=llvm-ir" in arguments and arguments[-1:] == ["-"]:
        return "probe"
    if "--crate-name" in arguments and any(
        argument == "--emit" or argument.startswith("--emit=") for argument in arguments
    ):
        return "compilation"
    return "probe"


def codegen_values(arguments: Sequence[str]) -> list[str]:
    """Extract all Rustc ``-C``/``--codegen`` values from supported argv spellings."""

    values: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {"-C", "--codegen"}:
            if index + 1 >= len(arguments):
                raise WitnessViolation(f"{argument} has no value")
            values.append(arguments[index + 1])
            index += 2
            continue
        if argument.startswith("-C") and argument != "-C":
            values.append(argument[2:])
        elif argument.startswith("--codegen="):
            values.append(argument.removeprefix("--codegen="))
        index += 1
    return values


def target_values(arguments: Sequence[str]) -> list[str]:
    """Extract all Rustc ``--target`` values from supported argv spellings."""

    values: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--target":
            if index + 1 >= len(arguments):
                raise WitnessViolation("--target has no value")
            values.append(arguments[index + 1])
            index += 2
            continue
        if argument.startswith("--target="):
            values.append(argument.removeprefix("--target="))
        index += 1
    return values


def target_controls(arguments: Sequence[str]) -> tuple[list[str], list[str]]:
    """Return target CPU and target-feature values without accepting either one."""

    target_cpus: list[str] = []
    target_features: list[str] = []
    for value in codegen_values(arguments):
        if value.startswith("target-cpu="):
            target_cpus.append(value.removeprefix("target-cpu="))
        elif value.startswith("target-feature="):
            target_features.append(value.removeprefix("target-feature="))
    return target_cpus, target_features


def validate_compilation_arguments(
    arguments: Sequence[str], expected_features: Sequence[str] = ()
) -> None:
    """Enforce exactly one generic target CPU and the complete expected feature set."""

    if any(argument.startswith("@") for argument in arguments):
        raise WitnessViolation("response-file compiler arguments are not inspectable")
    target_cpus, target_features = target_controls(arguments)
    if target_cpus != ["generic"]:
        raise WitnessViolation("compilation requires exactly one target-cpu=generic")
    if target_features != list(expected_features):
        if expected_features:
            raise WitnessViolation("compilation requires exactly one target-feature=+fp16")
        raise WitnessViolation("target-feature control is forbidden")


def effective_compilation_arguments(
    raw_arguments: Sequence[str], policy: str
) -> tuple[str, list[str]]:
    """Select and validate the request-scoped effective compiler argv policy."""

    raw = list(raw_arguments)
    if policy == POLICY_GENERIC:
        if target_values(raw):
            raise WitnessViolation("generic request must not select a Rust target")
        validate_compilation_arguments(raw)
        return POLICY_GENERIC, raw

    if policy not in {POLICY_CANDLE_FP16, POLICY_CANDLE_GENERIC_CONTROL}:
        raise WitnessViolation("witness policy is unknown")

    targets = target_values(raw)
    if not targets:
        raw_cpus, raw_features = target_controls(raw)
        if raw_cpus or raw_features:
            raise WitnessViolation("Candle host-support compilation has ambient target control")
        effective = [*raw, "-C", "target-cpu=generic"]
        validate_compilation_arguments(effective)
        return "candle-host-support", effective
    if targets != [CANDLE_TARGET]:
        raise WitnessViolation("Candle target compilation must select aarch64-apple-darwin exactly once")
    if policy == POLICY_CANDLE_FP16:
        validate_compilation_arguments(raw, ("+fp16",))
        return "candle-target-fp16", raw
    validate_compilation_arguments(raw)
    return "candle-target-generic-control", raw


def write_witness_record(directory: Path, record: Mapping[str, object]) -> None:
    """Atomically write one independent witness record for a concurrent compiler process."""

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{os.getpid()}-{uuid.uuid4().hex}.json"
    try:
        with path.open("x", encoding="utf-8") as output:
            json.dump(record, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
    except OSError as error:
        raise WitnessViolation(f"could not record compiler invocation: {error.strerror}") from error


def run_witness(arguments: Sequence[str], environment: Mapping[str, str]) -> int:
    """Record, validate, and execute one Cargo-provided Rust compiler invocation."""

    directory = environment.get(WITNESS_DIRECTORY)
    build = environment.get(WITNESS_BUILD)
    request = environment.get(WITNESS_REQUEST)
    policy = environment.get(WITNESS_POLICY)
    owned_rustc = environment.get(WITNESS_RUSTC)
    if directory is None or build is None or request is None or policy is None or owned_rustc is None:
        print("w1.1a-isa-evidence: witness invocation lacks launcher control", file=sys.stderr)
        return WITNESS_FAILURE

    raw_wrapper_argv = [str(SCRIPT), *arguments]
    candidate = list(arguments)
    record: dict[str, object] = {
        "build": build,
        "kind": "unknown",
        "pid": os.getpid(),
        "raw_rustc_argv": candidate,
        "raw_wrapper_argv": raw_wrapper_argv,
        "request": request,
    }

    def reject(reason: str) -> int:
        """Record a fail-closed wrapper decision when enough control exists to do so."""

        record["branch"] = "rejected"
        record["error"] = reason
        record["effective_rustc_argv"] = list(record["raw_rustc_argv"])
        record["verdict"] = "rejected"
        try:
            write_witness_record(Path(directory), record)
        except WitnessViolation:
            pass
        print(f"w1.1a-isa-evidence: effective-rustc-argv: {reason}", file=sys.stderr)
        return WITNESS_FAILURE

    if not candidate:
        return reject("witness invocation lacks rustc argv")
    try:
        nested_launcher = Path(candidate[0]).resolve() == SCRIPT
    except OSError:
        nested_launcher = False
    if nested_launcher:
        if len(candidate) < 2:
            return reject("nested witness lacks rustc argv")
        candidate = candidate[1:]
        try:
            if Path(candidate[0]).resolve() == SCRIPT:
                return reject("nested witness depth is not accepted")
        except OSError:
            pass

    # Preserve the rustup proxy command spelling. Resolving ~/.cargo/bin/rustc to the rustup
    # binary changes argv[0] and makes the eventual execution behave as rustup instead of rustc.
    rustc = candidate[0]
    record["raw_rustc_argv"] = list(candidate)
    if Path(rustc).absolute() != Path(owned_rustc).absolute():
        return reject("witness compiler differs from launcher-controlled rustc")
    rustc_arguments = candidate[1:]
    kind = compiler_kind(rustc_arguments)
    record["kind"] = kind
    try:
        if any(argument.startswith("@") for argument in rustc_arguments):
            raise WitnessViolation("response-file compiler arguments are not inspectable")
        if kind == "compilation":
            branch, effective_arguments = effective_compilation_arguments(rustc_arguments, policy)
        else:
            branch, effective_arguments = "probe", rustc_arguments
        record["branch"] = branch
        record["effective_rustc_argv"] = [rustc, *effective_arguments]
        record["verdict"] = "accepted"
        write_witness_record(Path(directory), record)
    except WitnessViolation as error:
        return reject(str(error))

    try:
        os.execv(rustc, record["effective_rustc_argv"])
    except OSError as error:
        print(f"w1.1a-isa-evidence: could not execute rustc: {error.strerror}", file=sys.stderr)
        return WITNESS_FAILURE


def read_records(directory: Path) -> list[object]:
    """Read all witness records in a deterministic filename order."""

    records: list[object] = []
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open(encoding="utf-8") as input_file:
                records.append(json.load(input_file))
        except (OSError, json.JSONDecodeError) as error:
            raise ToolProbeError(f"could not read witness record {path.name}: {error}") from error
    return records


def run_cargo_request(
    cargo: str,
    request: BuildRequest,
    environment: Mapping[str, str],
    target_directory: Path,
) -> CargoResult:
    """Run one fixed Cargo request without a shell or caller-controlled arguments."""

    child_environment = dict(environment)
    child_environment["CARGO_TARGET_DIR"] = str(target_directory)
    child_environment["CARGO_BUILD_TARGET_DIR"] = str(target_directory)
    try:
        completed = subprocess.run(
            [cargo, *request.arguments],
            check=False,
            cwd=ROOT,
            env=child_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise CargoFailure(f"could not execute fixed {request.name} request: {error.strerror}") from error
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    return CargoResult(completed.returncode, completed.stdout, completed.stderr)


def write_report(path: Path, report: Mapping[str, object]) -> None:
    """Write the transient launcher report with stable JSON key ordering."""

    try:
        with path.open("w", encoding="utf-8") as output:
            json.dump(report, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
    except OSError as error:
        raise ToolProbeError(f"could not write transient evidence report: {error.strerror}") from error


def request_records(records: Sequence[object], request: str) -> list[dict[str, object]]:
    """Return this request's well-formed witness records in their stable file order."""

    selected: list[dict[str, object]] = []
    for record in records:
        if isinstance(record, dict) and record.get("request") == request:
            selected.append(record)
    return selected


def require_positive_request(
    request: BuildRequest, result: CargoResult, records: Sequence[dict[str, object]]
) -> None:
    """Reject a positive request lacking a successful complete witnessed build."""

    if result.status != 0:
        raise CargoFailure(f"fixed {request.name} request failed with exit status {result.status}")
    compilation_count = sum(record.get("kind") == "compilation" for record in records)
    if compilation_count == 0:
        raise CargoFailure(f"fixed {request.name} request produced no witnessed compilations")
    if any(record.get("verdict") != "accepted" for record in records):
        raise CargoFailure(f"fixed {request.name} request has rejected compiler arguments")
    if request.name == "candle" and not repeatability_test_passed(result.stdout):
        raise CargoFailure("fixed Candle request did not run the three-process repeatability test")


def require_generic_candle_control(
    result: CargoResult, records: Sequence[dict[str, object]]
) -> None:
    """Confirm the retained generic-only Candle failure control without treating it as evidence."""

    diagnostics = f"{result.stdout}\n{result.stderr}"
    if result.status == 0:
        raise CargoFailure("generic-only Candle control unexpectedly succeeded")
    if GENERIC_CONTROL_EXPECTED_CRATE not in diagnostics:
        raise CargoFailure("generic-only Candle control failed outside the expected gemm-f16 crate")
    if GENERIC_CONTROL_EXPECTED_DIAGNOSTIC not in diagnostics:
        raise CargoFailure("generic-only Candle control failed without the expected fullfp16 diagnostic")
    compilation_count = sum(record.get("kind") == "compilation" for record in records)
    if compilation_count == 0:
        raise CargoFailure("generic-only Candle control produced no witnessed compilations")
    if any(record.get("verdict") != "accepted" for record in records):
        raise CargoFailure("generic-only Candle control has rejected compiler arguments")


def build_report_entry(
    cargo: str,
    request: BuildRequest,
    result: CargoResult,
    records: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Build the canonical summary for one fixed Cargo request."""

    entry: dict[str, object] = {
        "argv": [cargo, *request.arguments],
        "compilation_count": sum(record.get("kind") == "compilation" for record in records),
        "cwd": str(ROOT),
        "name": request.name,
        "policy": request.policy,
        "status": result.status,
    }
    if request.name == "candle":
        entry["same_engine_repeatability"] = {
            "status": "passed"
            if result.status == 0 and repeatability_test_passed(result.stdout)
            else "absent",
            "test": REPEATABILITY_TEST,
        }
    if request.policy == POLICY_CANDLE_GENERIC_CONTROL:
        diagnostics = f"{result.stdout}\n{result.stderr}"
        entry["expected_failure"] = {
            "crate": GENERIC_CONTROL_EXPECTED_CRATE,
            "diagnostic": GENERIC_CONTROL_EXPECTED_DIAGNOSTIC,
            "stage": GENERIC_CONTROL_FAILURE_STAGE,
            "status": "observed"
            if result.status != 0
            and GENERIC_CONTROL_EXPECTED_CRATE in diagnostics
            and GENERIC_CONTROL_EXPECTED_DIAGNOSTIC in diagnostics
            else "absent",
        }
    return entry


def repeatability_test_passed(stdout: str) -> bool:
    """Return whether Cargo recorded the required named test as an exact passing result."""

    expected = f"test {REPEATABILITY_TEST} ... ok"
    return any(line.strip() == expected for line in stdout.splitlines())


def run_evidence(*, generic_candle_control: bool = False) -> Path:
    """Run fixed W1.1a evidence or its fixed generic-only Candle scientific control."""

    inherited = dict(os.environ)
    report_directory = Path(tempfile.mkdtemp(prefix="inferspec-w1.1a-isa-"))
    witness_directory = report_directory / "witness"
    report_path = report_directory / "report.json"
    report: dict[str, object] = {
        "builds": [],
        "compiler_version_query": None,
        "candle_context": {},
        "failure_stage": None,
        "schema": SCHEMA,
        "version": VERSION,
        "witness_records": [],
    }
    stage = "admission"
    try:
        require_clean_admission(inherited)
        stage = "tool-resolution"
        cargo = resolve_command("cargo", inherited)
        rustc = resolve_command("rustc", inherited)
        stage = "compiler-version-query"
        version = run_capture([rustc, "-Vv"], inherited)
        report["compiler_version_query"] = {"argv": [rustc, "-Vv"], "stdout": version}
        stage = "candle-context"
        report["candle_context"] = candle_context_evidence(rustc, version, inherited)
        requests = (CANDLE_GENERIC_CONTROL_REQUEST,) if generic_candle_control else REQUESTS
        for request in requests:
            request_id = uuid.uuid4().hex
            environment = controlled_environment(
                inherited,
                rustc,
                witness_directory,
                request.name,
                request_id,
                request.policy,
            )
            stage = f"cargo-{request.name}"
            result = run_cargo_request(
                cargo,
                request,
                environment,
                report_directory / f"{request.name}-target",
            )
            stage = f"witness-records-{request.name}"
            all_records = read_records(witness_directory)
            records = request_records(all_records, request_id)
            report["witness_records"] = all_records
            builds = report["builds"]
            if not isinstance(builds, list):
                raise ToolProbeError("launcher report has an invalid builds field")
            builds.append(build_report_entry(cargo, request, result, records))
            stage = f"request-validation-{request.name}"
            if generic_candle_control:
                require_generic_candle_control(result, records)
            else:
                require_positive_request(request, result, records)
        report["outcome"] = (
            "generic-candle-control-confirmed" if generic_candle_control else "accepted"
        )
        if generic_candle_control:
            report["failure_stage"] = GENERIC_CONTROL_FAILURE_STAGE
    except EvidenceError as error:
        report["outcome"] = "rejected"
        report["reason"] = str(error)
        report["failure_stage"] = stage
        write_report(report_path, report)
        raise
    write_report(report_path, report)
    return report_path


def main(arguments: Sequence[str]) -> int:
    """Select private witness mode, fixed control, or public positive evidence mode."""

    if arguments and os.environ.get(WITNESS_MARKER) == "1":
        return run_witness(arguments, os.environ)
    if os.environ.get(WITNESS_MARKER) is not None:
        print("w1.1a-isa-evidence: launcher mode cannot inherit witness control", file=sys.stderr)
        return 2
    generic_candle_control = tuple(arguments) == ("--candle-generic-control",)
    if arguments and not generic_candle_control:
        print("w1.1a-isa-evidence: no public arguments are accepted", file=sys.stderr)
        return 2
    try:
        report = run_evidence(generic_candle_control=generic_candle_control)
    except AdmissionError as error:
        print(f"w1.1a-isa-evidence: admission-rejected: {error.name}", file=sys.stderr)
        return 2
    except EvidenceError as error:
        print(f"w1.1a-isa-evidence: evidence-failed: {error}", file=sys.stderr)
        return 1
    marker = (
        "W1_1A_RUST_ISA_CANDLE_GENERIC_CONTROL"
        if generic_candle_control
        else "W1_1A_RUST_ISA_EVIDENCE"
    )
    print(f"{marker}={report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
