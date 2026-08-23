#!/usr/bin/env python3
"""Collect fresh, non-authoritative W1.1b local build evidence.

The collector has no public arguments and is deliberately not a launcher.  It
creates a Git-archive checkout plus fresh Cargo home and target directories,
then runs only fixed reviewed build requests with an effective-rustc-argv
witness.  Its transient JSON record contains opaque digests and explicit
``unavailable`` facts; it is not a fixture, capsule, executable authority,
replay result, or comparison verdict.
"""

from __future__ import annotations

import hashlib
import json
import os
import pwd
from dataclasses import dataclass
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid
from typing import Mapping, Sequence


SCHEMA = "inferspec.w1.1b.controlled-build-evidence"
VERSION = 0
ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
ACCOUNT_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)
SYSTEM_COMMAND_PATH = ("/usr/bin", "/bin", "/usr/sbin", "/sbin")
WITNESS_MARKER = "INFERSPEC_W1_1B_RUSTC_WITNESS"
WITNESS_DIRECTORY = "INFERSPEC_W1_1B_WITNESS_DIRECTORY"
WITNESS_REQUEST = "INFERSPEC_W1_1B_WITNESS_REQUEST"
WITNESS_RUSTC = "INFERSPEC_W1_1B_WITNESS_RUSTC"
WITNESS_POLICY = "INFERSPEC_W1_1B_WITNESS_POLICY"
WITNESS_FAILURE = 87
CANDLE_TARGET = "aarch64-apple-darwin"
CANDLE_LOCK_SHA256 = "f52d86732831be6466c12fb8eecc8f9445fc6c9e80c1522a43ad03f459d5e9df"
POLICY_REFERENCE = "reference-generic"
POLICY_CANDLE = "candle-aarch64-fp16"
POLICY_CANDLE_GENERIC_CONTROL = "candle-aarch64-generic-control"
POLICY_CANDLE_BIN_CLOSURE = "candle-bin-closure"
REPEATABILITY_TEST = "three_fresh_stock_subprocesses_are_exactly_repeatable_without_comparison"
GENERIC_CONTROL_EXPECTED_CRATE = "gemm-f16"
GENERIC_CONTROL_EXPECTED_DIAGNOSTIC = "fullfp16"
FMA_PROBE_PROTOCOL = "fma-contraction-v0"
FMA_PROBE_CLASSES = (
    "explicit_mul_add",
    "fused_expression",
    "mixed_products",
    "square_then_add",
    "chained_products",
)
FMA_PROBE_CONTRACTED_MNEMONICS = frozenset({"fmadd", "fmadds"})
FMA_PROBE_CRATE_NAME = "w1_1b_fma_probe"
FMA_PROBE_LANES = (
    ("reference", POLICY_REFERENCE),
    ("candle", POLICY_CANDLE),
)
FAST_MATH_PROBE_PROTOCOL = "fast-math-absence-v0"
FAST_MATH_PROBE_ARTIFACT = "fma_contraction_source"
FAST_MATH_FORBIDDEN_TOKENS = ("afn", "arcp", "contract", "fast", "ninf", "nnan", "nsz", "reassoc")
CAPABILITY_PROBE_PROTOCOL = "capability-vector-dispatch-v0"
CAPABILITY_KEYS = (
    "hw.optional.neon",
    "hw.optional.arm.FEAT_FP16",
    "hw.optional.arm.FEAT_AES",
    "hw.optional.arm.FEAT_PMULL",
    "hw.optional.arm.FEAT_SHA1",
    "hw.optional.arm.FEAT_SHA256",
    "hw.optional.arm.FEAT_SHA3",
    "hw.optional.arm.FEAT_SHA512",
    "hw.optional.arm.FEAT_BF16",
    "hw.optional.arm.FEAT_I8MM",
    "hw.optional.armv8_1_atomics",
)
CAPABILITY_BACKENDS = (
    ("reference", "reference_scalar_backend"),
    ("candle", "candle_cpu_apple_aarch64_backend"),
)


class ControlledBuildError(Exception):
    """A fresh controlled W1.1b build could not produce evidence."""


class AdmissionError(ControlledBuildError):
    """A caller-supplied build-control channel was present."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class SourceError(ControlledBuildError):
    """The reviewed source tree could not be archived exactly."""


class ToolError(ControlledBuildError):
    """A required reviewed tool was not available."""


class CargoFailure(ControlledBuildError):
    """A fixed Cargo build did not complete with valid witness evidence."""


class WitnessViolation(ControlledBuildError):
    """An effective compiler invocation did not satisfy the fixed policy."""


@dataclass(frozen=True)
class BuildRequest:
    """One source-controlled Cargo request; callers cannot supply arguments."""

    name: str
    arguments: tuple[str, ...]
    policy: str


@dataclass(frozen=True)
class CargoResult:
    """The bounded result of a fixed Cargo process."""

    status: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class ResolvedTool:
    """A regular non-symlink local tool with an opaque observed identity."""

    path: str
    identity: str


REQUESTS = (
    BuildRequest(
        "reference",
        ("build", "--locked", "--package", "inferspec-reference-adapter"),
        POLICY_REFERENCE,
    ),
    BuildRequest(
        "candle",
        (
            "test",
            "--locked",
            "--manifest-path",
            "adapters/candle/Cargo.toml",
            "--all-features",
            "--target",
            CANDLE_TARGET,
        ),
        POLICY_CANDLE,
    ),
)

CANDLE_GENERIC_CONTROL = BuildRequest(
    "candle-generic-control",
    (
        "test",
        "--locked",
        "--manifest-path",
        "adapters/candle/Cargo.toml",
        "--all-features",
        "--target",
        CANDLE_TARGET,
    ),
    POLICY_CANDLE_GENERIC_CONTROL,
)

CANDLE_BIN_CLOSURE = BuildRequest(
    "candle-bin-closure",
    (
        "build",
        "--locked",
        "--manifest-path",
        "adapters/candle/Cargo.toml",
        "--bin",
        "inferspec-candle-adapter",
        "--target",
        CANDLE_TARGET,
    ),
    POLICY_CANDLE_BIN_CLOSURE,
)

EXACT_REJECTED_NAMES = frozenset(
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
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "CARGO_BUILD_TARGET_DIR",
        "CARGO_INCREMENTAL",
        "CARGO_BUILD_INCREMENTAL",
        "CARGO_CONFIG",
        "CARGO_CONFIG_PATH",
        "CARGO_REGISTRY_TOKEN",
        "CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS",
        "CARGO_CREDENTIAL_PROCESS",
        "CC",
        "CXX",
        "AR",
        "RANLIB",
        "NM",
        "STRIP",
        "OBJC",
        "CFLAGS",
        "CXXFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "BINDGEN_EXTRA_CLANG_ARGS",
        "RUSTC_LINKER",
        "RUSTUP_HOME",
        "RUSTUP_TOOLCHAIN",
        "SDKROOT",
        "DEVELOPER_DIR",
        "TOOLCHAINS",
        "MACOSX_DEPLOYMENT_TARGET",
        "LD",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LIBRARY_PATH",
    }
)


def is_cargo_target_override(name: str) -> bool:
    """Return whether a target-specific Rust/linker environment variable is present."""

    prefix = "CARGO_TARGET_"
    suffixes = ("_RUSTFLAGS", "_LINKER", "_AR", "_RUNNER")
    if not name.startswith(prefix):
        return False
    return any(
        name.endswith(suffix)
        and bool(name[len(prefix) : -len(suffix)])
        and all(
            character.isascii() and (character.isupper() or character.isdigit() or character == "_")
            for character in name[len(prefix) : -len(suffix)]
        )
        for suffix in suffixes
    )


def is_native_tool_override(name: str) -> bool:
    """Return whether a common target-specific C/C++ tool channel is present."""

    return name.startswith(
        (
            "CC_",
            "CXX_",
            "AR_",
            "RANLIB_",
            "NM_",
            "STRIP_",
            "TARGET_CC",
            "TARGET_CXX",
            "CMAKE_",
            "PKG_CONFIG",
            "BINDGEN_",
            "XCODE_",
        )
    )


def is_cargo_configuration_override(name: str) -> bool:
    """Return whether a caller can redirect registry, network, or config resolution."""

    return name.startswith(
        (
            "CARGO_REGISTRIES_",
            "CARGO_SOURCE_",
            "CARGO_HTTP_",
            "CARGO_NET_",
            "CARGO_CREDENTIAL_",
            "CARGO_PROFILE_",
            "RUSTUP_",
        )
    )


def is_git_source_override(name: str) -> bool:
    """Return whether an environment variable can redirect Git source identity."""

    return name in {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_ATTR_NOSYSTEM",
        "GIT_CEILING_DIRECTORIES",
        "GIT_DISCOVERY_ACROSS_FILESYSTEM",
        "GIT_EXEC_PATH",
        "GIT_TEMPLATE_DIR",
    } or name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))


def is_rustc_internal_override(name: str) -> bool:
    """Return whether an internal Rust compiler control was caller supplied."""

    return name.startswith(("RUSTC_", "CARGO_CFG_"))


def is_loader_override(name: str) -> bool:
    """Return whether a dynamic-loader search or injection channel is present."""

    return name.startswith(("DYLD_", "LD_"))


def rejected_override_name(environment: Mapping[str, str]) -> str | None:
    """Return the first prohibited channel by name without reading its value."""

    for name in sorted(environment):
        if (
            name in EXACT_REJECTED_NAMES
            or name.startswith("INFERSPEC_W1_1B_")
            or is_cargo_target_override(name)
            or is_native_tool_override(name)
            or is_cargo_configuration_override(name)
            or is_git_source_override(name)
            or is_rustc_internal_override(name)
            or is_loader_override(name)
        ):
            return name
    return None


def require_clean_admission(environment: Mapping[str, str]) -> None:
    """Fail before Git or Cargo when an ambient build-control channel is supplied."""

    name = rejected_override_name(environment)
    if name is not None:
        raise AdmissionError(name)


def digest_bytes(value: bytes) -> str:
    """Return a stable opaque SHA-256 identity for local evidence."""

    return hashlib.sha256(value).hexdigest()


def regular_file_identity(path: Path) -> str:
    """Return a regular, non-symlink tool's stable opaque byte identity."""

    try:
        before = path.lstat()
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise ToolError(f"required tool is not a regular non-symlink file: {path.name}")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ToolError(f"could not verify required tool {path.name}: {error.strerror}") from error
    try:
        with os.fdopen(descriptor, "rb", closefd=True) as input_file:
            identity = hashlib.file_digest(input_file, "sha256").hexdigest()
            observed = os.fstat(input_file.fileno())
        after = path.lstat()
    except OSError as error:
        raise ToolError(f"could not read required tool {path.name}: {error.strerror}") from error
    if (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        observed.st_dev,
        observed.st_ino,
        observed.st_size,
        observed.st_mtime_ns,
    ) or (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    ) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ToolError(f"required tool changed during identity capture: {path.name}")
    return identity


def resolve_system_command(name: str) -> ResolvedTool:
    """Resolve a required tool only from the fixed system command directories."""

    resolved = shutil.which(name, path=os.pathsep.join(SYSTEM_COMMAND_PATH))
    if resolved is None:
        raise ToolError(f"required command is unavailable: {name}")
    path = Path(resolved).absolute()
    return ResolvedTool(str(path), regular_file_identity(path))


def tool_query_environment() -> dict[str, str]:
    """Return the isolated environment used before Cargo to resolve pinned tools."""

    return {
        "HOME": str(ACCOUNT_HOME),
        "PATH": os.pathsep.join(SYSTEM_COMMAND_PATH),
        "RUSTUP_HOME": str(ACCOUNT_HOME / ".rustup"),
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_CONFIG_COUNT": "0",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def resolve_rust_tool(name: str) -> tuple[ResolvedTool, ResolvedTool]:
    """Resolve one pinned real Rust tool through a verified account-local rustup binary."""

    rustup_path = ACCOUNT_HOME / ".cargo" / "bin" / "rustup"
    rustup = ResolvedTool(str(rustup_path), regular_file_identity(rustup_path))
    location = run_capture([rustup.path, "which", name], cwd=ROOT, environment=tool_query_environment())
    candidate = Path(location.strip())
    if not candidate.is_absolute() or "\n" in location.strip():
        raise ToolError(f"rustup did not resolve an absolute {name} executable")
    return ResolvedTool(str(candidate), regular_file_identity(candidate)), rustup


def run_capture(arguments: Sequence[str], *, cwd: Path, environment: Mapping[str, str]) -> str:
    """Run a reviewed query and return stdout only when it succeeds."""

    try:
        completed = subprocess.run(
            list(arguments),
            check=False,
            cwd=cwd,
            env=dict(environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise ToolError(f"could not execute {arguments[0]}: {error.strerror}") from error
    if completed.returncode != 0:
        raise ToolError(f"{Path(arguments[0]).name} query failed with exit status {completed.returncode}")
    return completed.stdout


def require_clean_source(git: str, environment: Mapping[str, str]) -> str:
    """Reject dirty or untracked source before creating a commit archive."""

    status = run_capture(
        [git, "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=ROOT,
        environment=environment,
    )
    if status:
        raise SourceError("reviewed source is dirty or has untracked inputs")
    return run_capture([git, "rev-parse", "--verify", "HEAD^{commit}"], cwd=ROOT, environment=environment).strip()


def require_clean_submodules(git: str, environment: Mapping[str, str]) -> str:
    """Reject unresolved or changed recursive submodules before source archival."""

    status = run_capture([git, "submodule", "status", "--recursive"], cwd=ROOT, environment=environment)
    if any(not line.startswith(" ") for line in status.splitlines()):
        raise SourceError("reviewed source has an unresolved or changed submodule")
    return digest_bytes(status.encode())


def extract_archive(git: str, source_revision: str, directory: Path, environment: Mapping[str, str]) -> Path:
    """Materialize only the committed source as a fresh private Git archive."""

    try:
        completed = subprocess.run(
            [git, "archive", "--format=tar", source_revision],
            check=False,
            cwd=ROOT,
            env=dict(environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as error:
        raise SourceError(f"could not create reviewed archive: {error.strerror}") from error
    if completed.returncode != 0:
        raise SourceError("could not create reviewed archive")
    archive_path = directory / "source.tar"
    archive_path.write_bytes(completed.stdout)
    checkout = directory / "source"
    checkout.mkdir()
    with tarfile.open(archive_path) as archive:
        root = checkout.resolve()
        for member in archive.getmembers():
            destination = (checkout / member.name).resolve()
            if destination != root and root not in destination.parents:
                raise SourceError("reviewed archive contains an unsafe member")
        archive.extractall(checkout, filter="data")
    return checkout


def source_tree_identity(archive_path: Path) -> str:
    """Return the opaque content identity over the exact archive bytes."""

    return digest_bytes(archive_path.read_bytes())


def rust_compiler_identity(version_output: str) -> str:
    """Return the opaque canonical (release, host) compiler identity.

    Mirrors the reviewed `rustc-version-host-v0` recipe: sorted compact JSON
    over protocol/version/host, hashed. The registry derives the same digest
    from reviewed constants, so both sides agree byte-for-byte.
    """

    release, host = rustc_version_host(version_output)
    record = {"host": host, "protocol": "rustc-version-host-v0", "version": release}
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return digest_bytes(canonical.encode())


def rustc_version_host(version_output: str) -> tuple[str, str]:
    """Extract the release line and host triple from `rustc -Vv` output."""

    release = None
    host = None
    for line in version_output.splitlines():
        if line.startswith("rustc "):
            release = line.strip()
        elif line.startswith("host: "):
            host = line.removeprefix("host: ").strip()
    if not release or not host:
        raise ToolError("rustc -Vv did not report a release and host")
    return release, host


def candle_lock_digest(checkout: Path) -> str:
    """Return the fixed Candle lockfile identity from the archived source only."""

    try:
        return digest_bytes((checkout / "adapters/candle/Cargo.lock").read_bytes())
    except OSError as error:
        raise SourceError(f"could not read archived Candle Cargo.lock: {error.strerror}") from error


def rustc_host(version: str) -> str:
    """Extract the compiler host triple without admitting an unstructured value."""

    for line in version.splitlines():
        if line.startswith("host: ") and line.removeprefix("host: "):
            return line.removeprefix("host: ")
    raise ToolError("rustc -Vv did not report a host target")


def require_candle_preconditions(rustc: str, environment: Mapping[str, str], checkout: Path) -> dict[str, str]:
    """Verify the narrow accepted Apple Candle lane before its fixed request."""

    version = run_capture([rustc, "-Vv"], cwd=checkout, environment=environment)
    if rustc_host(version) != CANDLE_TARGET:
        raise ToolError("Candle controlled build requires local rustc host aarch64-apple-darwin")
    lock_digest = candle_lock_digest(checkout)
    if lock_digest != CANDLE_LOCK_SHA256:
        raise SourceError("archived Candle Cargo.lock differs from the accepted digest")
    sysctl = resolve_system_command("sysctl")
    fp16 = run_capture(
        [sysctl.path, "-n", "hw.optional.arm.FEAT_FP16"], cwd=checkout, environment=environment
    )
    if fp16.strip() != "1":
        raise ToolError("Apple hardware capability hw.optional.arm.FEAT_FP16 is not exactly 1")
    return {
        "candle_lockfile_sha256": lock_digest,
        "hardware_capability": digest_bytes(fp16.encode()),
        "rustc_version": digest_bytes(version.encode()),
    }


def compiler_kind(arguments: Sequence[str]) -> str:
    """Classify compiler probes separately from compilations."""

    if "--crate-name" in arguments and any(
        argument == "--emit" or argument.startswith("--emit=") for argument in arguments
    ):
        if "--emit=llvm-ir" in arguments and arguments[-1:] == ["-"]:
            return "probe"
        return "compilation"
    return "probe"


def codegen_values(arguments: Sequence[str]) -> list[str]:
    """Parse all supported Rustc codegen flag spellings without accepting omissions."""

    values: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {"-C", "--codegen"}:
            if index + 1 == len(arguments):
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
    """Parse every Rustc target flag and reject duplicate or unexpected targets later."""

    values: list[str] = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--target":
            if index + 1 == len(arguments):
                raise WitnessViolation("--target has no value")
            values.append(arguments[index + 1])
            index += 2
            continue
        if argument.startswith("--target="):
            values.append(argument.removeprefix("--target="))
        index += 1
    return values


def validate_compilation_arguments(arguments: Sequence[str], policy: str) -> None:
    """Enforce the only two reviewed effective Rust ISA policies."""

    if any(argument.startswith("@") for argument in arguments):
        raise WitnessViolation("response-file compiler arguments are not inspectable")
    target_cpus = [value.removeprefix("target-cpu=") for value in codegen_values(arguments) if value.startswith("target-cpu=")]
    target_features = [value.removeprefix("target-feature=") for value in codegen_values(arguments) if value.startswith("target-feature=")]
    if target_cpus != ["generic"]:
        raise WitnessViolation("compilation requires exactly one target-cpu=generic")
    targets = target_values(arguments)
    if policy == POLICY_REFERENCE:
        if targets:
            raise WitnessViolation("reference compilation must not select a Rust target")
        if target_features:
            raise WitnessViolation("reference compilation forbids target-feature control")
        return
    if policy in {POLICY_CANDLE, POLICY_CANDLE_BIN_CLOSURE}:
        if not targets:
            # Cargo host-support compilations for an explicit target do not
            # inherit target rustflags.  The wrapper supplies generic itself.
            if target_features:
                raise WitnessViolation("Candle host-support compilation forbids target-feature control")
            return
        if targets != [CANDLE_TARGET]:
            raise WitnessViolation("Candle target compilation selects the wrong target")
        if target_features != ["+fp16"]:
            raise WitnessViolation("Candle target compilation requires exactly target-feature=+fp16")
        return
    if policy == POLICY_CANDLE_GENERIC_CONTROL:
        # The retained negative control compiles the same fixed Candle target
        # with launcher-owned generic flags and no feature control.  It must
        # reach the expected gemm-f16 fullfp16 diagnostic, never a witness
        # rejection and never success.  Host-support compilations for an
        # explicit target carry no --target on their argv and receive the
        # wrapper-owned generic CPU exactly like the positive lane.
        if not targets:
            if target_features:
                raise WitnessViolation("Candle control host-support compilation forbids target-feature control")
            return
        if targets != [CANDLE_TARGET]:
            raise WitnessViolation("Candle control compilation selects the wrong target")
        if target_features:
            raise WitnessViolation("Candle control compilation forbids target-feature control")
        return
    raise WitnessViolation("unknown reviewed build policy")


def effective_arguments(arguments: Sequence[str], policy: str) -> list[str]:
    """Return the exact argv the owned wrapper will execute after validation."""

    raw = list(arguments)
    if compiler_kind(raw) != "compilation":
        if any(argument.startswith("@") for argument in raw):
            raise WitnessViolation("response-file compiler arguments are not inspectable")
        return raw
    if (
        policy in {POLICY_CANDLE, POLICY_CANDLE_GENERIC_CONTROL, POLICY_CANDLE_BIN_CLOSURE}
        and not target_values(raw)
    ):
        raw.extend(("-C", "target-cpu=generic"))
    validate_compilation_arguments(raw, policy)
    return raw


def write_witness_record(directory: Path, record: Mapping[str, object]) -> None:
    """Write one bounded record per compiler process without command/path values."""

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{os.getpid()}-{uuid.uuid4().hex}.json"
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"))
    try:
        path.write_text(payload + "\n", encoding="utf-8")
    except OSError as error:
        raise WitnessViolation(f"could not write compiler witness: {error.strerror}") from error


def run_witness(arguments: Sequence[str], environment: Mapping[str, str]) -> int:
    """Validate and execute a Cargo compiler request under the owned wrapper."""

    directory = environment.get(WITNESS_DIRECTORY)
    request = environment.get(WITNESS_REQUEST)
    rustc = environment.get(WITNESS_RUSTC)
    policy = environment.get(WITNESS_POLICY)
    if directory is None or request is None or rustc is None or policy is None or not arguments:
        print("w1.1b-controlled-build: witness lacks launcher control", file=sys.stderr)
        return WITNESS_FAILURE
    candidate = list(arguments)
    record: dict[str, object] = {"kind": "unknown", "request": request, "verdict": "rejected"}

    def reject(error: str) -> int:
        record["error"] = error
        try:
            write_witness_record(Path(directory), record)
        except WitnessViolation:
            pass
        print(f"w1.1b-controlled-build: witness-rejected: {error}", file=sys.stderr)
        return WITNESS_FAILURE

    if Path(candidate[0]).absolute() != Path(rustc).absolute():
        # Cargo composes RUSTC_WRAPPER with RUSTC_WORKSPACE_WRAPPER, so a
        # workspace-member invocation can arrive with one leading copy of
        # this launcher.  Strip exactly one level; deeper nesting is a
        # hostile or misconfigured composition and fails closed.
        try:
            nested_launcher = Path(candidate[0]).resolve() == SCRIPT.resolve()
        except OSError:
            nested_launcher = False
        if not nested_launcher:
            return reject("witness compiler differs from the launcher-controlled rustc")
        if len(candidate) < 2:
            return reject("nested witness lacks rustc argv")
        candidate = candidate[1:]
        try:
            if Path(candidate[0]).resolve() == SCRIPT.resolve():
                return reject("nested witness depth is not accepted")
        except OSError:
            pass
        if Path(candidate[0]).absolute() != Path(rustc).absolute():
            return reject("witness compiler differs from the launcher-controlled rustc")
    compiler_arguments = candidate[1:]
    record["kind"] = compiler_kind(compiler_arguments)
    try:
        effective = effective_arguments(compiler_arguments, policy)
        record["effective_argv_sha256"] = digest_bytes("\0".join([rustc, *effective]).encode())
        record["verdict"] = "accepted"
        write_witness_record(Path(directory), record)
    except WitnessViolation as error:
        return reject(str(error))
    try:
        os.execv(rustc, [rustc, *effective])
    except OSError as error:
        return reject(f"could not execute launcher-controlled rustc: {error.strerror}")


def controlled_environment(
    inherited: Mapping[str, str], *, cargo_home: Path, target_dir: Path, witness_dir: Path, request: BuildRequest, rustc: str, rustdoc: str
) -> dict[str, str]:
    """Create a minimal fresh child environment after all caller controls are rejected."""

    environment = {
        "HOME": str(cargo_home / "home"),
        "PATH": os.pathsep.join(SYSTEM_COMMAND_PATH),
        "CARGO_HOME": str(cargo_home),
        "CARGO_TARGET_DIR": str(target_dir),
        "CARGO_BUILD_TARGET_DIR": str(target_dir),
        "RUSTC": rustc,
        "CARGO_BUILD_RUSTC": rustc,
        # Doctest compilation invokes rustdoc, which Cargo resolves from PATH
        # unless pinned.  The minimal child PATH has no rustdoc, so the
        # launcher-owned reviewed binary is explicit.
        "RUSTDOC": rustdoc,
        "RUSTC_WRAPPER": str(SCRIPT),
        "CARGO_BUILD_RUSTC_WRAPPER": str(SCRIPT),
        "RUSTC_WORKSPACE_WRAPPER": str(SCRIPT),
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER": str(SCRIPT),
        WITNESS_MARKER: "1",
        WITNESS_DIRECTORY: str(witness_dir),
        WITNESS_REQUEST: request.name,
        WITNESS_RUSTC: rustc,
        WITNESS_POLICY: request.policy,
    }
    (cargo_home / "home").mkdir(parents=True, exist_ok=True)
    if request.policy in {POLICY_CANDLE, POLICY_CANDLE_BIN_CLOSURE}:
        environment["CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"] = (
            "-C target-cpu=generic -C target-feature=+fp16"
        )
    elif request.policy == POLICY_CANDLE_GENERIC_CONTROL:
        # The retained negative control keeps the fixed Candle target strictly
        # generic and feature-free so the build must fail inside gemm-f16 with
        # the expected fullfp16 diagnostic.
        environment["CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS"] = "-C target-cpu=generic"
    return environment


def run_cargo(cargo: str, checkout: Path, request: BuildRequest, environment: Mapping[str, str]) -> CargoResult:
    """Run exactly one fixed Cargo build request from the private archive."""

    try:
        completed = subprocess.run(
            [cargo, *request.arguments],
            check=False,
            cwd=checkout,
            env=dict(environment),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise CargoFailure(f"could not execute fixed {request.name} build: {error.strerror}") from error
    return CargoResult(completed.returncode, completed.stdout, completed.stderr)


def read_request_records(directory: Path, request: str) -> list[dict[str, object]]:
    """Read and shape-check all witness records for one fixed build request."""

    records: list[dict[str, object]] = []
    for path in sorted(directory.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CargoFailure(f"could not read compiler witness: {error}") from error
        if not isinstance(value, dict):
            raise CargoFailure("compiler witness is not an object")
        if value.get("request") == request:
            records.append(value)
    return records


def require_witnessed_success(request: BuildRequest, result: CargoResult, records: Sequence[dict[str, object]]) -> None:
    """Require a successful fixed build and complete accepted compiler witnesses."""

    if result.status != 0:
        raise CargoFailure(f"fixed {request.name} build failed with exit status {result.status}")
    if not records:
        raise CargoFailure(f"fixed {request.name} build produced no compiler witness")
    if any(record.get("verdict") != "accepted" for record in records):
        raise CargoFailure(f"fixed {request.name} build has rejected compiler arguments")
    if not any(record.get("kind") == "compilation" for record in records):
        raise CargoFailure(f"fixed {request.name} build produced no compilation witness")


def repeatability_test_passed(stdout: str) -> bool:
    """Return whether Cargo recorded the required named test as an exact passing result."""

    expected = f"test {REPEATABILITY_TEST} ... ok"
    return any(line.strip() == expected for line in stdout.splitlines())


def require_candle_repeatability(result: CargoResult) -> None:
    """Require the three fresh same-engine subprocess repeatability evidence."""

    if not repeatability_test_passed(result.stdout):
        raise CargoFailure(
            "fixed Candle build did not pass the three fresh same-engine repeatability test"
        )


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
    if not records:
        raise CargoFailure("generic-only Candle control produced no compiler witness")
    compilation_count = sum(record.get("kind") == "compilation" for record in records)
    if compilation_count == 0:
        raise CargoFailure("generic-only Candle control produced no witnessed compilations")
    if any(record.get("verdict") != "accepted" for record in records):
        raise CargoFailure("generic-only Candle control has rejected compiler arguments")


def build_report_entry(
    request: BuildRequest,
    result: CargoResult,
    records: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Build the canonical summary for one fixed Cargo request without raw output."""

    entry: dict[str, object] = {
        "compilation_count": sum(record.get("kind") == "compilation" for record in records),
        "policy": request.policy,
        "request": request.name,
        "witness_digest": digest_bytes(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        ),
    }
    if request.policy == POLICY_CANDLE:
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
            "status": "observed"
            if result.status != 0
            and GENERIC_CONTROL_EXPECTED_CRATE in diagnostics
            and GENERIC_CONTROL_EXPECTED_DIAGNOSTIC in diagnostics
            else "absent",
        }
    return entry


def write_report(path: Path, report: Mapping[str, object]) -> None:
    """Persist transient sorted JSON outside the repository."""

    path.write_text(json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def fma_probe_arguments(lane_policy: str, checkout: Path) -> tuple[str, ...]:
    """Return the fixed probe compile argv for one reviewed lane policy."""

    if lane_policy == POLICY_CANDLE:
        codegen = ("-C", "target-cpu=generic", "-C", "target-feature=+fp16")
        target = ("--target", CANDLE_TARGET)
    elif lane_policy == POLICY_REFERENCE:
        codegen = ("-C", "target-cpu=generic")
        target = ()
    else:
        raise ControlledBuildError("probe compile requires a reviewed lane policy")
    return (
        "--crate-name",
        FMA_PROBE_CRATE_NAME,
        "--crate-type=lib",
        "--edition=2021",
        *target,
        "-C",
        "opt-level=2",
        "-C",
        "debug-assertions=off",
        *codegen,
        "--emit=asm",
        "-o",
        "-",
        str(checkout / "tools/w1_1b_probe_sources/fma_contraction_v0.rs"),
    )


def split_fma_probe_sections(assembly: str) -> dict[str, str]:
    """Split rustc asm text into per-symbol sections keyed by class label."""

    prefix = f"{FMA_PROBE_CRATE_NAME}_probe_"
    sections: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []
    for line in assembly.splitlines():
        stripped = line.strip()
        if stripped.startswith(".globl\t") or stripped.startswith(".global\t"):
            symbol = stripped.split("\t", 1)[1].strip()
            name = symbol[1:] if symbol.startswith("_") else symbol
            if name.startswith(prefix):
                if current is not None:
                    sections[current] = "\n".join(lines)
                current = name.removeprefix(prefix)
                lines = []
                continue
        if current is not None:
            lines.append(line)
    if current is not None:
        sections[current] = "\n".join(lines)
    return sections


def classify_fma_probe_asm(assembly: str) -> dict[str, str]:
    """Classify each fixed expression class from pinned-toolchain assembly text."""

    sections = split_fma_probe_sections(assembly)
    classification: dict[str, str] = {}
    for class_name in FMA_PROBE_CLASSES:
        body = sections.get(class_name)
        if body is None:
            raise CargoFailure("FMA probe assembly is missing a fixed expression class")
        mnemonics = {
            word.strip(",").lower()
            for line in body.splitlines()
            for word in line.split()
            if word.strip(",").lower() in FMA_PROBE_CONTRACTED_MNEMONICS
        }
        classification[class_name] = "contracted" if mnemonics else "not_contracted"
    return classification


def run_fma_probes(rustc: str, checkout: Path, evidence_directory: Path) -> list[dict[str, object]]:
    """Compile the fixed expression set under each witnessed lane and digest it."""

    entries: list[dict[str, object]] = []
    for lane_name, lane_policy in FMA_PROBE_LANES:
        request = f"fma-probe-{lane_name}"
        witness_dir = evidence_directory / request / "witness"
        witness_dir.mkdir(parents=True, exist_ok=True)
        environment = tool_query_environment()
        environment.update(
            {
                "RUSTC_WRAPPER": str(SCRIPT),
                "RUSTC_WORKSPACE_WRAPPER": str(SCRIPT),
                WITNESS_MARKER: "1",
                WITNESS_DIRECTORY: str(witness_dir),
                WITNESS_REQUEST: request,
                WITNESS_RUSTC: rustc,
                WITNESS_POLICY: lane_policy,
            }
        )
        arguments = [rustc, *fma_probe_arguments(lane_policy, checkout)]
        try:
            completed = subprocess.run(
                [str(SCRIPT), *arguments],
                check=False,
                cwd=checkout,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as error:
            raise CargoFailure(
                f"could not execute the {lane_name} FMA probe: {error.strerror}"
            ) from error
        if completed.returncode != 0:
            raise CargoFailure(f"fixed {lane_name} FMA probe failed with exit status {completed.returncode}")
        records = read_request_records(witness_dir, request)
        if not records or any(record.get("verdict") != "accepted" for record in records):
            raise CargoFailure(f"fixed {lane_name} FMA probe lacks accepted witness evidence")
        assembly = completed.stdout.decode("utf-8", errors="strict")
        classification = classify_fma_probe_asm(assembly)
        entries.append(
            {
                "lane": lane_name,
                "protocol": FMA_PROBE_PROTOCOL,
                "classification": classification,
                "witness_digest": digest_bytes(
                    json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
                ),
            }
        )
    return entries


def fast_math_probe_arguments(lane_policy: str, checkout: Path) -> tuple[str, ...]:
    """Return the fixed LLVM-IR probe argv for one reviewed lane policy."""

    if lane_policy == POLICY_CANDLE:
        codegen = ("-C", "target-cpu=generic", "-C", "target-feature=+fp16")
        target = ("--target", CANDLE_TARGET)
    elif lane_policy == POLICY_REFERENCE:
        codegen = ("-C", "target-cpu=generic")
        target = ()
    else:
        raise ControlledBuildError("probe compile requires a reviewed lane policy")
    return (
        "--crate-name",
        FMA_PROBE_CRATE_NAME,
        "--crate-type=lib",
        "--edition=2021",
        *target,
        "-C",
        "opt-level=2",
        "-C",
        "debug-assertions=off",
        *codegen,
        "--emit=llvm-ir",
        "-o",
        "-",
        str(checkout / "tools/w1_1b_probe_sources/fma_contraction_v0.rs"),
    )


def classify_fast_math_ir(ir: str) -> dict[str, str]:
    """Assert the absence of fast-math reassociation attributes in pinned IR."""

    forbidden = {
        token
        for token in FAST_MATH_FORBIDDEN_TOKENS
        if any(
            f' float {token}' in line
            or f'<{token}' in line
            or f' {token} ' in line
            or f'"{token}"' in line
            for line in ir.splitlines()
        )
    }
    return {
        FAST_MATH_PROBE_ARTIFACT: "present" if forbidden else "absent"
    }


def run_fast_math_probes(rustc: str, checkout: Path, evidence_directory: Path) -> list[dict[str, object]]:
    """Compile the reviewed artifact under each witnessed lane and assert absence."""

    entries: list[dict[str, object]] = []
    for lane_name, lane_policy in FMA_PROBE_LANES:
        request = f"fast-math-probe-{lane_name}"
        witness_dir = evidence_directory / request / "witness"
        witness_dir.mkdir(parents=True, exist_ok=True)
        environment = tool_query_environment()
        environment.update(
            {
                "RUSTC_WRAPPER": str(SCRIPT),
                "RUSTC_WORKSPACE_WRAPPER": str(SCRIPT),
                WITNESS_MARKER: "1",
                WITNESS_DIRECTORY: str(witness_dir),
                WITNESS_REQUEST: request,
                WITNESS_RUSTC: rustc,
                WITNESS_POLICY: lane_policy,
            }
        )
        arguments = [rustc, *fast_math_probe_arguments(lane_policy, checkout)]
        try:
            completed = subprocess.run(
                [str(SCRIPT), *arguments],
                check=False,
                cwd=checkout,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as error:
            raise CargoFailure(
                f"could not execute the {lane_name} fast-math probe: {error.strerror}"
            ) from error
        if completed.returncode != 0:
            raise CargoFailure(f"fixed {lane_name} fast-math probe failed with exit status {completed.returncode}")
        records = read_request_records(witness_dir, request)
        if not records or any(record.get("verdict") != "accepted" for record in records):
            raise CargoFailure(f"fixed {lane_name} fast-math probe lacks accepted witness evidence")
        ir = completed.stdout.decode("utf-8", errors="strict")
        assertion = classify_fast_math_ir(ir)
        entries.append(
            {
                "lane": lane_name,
                "protocol": FAST_MATH_PROBE_PROTOCOL,
                "artifact": FAST_MATH_PROBE_ARTIFACT,
                "assertion": assertion[FAST_MATH_PROBE_ARTIFACT],
                "witness_digest": digest_bytes(
                    json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
                ),
            }
        )
    return entries


def run_capability_probes(checkout: Path) -> list[dict[str, object]]:
    """Record the stable OS capability surface and digest it per backend."""

    sysctl_tool = resolve_system_command("sysctl")
    readings: dict[str, str] = {}
    for key in CAPABILITY_KEYS:
        try:
            value = run_capture(
                [sysctl_tool.path, "-n", key], cwd=checkout, environment=tool_query_environment()
            )
        except ToolError:
            value = ""
        readings[key] = "present" if value.strip() == "1" else "not_present"
    entries: list[dict[str, object]] = []
    for lane_name, backend_label in CAPABILITY_BACKENDS:
        record = {
            "backend": backend_label,
            "capabilities": dict(readings),
            "protocol": CAPABILITY_PROBE_PROTOCOL,
        }
        entries.append(
            {
                "lane": lane_name,
                **record,
                "vector_digest": digest_bytes(
                    json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
                ),
            }
        )
    return entries


def platform_posture() -> dict[str, str]:
    """Return advisory platform posture: SIP status, boot mode, OS build.

    Recorded per the shared-cache identity successor so evidence consumers
    can detect Permissive-Security boots; these values never participate in
    any matched digest.
    """

    sip = run_capture(
        ["/usr/bin/csrutil", "status"], cwd=ROOT, environment=tool_query_environment()
    ).strip()
    boot_mode = run_capture(
        ["/usr/bin/bputil", "-d"], cwd=ROOT, environment=tool_query_environment()
    )
    build = run_capture(
        ["/usr/bin/sw_vers", "-buildVersion"],
        cwd=ROOT,
        environment=tool_query_environment(),
    ).strip()
    os_version = run_capture(
        ["/usr/bin/sw_vers", "-productVersion"],
        cwd=ROOT,
        environment=tool_query_environment(),
    ).strip()
    secure_mode = "unknown"
    for line in boot_mode.splitlines():
        if "Security Mode" in line or "Boot Security" in line:
            secure_mode = line.split(":", 1)[-1].strip()
            break
    return {
        "sip_status": sip,
        "secure_boot_mode": secure_mode,
        "os_build": build,
        "os_version": os_version,
    }


def resolve_candle_bin_closure(
    cargo: str,
    rustc: str,
    rustdoc: str,
    checkout: Path,
    inherited: Mapping[str, str],
    report_directory: Path,
) -> dict[str, object]:
    """Resolve the built Candle bin target's closure through the reviewed resolver.

    The reviewed resolver binary is itself built from the archived source
    under the pinned toolchain, then run against the bin target produced by
    the witnessed candle-bin-closure request. Only opaque digests, kinds, and
    statuses are retained; no path is recorded.
    """

    stage = "candle-closure-resolver-build"
    resolver_request = BuildRequest(
        "closure-resolver",
        (
            "build",
            "--locked",
            "--package",
            "inferspec-closure",
            "--bin",
            "inferspec-closure",
        ),
        POLICY_REFERENCE,
    )
    cargo_home = report_directory / resolver_request.name / "cargo-home"
    target_dir = report_directory / resolver_request.name / "target"
    witness_dir = report_directory / resolver_request.name / "witness"
    environment = controlled_environment(
        inherited,
        cargo_home=cargo_home,
        target_dir=target_dir,
        witness_dir=witness_dir,
        request=resolver_request,
        rustc=rustc,
        rustdoc=rustdoc,
    )
    result = run_cargo(cargo, checkout, resolver_request, environment)
    records = read_request_records(witness_dir, resolver_request.name)
    require_witnessed_success(resolver_request, result, records)
    resolver_binary = (
        target_dir / "debug" / "inferspec-closure"
    )
    if not resolver_binary.is_file():
        raise CargoFailure("reviewed closure resolver binary is absent after its build")

    subject = (
        report_directory
        / CANDLE_BIN_CLOSURE.name
        / "target"
        / CANDLE_TARGET
        / "debug"
        / "inferspec-candle-adapter"
    )
    if not subject.is_file():
        raise CargoFailure("candle bin-closure build did not produce the attested bin target")

    try:
        completed = subprocess.run(
            [str(resolver_binary), str(subject)],
            check=False,
            cwd=checkout,
            env=tool_query_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as error:
        raise CargoFailure(f"could not execute the reviewed resolver: {error.strerror}") from error
    if completed.returncode != 0:
        raise CargoFailure(
            f"reviewed closure resolution failed with exit status {completed.returncode}"
        )
    try:
        resolved = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise CargoFailure(f"resolver emitted non-JSON evidence: {error}") from error
    if resolved.get("error") is not None:
        raise CargoFailure("reviewed closure resolution reported an error")
    components = resolved.get("components")
    if not isinstance(components, list) or not components:
        raise CargoFailure("resolver emitted no closure components")
    return {
        "format": resolved["format"],
        "components_digest": digest_bytes(
            json.dumps(components, sort_keys=True, separators=(",", ":")).encode()
        ),
        "component_count": len(components),
        "components": components,
        "resolver_witness_digest": digest_bytes(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def run_controlled_build() -> Path:
    """Collect a fresh local record for the fixed reference and Candle candidates."""

    inherited = dict(os.environ)
    report_directory = Path(tempfile.mkdtemp(prefix="inferspec-w1.1b-controlled-build-"))
    report_path = report_directory / "report.json"
    report: dict[str, object] = {
        "builds": [],
        "non_authority": [
            "not_an_execution_authority",
            "not_a_replay_result",
            "not_a_comparison_verdict",
        ],
        "required_unavailable": ["native_runtime_loader_closure", "fma_contraction", "fast_math"],
        "schema": SCHEMA,
        "version": VERSION,
    }
    stage = "admission"
    try:
        require_clean_admission(inherited)
        git_tool = resolve_system_command("git")
        cargo_tool, rustup_tool = resolve_rust_tool("cargo")
        rustc_tool, rustup_again = resolve_rust_tool("rustc")
        if rustup_tool != rustup_again:
            raise ToolError("rustup identity changed while resolving controlled Rust tools")
        rustdoc_tool, rustup_once_more = resolve_rust_tool("rustdoc")
        if rustup_once_more != rustup_tool:
            raise ToolError("rustup identity changed while resolving controlled Rust tools")
        git = git_tool.path
        cargo = cargo_tool.path
        rustc = rustc_tool.path
        report["tool_identities"] = {
            "cargo": cargo_tool.identity,
            "git": git_tool.identity,
            "rustdoc": rustdoc_tool.identity,
            "rustc": rustc_tool.identity,
            "rustup": rustup_tool.identity,
        }
        tool_environment = tool_query_environment()
        stage = "source-cleanliness"
        revision = require_clean_source(git, tool_environment)
        report["source_revision_sha256"] = digest_bytes(revision.encode())
        report["submodule_inventory_sha256"] = require_clean_submodules(git, tool_environment)
        stage = "archive"
        checkout = extract_archive(git, revision, report_directory, tool_environment)
        # Fresh local observations bound by the accepted source/compiler
        # probes successor: the exact archived tree and the pinned compiler's
        # canonical version+host identity.
        report["source_tree_identity"] = source_tree_identity(
            report_directory / "source.tar"
        )
        rustc_version_output = run_capture(
            [rustc, "-Vv"], cwd=checkout, environment=tool_environment
        )
        report["rust_compiler_identity"] = rust_compiler_identity(rustc_version_output)
        candle_context = require_candle_preconditions(rustc, tool_environment, checkout)
        report["candle_context"] = candle_context
        for request in (*REQUESTS, CANDLE_GENERIC_CONTROL, CANDLE_BIN_CLOSURE):
            stage = f"cargo-{request.name}"
            cargo_home = report_directory / request.name / "cargo-home"
            target_dir = report_directory / request.name / "target"
            witness_dir = report_directory / request.name / "witness"
            environment = controlled_environment(
                inherited,
                cargo_home=cargo_home,
                target_dir=target_dir,
                witness_dir=witness_dir,
                request=request,
                rustc=rustc,
                rustdoc=rustdoc_tool.path,
            )
            result = run_cargo(cargo, checkout, request, environment)
            records = read_request_records(witness_dir, request.name)
            if request.policy == POLICY_CANDLE_GENERIC_CONTROL:
                require_generic_candle_control(result, records)
            else:
                require_witnessed_success(request, result, records)
            if request.policy == POLICY_CANDLE:
                require_candle_repeatability(result)
            builds = report["builds"]
            if not isinstance(builds, list):
                raise CargoFailure("collector report build inventory is invalid")
            builds.append(build_report_entry(request, result, records))
        stage = "fma-probe"
        report["fma_contraction_probes"] = run_fma_probes(
            rustc, checkout, report_directory / "fma-probe-evidence"
        )
        stage = "fast-math-probe"
        report["fast_math_probes"] = run_fast_math_probes(
            rustc, checkout, report_directory / "fast-math-probe-evidence"
        )
        stage = "capability-probe"
        report["capability_vectors"] = run_capability_probes(checkout)
        stage = "candle-closure"
        report["candle_bin_closure"] = resolve_candle_bin_closure(
            cargo,
            rustc,
            rustdoc_tool.path,
            checkout,
            inherited,
            report_directory,
        )
        stage = "platform-posture"
        report["platform_posture"] = platform_posture()
        report["outcome"] = "evidence-collected"
    except ControlledBuildError as error:
        report["failure_stage"] = stage
        report["outcome"] = "unavailable"
        report["reason"] = str(error)
        write_report(report_path, report)
        raise
    write_report(report_path, report)
    return report_path


def main(arguments: Sequence[str]) -> int:
    """Run private witness mode or the no-argument controlled collector."""

    if arguments and os.environ.get(WITNESS_MARKER) == "1":
        return run_witness(arguments, os.environ)
    if arguments:
        print("w1.1b-controlled-build: no public arguments are accepted", file=sys.stderr)
        return 2
    if os.environ.get(WITNESS_MARKER) is not None:
        print("w1.1b-controlled-build: collector cannot inherit witness control", file=sys.stderr)
        return 2
    try:
        report = run_controlled_build()
    except AdmissionError as error:
        print(f"w1.1b-controlled-build: admission-rejected: {error.name}", file=sys.stderr)
        return 2
    except ControlledBuildError as error:
        print(f"w1.1b-controlled-build: evidence-unavailable: {error}", file=sys.stderr)
        return 1
    print(f"W1_1B_CONTROLLED_BUILD_EVIDENCE={report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
