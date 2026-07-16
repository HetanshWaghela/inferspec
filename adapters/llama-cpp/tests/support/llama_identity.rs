use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use inferspec_llama_cpp_adapter::{
    INSTRUMENTED_ADAPTER_ID, INSTRUMENTED_EVALUATOR_ID, STOCK_ADAPTER_ID, STOCK_EVALUATOR_ID,
    graph_signature_evidence, native_build_evidence,
};
use inferspec_schema::{BlobDigest, canonical_json};
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub(super) enum ExecutionModeIdentity {
    Stock,
    Instrumented,
}

#[derive(Clone, Serialize)]
struct EnvironmentIdentity {
    schema: String,
    version: u32,
    operating_system: String,
    operating_system_version: String,
    architecture: String,
    cpu_model: String,
    cpu_features: String,
    cpu_thread_count: String,
    inherited_environment: String,
    loader_environment: String,
}

#[derive(Clone, Serialize)]
struct DispatchIdentity {
    schema: String,
    version: u32,
    mode: String,
    adapter_id: String,
    evaluator_id: String,
    llama_tag: String,
    llama_commit: String,
    llama_tree: String,
    source_manifest_sha256: String,
    license_sha256: String,
    source_policy: String,
    source_patch_sha256: String,
    effective_ggml_c_sha256: String,
    effective_source_changed_files: String,
    cmake_version: String,
    cmake_generator: String,
    ninja_version: String,
    native_configuration: String,
    native_target: String,
    native_cache_digest: String,
    compile_commands_digest: String,
    compiled_source_manifest_sha256: String,
    upstream_compiler_manifest: String,
    upstream_archive_manifest_sha256: String,
    bridge_source_manifest_sha256: String,
    bridge_archive_manifest_sha256: String,
    bridge_compiler_manifest: String,
    explicit_system_link_libraries: String,
    bridge_flags_sha256: String,
    rust_compiler: String,
    rust_target: String,
    rust_cfg_digest: String,
    effective_rustflags: String,
    cargo_profile: String,
    cargo_features: String,
    lockfile_digest: String,
    feature_graph_digest: String,
    adapter_source_digest: String,
    adapter_binary_digest: String,
    graph_signature_digests: String,
    backend: String,
    weights_dtype: String,
    kv_dtype: String,
    thread_controls: String,
    runtime_controls: String,
    artifact_trust: String,
}

pub(super) struct IdentityEvidence {
    pub(super) environment_json: Vec<u8>,
    pub(super) dispatch_json: Vec<u8>,
    pub(super) environment: BlobDigest,
    pub(super) dispatch: BlobDigest,
}

pub(super) fn actual_identity_evidence(mode: ExecutionModeIdentity) -> &'static IdentityEvidence {
    static STOCK: OnceLock<IdentityEvidence> = OnceLock::new();
    static INSTRUMENTED: OnceLock<IdentityEvidence> = OnceLock::new();
    match mode {
        ExecutionModeIdentity::Stock => STOCK.get_or_init(|| build_identity(mode)),
        ExecutionModeIdentity::Instrumented => INSTRUMENTED.get_or_init(|| build_identity(mode)),
    }
}

fn build_identity(mode: ExecutionModeIdentity) -> IdentityEvidence {
    let environment = EnvironmentIdentity {
        schema: "inferspec.llama-cpp-execution-environment".to_owned(),
        version: 0,
        operating_system: std::env::consts::OS.to_owned(),
        operating_system_version: operating_system_version(),
        architecture: std::env::consts::ARCH.to_owned(),
        cpu_model: cpu_model(),
        cpu_features: cpu_features(),
        cpu_thread_count: "1".to_owned(),
        inherited_environment: "cleared-by-inferspec-runner".to_owned(),
        loader_environment: "GGML_BACKEND_PATH-and-platform-loader-variables-absent".to_owned(),
    };
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let rust_compiler = command_output(&rustc, &["-Vv"]);
    let rust_target = rust_compiler
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("rustc -Vv reports a host target")
        .to_owned();
    let rust_cfg = command_output(&rustc, &["--print", "cfg"]);
    let feature_graph = cargo_feature_graph();
    let native = native_build_evidence();
    let (mode_name, adapter_id, evaluator_id, executable, graph_signatures) = match mode {
        ExecutionModeIdentity::Stock => (
            "uninstrumented",
            STOCK_ADAPTER_ID,
            STOCK_EVALUATOR_ID,
            PathBuf::from(env!("CARGO_BIN_EXE_inferspec-llama-cpp-stock")),
            "none".to_owned(),
        ),
        ExecutionModeIdentity::Instrumented => (
            "instrumented",
            INSTRUMENTED_ADAPTER_ID,
            INSTRUMENTED_EVALUATOR_ID,
            PathBuf::from(env!("CARGO_BIN_EXE_inferspec-llama-cpp-instrumented")),
            format!(
                "prefill={};decode={}",
                graph_signature_evidence().prefill().join(","),
                graph_signature_evidence().decode()
            ),
        ),
    };
    let executable_bytes = fs::read(&executable).expect("adapter binary is readable");
    let dispatch = DispatchIdentity {
        schema: "inferspec.llama-cpp-dispatch".to_owned(),
        version: 2,
        mode: mode_name.to_owned(),
        adapter_id: adapter_id.to_owned(),
        evaluator_id: evaluator_id.to_owned(),
        llama_tag: "b9986".to_owned(),
        llama_commit: native.source_commit().to_owned(),
        llama_tree: native.source_tree().to_owned(),
        source_manifest_sha256: native.source_manifest_sha256().to_owned(),
        license_sha256: native.license_sha256().to_owned(),
        source_policy: native.source_policy().to_owned(),
        source_patch_sha256: native.source_patch_sha256().to_owned(),
        effective_ggml_c_sha256: native.effective_ggml_c_sha256().to_owned(),
        effective_source_changed_files: native.effective_source_changed_files().to_owned(),
        cmake_version: native.cmake_version().to_owned(),
        cmake_generator: native.generator().to_owned(),
        ninja_version: native.ninja_version().to_owned(),
        native_configuration: native.configuration().to_owned(),
        native_target: native.target().to_owned(),
        native_cache_digest: native.cache_digest().to_owned(),
        compile_commands_digest: native.compile_commands_digest().to_owned(),
        compiled_source_manifest_sha256: native.compiled_source_manifest_sha256().to_owned(),
        upstream_compiler_manifest: native.compiler_manifest().to_owned(),
        upstream_archive_manifest_sha256: native.archive_manifest_sha256().to_owned(),
        bridge_source_manifest_sha256: native.bridge_source_manifest_sha256().to_owned(),
        bridge_archive_manifest_sha256: native.bridge_archive_manifest_sha256().to_owned(),
        bridge_compiler_manifest: native.bridge_compiler_manifest().to_owned(),
        explicit_system_link_libraries: native.system_link_libraries().to_owned(),
        bridge_flags_sha256: native.bridge_flags_sha256().to_owned(),
        rust_compiler,
        rust_target,
        rust_cfg_digest: BlobDigest::digest(rust_cfg.as_bytes()).to_string(),
        effective_rustflags: effective_rustflags(),
        cargo_profile: profile_from_executable(&executable).to_owned(),
        cargo_features: "all-features".to_owned(),
        lockfile_digest: BlobDigest::digest(include_bytes!("../../Cargo.lock")).to_string(),
        feature_graph_digest: BlobDigest::digest(feature_graph.as_bytes()).to_string(),
        adapter_source_digest: adapter_source_digest().to_string(),
        adapter_binary_digest: BlobDigest::digest(&executable_bytes).to_string(),
        graph_signature_digests: graph_signatures,
        backend: "single-registered-cpu-device;gpu-offload=false;rpc=false".to_owned(),
        weights_dtype: "f32".to_owned(),
        kv_dtype: "f32".to_owned(),
        thread_controls: "runner-cpu-thread-count=1;llama-threads=1;llama-batch-threads=1".to_owned(),
        runtime_controls: "context-requested=4;context-effective=256;batch=prompt;microbatch=prompt;sequences=1;flash=false;offload=false;mmap=false;repack=false".to_owned(),
        artifact_trust: "canonical-fixture;inferspec-generated-verified-gguf;retained-file-handle"
            .to_owned(),
    };
    let environment_json = identity_bytes(&environment);
    let dispatch_json = identity_bytes(&dispatch);
    IdentityEvidence {
        environment: BlobDigest::digest(&environment_json),
        dispatch: BlobDigest::digest(&dispatch_json),
        environment_json,
        dispatch_json,
    }
}

fn identity_bytes(identity: &impl Serialize) -> Vec<u8> {
    canonical_json::to_vec(identity).expect("identity record is canonical")
}

fn adapter_source_digest() -> BlobDigest {
    let mut source = Vec::new();
    for bytes in [
        include_bytes!("../../Cargo.toml").as_slice(),
        include_bytes!("../../Cargo.lock").as_slice(),
        include_bytes!("../../build.rs").as_slice(),
        include_bytes!("../../build_path.rs").as_slice(),
        include_bytes!("../../patches/ggml-graph-size-defined-arithmetic.patch").as_slice(),
        include_bytes!("../../native/inferspec_llama_bridge.h").as_slice(),
        include_bytes!("../../native/inferspec_llama_bridge.cpp").as_slice(),
        include_bytes!("../../src/gguf.rs").as_slice(),
        include_bytes!("../../src/lib.rs").as_slice(),
        include_bytes!("../../src/native.rs").as_slice(),
        include_bytes!("../../src/native_build.rs").as_slice(),
        include_bytes!("../../src/server.rs").as_slice(),
        include_bytes!("../../src/bin/inferspec-llama-cpp-stock.rs").as_slice(),
        include_bytes!("../../src/bin/inferspec-llama-cpp-instrumented.rs").as_slice(),
    ] {
        source.extend_from_slice(bytes);
    }
    BlobDigest::digest(&source)
}

fn cargo_feature_graph() -> String {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(manifest_dir)
        .args([
            "tree",
            "--manifest-path",
            "Cargo.toml",
            "--all-features",
            "--locked",
            "-e",
            "features",
            "--format",
            "{p} {f}",
            "--prefix",
            "none",
        ])
        .output()
        .expect("cargo tree launches for identity evidence");
    assert!(
        output.status.success(),
        "cargo tree produces identity evidence"
    );
    let normalized = String::from_utf8(output.stdout)
        .expect("cargo tree output is UTF-8")
        .replace('\\', "/");
    let repository = PathBuf::from(manifest_dir)
        .parent()
        .and_then(Path::parent)
        .expect("adapter workspace is nested under adapters")
        .to_string_lossy()
        .replace('\\', "/");
    normalized.replace(&repository, "<repository>")
}

fn command_output(program: &std::ffi::OsStr, arguments: &[&str]) -> String {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .expect("identity command launches");
    assert!(output.status.success(), "identity command succeeds");
    String::from_utf8(output.stdout).expect("identity command output is UTF-8")
}

fn optional_command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn profile_from_executable(path: &Path) -> &'static str {
    if path
        .components()
        .any(|component| component.as_os_str() == "release")
    {
        "release"
    } else {
        "test"
    }
}

fn effective_rustflags() -> String {
    format!(
        "runtime_rustflags={:?};runtime_encoded={:?};compile_rustflags={:?};compile_encoded={:?}",
        std::env::var_os("RUSTFLAGS"),
        std::env::var_os("CARGO_ENCODED_RUSTFLAGS"),
        option_env!("RUSTFLAGS"),
        option_env!("CARGO_ENCODED_RUSTFLAGS")
    )
}

#[cfg(target_os = "macos")]
fn operating_system_version() -> String {
    let product = optional_command_output("sw_vers", &["-productVersion"])
        .expect("sw_vers reports the macOS product version");
    let build = optional_command_output("sw_vers", &["-buildVersion"])
        .expect("sw_vers reports the macOS build version");
    format!("macOS {product} build {build}")
}

#[cfg(target_os = "linux")]
fn operating_system_version() -> String {
    let release = fs::read_to_string("/etc/os-release").unwrap_or_default();
    let mut selected = release
        .lines()
        .filter(|line| {
            line.starts_with("PRETTY_NAME=")
                || line.starts_with("VERSION_ID=")
                || line.starts_with("BUILD_ID=")
        })
        .collect::<Vec<_>>();
    selected.sort_unstable();
    let kernel = optional_command_output("uname", &["-srvm"]).unwrap_or_default();
    format!("{};kernel={kernel}", selected.join(";"))
}

#[cfg(windows)]
fn operating_system_version() -> String {
    optional_command_output(
        "powershell.exe",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_OperatingSystem | ForEach-Object { \"$($_.Caption)|$($_.Version)|$($_.BuildNumber)\" }",
        ],
    )
    .expect("Windows CIM reports the operating-system build")
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn operating_system_version() -> String {
    optional_command_output("uname", &["-srvm"]).unwrap_or_else(|| "unknown".to_owned())
}

#[cfg(target_os = "macos")]
fn cpu_model() -> String {
    optional_command_output("sysctl", &["-n", "machdep.cpu.brand_string"])
        .or_else(|| optional_command_output("sysctl", &["-n", "hw.model"]))
        .expect("sysctl reports the CPU or hardware model")
}

#[cfg(target_os = "linux")]
fn cpu_model() -> String {
    let cpuinfo = fs::read_to_string("/proc/cpuinfo").expect("Linux exposes /proc/cpuinfo");
    let selected = [
        "vendor_id",
        "model name",
        "Hardware",
        "CPU implementer",
        "CPU part",
    ]
    .into_iter()
    .filter_map(|key| cpuinfo.lines().find(|line| line.starts_with(key)))
    .map(str::trim)
    .collect::<Vec<_>>();
    assert!(
        !selected.is_empty(),
        "Linux CPU identity fields are present"
    );
    selected.join(";")
}

#[cfg(windows)]
fn cpu_model() -> String {
    optional_command_output(
        "powershell.exe",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_Processor | ForEach-Object { \"$($_.Manufacturer)|$($_.Name)|$($_.ProcessorId)\" }",
        ],
    )
    .expect("Windows CIM reports the CPU model")
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn cpu_model() -> String {
    std::env::consts::ARCH.to_owned()
}

#[cfg(target_arch = "aarch64")]
fn cpu_features() -> String {
    format!(
        "neon={};fp16={}",
        std::arch::is_aarch64_feature_detected!("neon"),
        std::arch::is_aarch64_feature_detected!("fp16")
    )
}

#[cfg(target_arch = "x86_64")]
fn cpu_features() -> String {
    format!(
        "sse2={};avx={};avx2={};fma={}",
        std::arch::is_x86_feature_detected!("sse2"),
        std::arch::is_x86_feature_detected!("avx"),
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma")
    )
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn cpu_features() -> String {
    std::env::consts::ARCH.to_owned()
}
