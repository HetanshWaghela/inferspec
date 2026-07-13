use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use inferspec_schema::{BlobDigest, canonical_json};
use serde::Serialize;

use super::{DispatchIdentity, EnvironmentIdentity, IdentityEvidence, THREAD_COUNT};

pub(super) fn actual_identity_evidence() -> &'static IdentityEvidence {
    static IDENTITY: OnceLock<IdentityEvidence> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        let environment = EnvironmentIdentity {
            schema: "inferspec.candle-execution-environment".to_owned(),
            version: 0,
            operating_system: std::env::consts::OS.to_owned(),
            operating_system_version: operating_system_version(),
            architecture: std::env::consts::ARCH.to_owned(),
            cpu_model: cpu_model(),
            cpu_features: cpu_features(),
            rayon_num_threads: THREAD_COUNT.to_string(),
            candle_num_threads: THREAD_COUNT.to_string(),
            inherited_environment: "cleared".to_owned(),
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let compiler = command_output(&rustc, &["-Vv"]);
        let target_triple = compiler
            .lines()
            .find_map(|line| line.strip_prefix("host: "))
            .expect("rustc -Vv reports a host target")
            .to_owned();
        let feature_graph = cargo_feature_graph();
        let executable = fs::read(env!("CARGO_BIN_EXE_inferspec-candle-adapter"))
            .expect("the built adapter binary is readable");
        let dispatch = DispatchIdentity {
            schema: "inferspec.candle-stock-dispatch".to_owned(),
            version: 0,
            candle_versions: "candle-core=0.11.0;candle-nn=0.11.0;candle-transformers=0.11.0"
                .to_owned(),
            candle_source_commit: "31f35b147389700ed2a178ee66a91c3cc25cc80d".to_owned(),
            stock_model_path: "candle_transformers::models::llama::Llama".to_owned(),
            backend: "cpu".to_owned(),
            weight_dtype: "f32".to_owned(),
            kv_dtype: "f32".to_owned(),
            accelerator_features: "none".to_owned(),
            compiler,
            target_triple,
            effective_rustflags: effective_rustflags(),
            rustc_cfg: command_output(&rustc, &["--print", "cfg"]),
            cargo_profile: "test".to_owned(),
            cargo_features: "all-features".to_owned(),
            lockfile_digest: BlobDigest::digest(include_bytes!("../../Cargo.lock")).to_string(),
            feature_graph_digest: BlobDigest::digest(feature_graph.as_bytes()).to_string(),
            adapter_source_digest: adapter_source_digest().to_string(),
            adapter_binary_digest: BlobDigest::digest(&executable).to_string(),
            artifact_trust: "trusted-canonical-fixture".to_owned(),
        };
        let environment_json = identity_bytes(&environment);
        let dispatch_json = identity_bytes(&dispatch);
        IdentityEvidence {
            environment: BlobDigest::digest(&environment_json),
            dispatch: BlobDigest::digest(&dispatch_json),
            environment_json,
            dispatch_json,
        }
    })
}

pub(super) fn identity_digest(identity: &impl Serialize) -> BlobDigest {
    BlobDigest::digest(&identity_bytes(identity))
}

fn identity_bytes(identity: &impl Serialize) -> Vec<u8> {
    canonical_json::to_vec(identity).expect("identity record is canonical")
}

fn adapter_source_digest() -> BlobDigest {
    let mut source = Vec::new();
    for bytes in [
        include_bytes!("../../Cargo.toml").as_slice(),
        include_bytes!("../../src/engine.rs").as_slice(),
        include_bytes!("../../src/lib.rs").as_slice(),
        include_bytes!("../../src/main.rs").as_slice(),
        include_bytes!("../../src/server.rs").as_slice(),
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
        .and_then(std::path::Path::parent)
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
            "Get-CimInstance Win32_OperatingSystem | ForEach-Object { \
             \"$($_.Caption)|$($_.Version)|$($_.BuildNumber)\" }",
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
    let mut selected = Vec::new();
    for key in [
        "vendor_id",
        "model name",
        "Hardware",
        "CPU implementer",
        "CPU part",
    ] {
        if let Some(line) = cpuinfo.lines().find(|line| line.starts_with(key)) {
            selected.push(line.trim().to_owned());
        }
    }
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
            "Get-CimInstance Win32_Processor | ForEach-Object { \
             \"$($_.Manufacturer)|$($_.Name)|$($_.ProcessorId)\" }",
        ],
    )
    .expect("Windows CIM reports the CPU model")
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn cpu_model() -> String {
    std::env::consts::ARCH.to_owned()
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

pub(super) fn synthetic_environment_identity() -> EnvironmentIdentity {
    EnvironmentIdentity {
        schema: "environment".to_owned(),
        version: 0,
        operating_system: "os".to_owned(),
        operating_system_version: "os-version".to_owned(),
        architecture: "arch".to_owned(),
        cpu_model: "cpu-model".to_owned(),
        cpu_features: "features".to_owned(),
        rayon_num_threads: "1".to_owned(),
        candle_num_threads: "1".to_owned(),
        inherited_environment: "cleared".to_owned(),
    }
}

pub(super) fn synthetic_dispatch_identity() -> DispatchIdentity {
    DispatchIdentity {
        schema: "dispatch".to_owned(),
        version: 0,
        candle_versions: "versions".to_owned(),
        candle_source_commit: "commit".to_owned(),
        stock_model_path: "path".to_owned(),
        backend: "cpu".to_owned(),
        weight_dtype: "f32".to_owned(),
        kv_dtype: "f32".to_owned(),
        accelerator_features: "none".to_owned(),
        compiler: "compiler".to_owned(),
        target_triple: "target".to_owned(),
        effective_rustflags: String::new(),
        rustc_cfg: "cfg".to_owned(),
        cargo_profile: "test".to_owned(),
        cargo_features: "all-features".to_owned(),
        lockfile_digest: "lock".to_owned(),
        feature_graph_digest: "graph".to_owned(),
        adapter_source_digest: "source".to_owned(),
        adapter_binary_digest: "binary".to_owned(),
        artifact_trust: "trusted".to_owned(),
    }
}
