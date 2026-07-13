//! Repository maintenance entry point.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};

use sha2::{Digest, Sha256};

const LLAMA_SOURCE_URL: &str = "https://github.com/ggml-org/llama.cpp.git";
const LLAMA_SOURCE_HEAD: &str = "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb";
const LLAMA_SOURCE_TREE: &str = "17e857349a47a0010e494c4fb8cca692a68bd1e1";
const LLAMA_SOURCE_MANIFEST_SHA256: &str =
    "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1";
const LLAMA_LICENSE_SHA256: &str =
    "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d";
const LLAMA_SUBMODULE_KEY: &str = "submodule.adapters/llama-cpp/vendor/llama.cpp.url";
const LLAMA_SUBMODULE_PATH: &str = "adapters/llama-cpp/vendor/llama.cpp";

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        Some("check-reference-libm-features") => check_reference_libm_features(),
        Some("check-candle-features") => check_candle_features(),
        Some("verify-llama-source") => verify_llama_source(),
        Some(command) => {
            eprintln!("unknown xtask command: {command}");
            ExitCode::FAILURE
        }
        None => {
            eprintln!(
                "usage: cargo run -p xtask -- \
                 <check-reference-libm-features|check-candle-features|verify-llama-source>"
            );
            ExitCode::FAILURE
        }
    }
}

struct LlamaSourceFacts {
    url: String,
    head: String,
    tree: String,
    status: String,
    manifest_sha256: String,
    license_sha256: String,
}

fn verify_llama_source() -> ExitCode {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root");
    let source = workspace.join(LLAMA_SUBMODULE_PATH);
    let Ok(metadata) = fs::symlink_metadata(&source) else {
        eprintln!("llama.cpp submodule is missing; initialize submodules recursively");
        return ExitCode::FAILURE;
    };
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        eprintln!("llama.cpp submodule path is not a real directory");
        return ExitCode::FAILURE;
    }

    let facts = (|| {
        Ok::<_, &'static str>(LlamaSourceFacts {
            url: git_text(
                workspace,
                &[
                    "config",
                    "--file",
                    ".gitmodules",
                    "--get",
                    LLAMA_SUBMODULE_KEY,
                ],
            )?,
            head: git_text(&source, &["rev-parse", "HEAD"])?,
            tree: git_text(&source, &["rev-parse", "HEAD^{tree}"])?,
            status: git_text(
                &source,
                &["status", "--porcelain=v1", "--untracked-files=all"],
            )?,
            manifest_sha256: sha256_hex(&git_bytes(&source, &["ls-files", "-s"])?),
            license_sha256: sha256_hex(
                &fs::read(source.join("LICENSE")).map_err(|_| "llama.cpp LICENSE is unreadable")?,
            ),
        })
    })();
    let Ok(facts) = facts else {
        eprintln!("failed to collect the pinned llama.cpp source identity");
        return ExitCode::FAILURE;
    };
    match analyze_llama_source_facts(&facts) {
        Ok(()) => {
            println!("llama.cpp source identity is exact and clean");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("llama.cpp source verification failed: {reason}");
            ExitCode::FAILURE
        }
    }
}

fn git_text(current_dir: &Path, arguments: &[&str]) -> Result<String, &'static str> {
    let bytes = git_bytes(current_dir, arguments)?;
    let value = String::from_utf8(bytes).map_err(|_| "git returned non-UTF-8 identity data")?;
    Ok(value.trim_end_matches(['\r', '\n']).to_owned())
}

fn git_bytes(current_dir: &Path, arguments: &[&str]) -> Result<Vec<u8>, &'static str> {
    let output = Command::new("git")
        .current_dir(current_dir)
        .args(arguments)
        .output()
        .map_err(|_| "git could not be executed")?;
    output
        .status
        .success()
        .then_some(output.stdout)
        .ok_or("git rejected the source query")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(&mut encoded, "{byte:02x}").expect("writing to a String cannot fail");
    }
    encoded
}

fn analyze_llama_source_facts(facts: &LlamaSourceFacts) -> Result<(), &'static str> {
    if facts.url != LLAMA_SOURCE_URL {
        return Err("unexpected submodule URL");
    }
    if facts.head != LLAMA_SOURCE_HEAD {
        return Err("unexpected commit");
    }
    if facts.tree != LLAMA_SOURCE_TREE {
        return Err("unexpected tree");
    }
    if !facts.status.is_empty() {
        return Err("dirty source checkout");
    }
    if facts.manifest_sha256 != LLAMA_SOURCE_MANIFEST_SHA256 {
        return Err("unexpected tracked-source manifest");
    }
    if facts.license_sha256 != LLAMA_LICENSE_SHA256 {
        return Err("unexpected LICENSE");
    }
    Ok(())
}

fn check_reference_libm_features() -> ExitCode {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root");
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(workspace)
        .args([
            "tree",
            "--workspace",
            "--all-features",
            "--locked",
            "-e",
            "features",
            "-i",
            "libm@0.2.16",
        ])
        .output();
    let Ok(output) = output else {
        eprintln!("failed to run cargo tree for the normative reference graph");
        return ExitCode::FAILURE;
    };
    if !output.status.success() {
        eprintln!("cargo tree failed for the normative reference graph");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return ExitCode::FAILURE;
    }
    let tree = String::from_utf8_lossy(&output.stdout);
    match analyze_reference_libm_features(&tree) {
        Ok(()) => {
            println!("reference libm graph is isolated to force-soft-floats");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("{reason}");
            eprintln!("{tree}");
            ExitCode::FAILURE
        }
    }
}

fn analyze_reference_libm_features(tree: &str) -> Result<(), &'static str> {
    if !tree.contains("libm feature \"force-soft-floats\"") {
        return Err("reference graph is missing libm/force-soft-floats");
    }
    if tree.contains("libm feature \"arch\"") {
        return Err("reference graph illegally enables libm/arch");
    }
    Ok(())
}

fn check_candle_features() -> ExitCode {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root");
    let manifest = workspace.join("adapters/candle/Cargo.toml");
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(workspace)
        .args(["tree", "--manifest-path"])
        .arg(manifest)
        .args(["--all-features", "--locked", "-e", "features"])
        .output();
    let Ok(output) = output else {
        eprintln!("failed to run cargo tree for the Candle graph");
        return ExitCode::FAILURE;
    };
    if !output.status.success() {
        eprintln!("cargo tree failed for the Candle graph");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return ExitCode::FAILURE;
    }
    let tree = String::from_utf8_lossy(&output.stdout);
    match analyze_candle_features(&tree) {
        Ok(()) => {
            println!("Candle graph has no forbidden accelerator features");
            ExitCode::SUCCESS
        }
        Err(feature) => {
            eprintln!("Candle graph illegally enables accelerator feature {feature}");
            ExitCode::FAILURE
        }
    }
}

fn analyze_candle_features(tree: &str) -> Result<(), &'static str> {
    if !tree.contains("libm feature \"arch\"") {
        return Err("missing-libm-arch");
    }
    if tree.contains("libm feature \"force-soft-floats\"") {
        return Err("force-soft-floats");
    }
    for feature in [
        "accelerate",
        "cuda",
        "cudnn",
        "flash-attn",
        "metal",
        "metal-debug-labels",
        "mkl",
        "nccl",
    ] {
        if tree.contains(&format!("feature \"{feature}\"")) {
            return Err(feature);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        LlamaSourceFacts, analyze_candle_features, analyze_llama_source_facts,
        analyze_reference_libm_features,
    };

    fn exact_llama_source() -> LlamaSourceFacts {
        LlamaSourceFacts {
            url: "https://github.com/ggml-org/llama.cpp.git".to_owned(),
            head: "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb".to_owned(),
            tree: "17e857349a47a0010e494c4fb8cca692a68bd1e1".to_owned(),
            status: String::new(),
            manifest_sha256: "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1"
                .to_owned(),
            license_sha256: "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"
                .to_owned(),
        }
    }

    #[test]
    fn accepts_only_the_exact_clean_llama_source_identity() {
        assert!(analyze_llama_source_facts(&exact_llama_source()).is_ok());

        for field in 0..6 {
            let mut facts = exact_llama_source();
            match field {
                0 => facts.url.push_str(".invalid"),
                1 => facts.head.replace_range(..1, "0"),
                2 => facts.tree.replace_range(..1, "0"),
                3 => facts.status.push_str(" M src/llama.cpp"),
                4 => facts.manifest_sha256.replace_range(..1, "0"),
                5 => facts.license_sha256.replace_range(..1, "0"),
                _ => unreachable!(),
            }
            assert!(analyze_llama_source_facts(&facts).is_err(), "field {field}");
        }
    }

    #[test]
    fn accepts_the_normative_soft_float_graph() {
        let tree = r#"libm v0.2.16
└── libm feature "force-soft-floats""#;
        assert!(analyze_reference_libm_features(tree).is_ok());
    }

    #[test]
    fn rejects_an_arch_contaminated_graph() {
        let tree = r#"libm v0.2.16
├── libm feature "arch"
└── libm feature "force-soft-floats""#;
        assert!(analyze_reference_libm_features(tree).is_err());
    }

    #[test]
    fn rejects_a_graph_without_the_frozen_soft_float_feature() {
        let tree = "libm v0.2.16";
        assert!(analyze_reference_libm_features(tree).is_err());
    }

    #[test]
    fn accepts_a_cpu_only_candle_graph() {
        let tree = "candle-core feature \"default\"\nlibm feature \"arch\"";
        assert!(analyze_candle_features(tree).is_ok());
    }

    #[test]
    fn rejects_a_candle_graph_without_its_isolated_arch_libm() {
        assert_eq!(
            analyze_candle_features("candle-core feature \"default\""),
            Err("missing-libm-arch")
        );
    }

    #[test]
    fn rejects_soft_float_contamination_in_the_candle_graph() {
        let tree = "libm feature \"arch\"\nlibm feature \"force-soft-floats\"";
        assert_eq!(analyze_candle_features(tree), Err("force-soft-floats"));
    }

    #[test]
    fn rejects_each_forbidden_candle_accelerator_feature() {
        for feature in [
            "accelerate",
            "cuda",
            "cudnn",
            "flash-attn",
            "metal",
            "metal-debug-labels",
            "mkl",
            "nccl",
        ] {
            let tree = format!("libm feature \"arch\"\ncandle-core feature \"{feature}\"");
            assert_eq!(analyze_candle_features(&tree), Err(feature));
        }
    }
}
