//! Repository maintenance entry point.

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        Some("check-reference-libm-features") => check_reference_libm_features(),
        Some("check-candle-features") => check_candle_features(),
        Some(command) => {
            eprintln!("unknown xtask command: {command}");
            ExitCode::FAILURE
        }
        None => {
            eprintln!(
                "usage: cargo run -p xtask -- \
                 <check-reference-libm-features|check-candle-features>"
            );
            ExitCode::FAILURE
        }
    }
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
    use super::{analyze_candle_features, analyze_reference_libm_features};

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
