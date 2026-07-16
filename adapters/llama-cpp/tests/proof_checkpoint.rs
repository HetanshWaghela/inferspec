//! Acceptance contract for proof identity and instrumentation sensitivity.

use inferspec_llama_cpp_adapter::{
    InstrumentationVerdict, assess_instrumentation_sensitivity, graph_signature_evidence,
};
use std::fs;
use std::path::Path;

#[path = "../build_path.rs"]
mod build_path;

#[test]
fn graph_identity_is_complete_and_instrumentation_disagreement_fails_closed() {
    let signatures = graph_signature_evidence();
    assert_eq!(signatures.prefill().len(), 4);
    assert!(signatures.prefill().iter().all(|digest| digest.len() == 64));
    assert_eq!(signatures.decode().len(), 64);

    assert_eq!(
        assess_instrumentation_sensitivity(&[0.0, -0.0, 1.0], &[0.0, -0.0, 1.0]),
        InstrumentationVerdict::BitExact
    );
    assert_eq!(
        assess_instrumentation_sensitivity(&[0.0], &[-0.0]),
        InstrumentationVerdict::InstrumentationSensitive
    );
    assert_eq!(
        assess_instrumentation_sensitivity(&[0.0], &[0.0, 0.0]),
        InstrumentationVerdict::InstrumentationSensitive
    );
}

#[test]
fn adapter_call_surface_and_executable_directories_remain_contained() {
    let bridge = include_str!("../native/inferspec_llama_bridge.cpp");
    let rust_native = include_str!("../src/native.rs");
    let server = include_str!("../src/server.rs");
    let build = include_str!("../build.rs");
    assert_eq!(bridge.matches("llama_model_load_from_file_ptr(").count(), 1);
    for forbidden in [
        "llama_model_load_from_file(",
        "llama_model_load_from_split(",
        "ggml_backend_load(",
        "ggml_backend_load_all(",
        "socket(",
        "connect(",
        "listen(",
    ] {
        assert!(!bridge.contains(forbidden), "bridge contains {forbidden}");
        assert!(
            !rust_native.contains(forbidden),
            "Rust contains {forbidden}"
        );
        assert!(!server.contains(forbidden), "server contains {forbidden}");
    }
    for required in [
        "(\"GGML_BACKEND_DL\", \"OFF\")",
        "(\"GGML_RPC\", \"OFF\")",
        "(\"GGML_METAL\", \"OFF\")",
        "(\"GGML_BLAS\", \"OFF\")",
        "(\"GGML_OPENMP\", \"OFF\")",
        "(\"GGML_NATIVE\", \"OFF\")",
    ] {
        assert!(build.contains(required), "missing build control {required}");
    }

    for executable in [
        Path::new(env!("CARGO_BIN_EXE_inferspec-llama-cpp-stock")),
        Path::new(env!("CARGO_BIN_EXE_inferspec-llama-cpp-instrumented")),
    ] {
        let directory = executable.parent().unwrap();
        let candidates = fs::read_dir(directory)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().to_ascii_lowercase())
            .filter(|name| {
                name.contains("ggml")
                    && Path::new(name).extension().is_some_and(|extension| {
                        ["dll", "dylib", "so"]
                            .iter()
                            .any(|candidate| extension.eq_ignore_ascii_case(candidate))
                    })
            })
            .collect::<Vec<_>>();
        assert!(
            candidates.is_empty(),
            "unexpected backend libraries: {candidates:?}"
        );
    }
}

#[test]
fn effective_source_staging_avoids_nested_target_paths() {
    let build = include_str!("../build.rs");
    let temp = Path::new(r"C:\Users\runneradmin\AppData\Local\Temp");
    let debug = Path::new(r"D:\a\inferspec\target\debug\out");
    let release = Path::new(r"D:\a\inferspec\target\release\out");
    let first = build_path::effective_source_worktree_path(temp, debug, path_test_digest);
    let repeated = build_path::effective_source_worktree_path(temp, debug, path_test_digest);
    let distinct = build_path::effective_source_worktree_path(temp, release, path_test_digest);

    assert_eq!(first, repeated);
    assert_ne!(first, distinct);
    let leaf = first.file_name().unwrap().to_str().unwrap();
    assert_eq!(leaf.len(), 40);
    assert!(leaf.starts_with("is-lcpp-"));
    assert!(
        leaf[8..]
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    );
    let windows_path_budget = temp.as_os_str().as_encoded_bytes().len() + 1 + leaf.len() + 1 + 161;
    assert!(windows_path_budget < 260);
    assert!(build.contains("effective_source_worktree_path(&env::temp_dir(), &out_dir, sha256)"));
    assert!(
        !build.contains("&out_dir.join(\"llama-effective-source\")"),
        "a full upstream worktree must not be nested under Cargo OUT_DIR"
    );
}

#[test]
fn cmake_and_bridge_use_one_target_compatible_native_toolchain() {
    let build = include_str!("../build.rs");
    for required in [
        "fn native_compilers(target: &str)",
        "-DCMAKE_C_COMPILER=",
        "-DCMAKE_CXX_COMPILER=",
        "c_compiler.env()",
        "cxx_compiler.env()",
        "c_compiler.is_like_msvc()",
        "cxx_compiler.is_like_msvc()",
        "compiler_manifest(&build_dir, &c_compiler, &cxx_compiler)",
    ] {
        assert!(
            build.contains(required),
            "native toolchain contract is missing {required}"
        );
    }
}

#[test]
fn msvc_compatible_bridge_compilers_enable_the_exception_boundary() {
    let build = include_str!("../build.rs");
    for required in [
        "fn bridge_exception_flag",
        "\"/EHs\"",
        "\"-fexceptions\"",
        "fn audit_bridge_exception_arguments",
        "target_flag_environment_variables",
        "opaque bridge compiler response files are not admitted",
        "for prefix in [\"/eh\", \"-eh\", \"/gx\", \"-gx\"]",
        "cxx-exceptions;extern-c-may-throw",
    ] {
        assert!(
            build.contains(required),
            "MSVC-compatible bridge exception policy is missing {required}"
        );
    }
}

#[test]
fn windows_ci_selects_the_reviewed_msvc_compatible_clang_toolchain() {
    let workflow = include_str!("../../../.github/workflows/ci.yml");
    for required in [
        "Select Windows native proof compiler",
        "if: runner.os == 'Windows'",
        "clang-cl --version",
        "CC=clang-cl",
        "CXX=clang-cl",
    ] {
        assert!(
            workflow.contains(required),
            "Windows proof toolchain selection is missing {required}"
        );
    }
    for forbidden in [
        "/wd4244",
        "CMAKE_COMPILE_WARNING_AS_ERROR=OFF",
        "GGML_FATAL_WARNINGS=OFF",
        "LLAMA_FATAL_WARNINGS=OFF",
    ] {
        assert!(
            !workflow.contains(forbidden),
            "Windows proof toolchain weakens warnings with {forbidden}"
        );
    }
}

#[test]
fn windows_registry_import_boundary_is_exact_and_recorded() {
    let build = include_str!("../build.rs");
    for required in [
        "fn system_link_libraries",
        "target.ends_with(\"-windows-msvc\")",
        "&[\"advapi32\"]",
        "SYSTEM_LINK_LIBRARIES",
    ] {
        assert!(
            build.contains(required),
            "Windows registry import boundary is missing {required}"
        );
    }
    assert_eq!(build.matches("\"advapi32\"").count(), 1);
    assert_eq!(
        build.matches("cargo:rustc-link-lib=dylib=").count(),
        1,
        "all explicit system-library links must flow through the audited manifest"
    );
}

fn path_test_digest(bytes: &[u8]) -> String {
    let digit = if bytes.windows(7).any(|window| window == b"release") {
        'b'
    } else {
        'a'
    };
    std::iter::repeat_n(digit, 64).collect()
}
