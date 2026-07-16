//! Acceptance contract for the pinned native llama.cpp build.

use inferspec_llama_cpp_adapter::{
    INSTRUMENTED_ADAPTER_ID, INSTRUMENTED_EVALUATOR_ID, NativeBuildEvidence, STOCK_ADAPTER_ID,
    STOCK_EVALUATOR_ID, native_build_evidence,
};

#[test]
fn pinned_native_build_is_exact_portable_and_static() {
    let evidence = native_build_evidence();
    assert_eq!(
        evidence.source_commit(),
        "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb"
    );
    assert_eq!(
        evidence.source_tree(),
        "17e857349a47a0010e494c4fb8cca692a68bd1e1"
    );
    assert_eq!(evidence.build_number(), 9986);
    assert_candidate_source_identity(evidence);
    assert_eq!(evidence.configuration(), "Release");
    assert_sanitizer_contract(evidence);
    assert_eq!(evidence.generator(), "Ninja");
    assert!(!evidence.ninja_version().is_empty());
    assert!(!evidence.cmake_version().is_empty());
    assert!(!evidence.target().is_empty());
    let compilers = evidence.compiler_manifest().lines().collect::<Vec<_>>();
    assert_eq!(compilers.len(), 2);
    for compiler in compilers {
        let fields = compiler.split('\t').collect::<Vec<_>>();
        assert_eq!(fields.len(), 4);
        assert!(fields.into_iter().all(|field| !field.is_empty()));
    }
    assert_eq!(evidence.static_archives(), 4);
    assert!(evidence.compile_units() > 0);
    assert_eq!(evidence.bridge_compile_units(), 1);
    assert!(
        evidence
            .bridge_source_manifest()
            .contains("native/inferspec_llama_bridge.cpp")
    );
    assert!(
        evidence
            .bridge_archive_manifest()
            .contains("inferspec_llama_bridge")
    );
    assert!(!evidence.bridge_compiler_manifest().is_empty());
    assert_system_link_contract(evidence);
    for required in [
        "c++17",
        "cxx-exceptions;extern-c-may-throw",
        "opt-level=2",
        "warnings",
        "extra-warnings",
        "warnings-as-errors",
        "no-fast-math",
        "fp-contract-off",
        "hidden-visibility",
    ] {
        assert!(evidence.bridge_flags().contains(required), "{required}");
    }
    assert_bridge_exception_contract(evidence);
    for digest in [
        evidence.source_manifest_sha256(),
        evidence.source_patch_sha256(),
        evidence.effective_ggml_c_sha256(),
        evidence.license_sha256(),
        evidence.cache_digest(),
        evidence.compile_commands_digest(),
        evidence.compiled_source_manifest_sha256(),
        evidence.archive_manifest_sha256(),
        evidence.bridge_source_manifest_sha256(),
        evidence.bridge_archive_manifest_sha256(),
        evidence.bridge_flags_sha256(),
    ] {
        assert_lower_hex_digest(digest);
    }
    assert_eq!(
        evidence.source_manifest_sha256(),
        "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1"
    );
    assert_eq!(
        evidence.license_sha256(),
        "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"
    );
    for archive in ["ggml", "ggml-base", "ggml-cpu", "llama"] {
        assert!(evidence.archive_manifest().contains(archive));
    }

    assert_candidate_protocol_identity();
}

fn assert_system_link_contract(evidence: NativeBuildEvidence) {
    let expected = if evidence.target().ends_with("-windows-msvc") {
        "advapi32\n"
    } else if evidence.target().contains("apple")
        || evidence.target().contains("freebsd")
        || evidence.target().contains("openbsd")
    {
        "c++\n"
    } else {
        "stdc++\n"
    };
    assert_eq!(evidence.system_link_libraries(), expected);
}

fn assert_bridge_exception_contract(evidence: NativeBuildEvidence) {
    let arguments = evidence
        .bridge_flags()
        .split_once("compiler-arguments:\n")
        .expect("bridge flag evidence separates semantic and argument records")
        .1
        .lines()
        .collect::<Vec<_>>();
    assert!(
        !arguments
            .iter()
            .any(|argument| argument.eq_ignore_ascii_case("-fno-exceptions")),
        "bridge exceptions must not be disabled"
    );
    for argument in &arguments {
        let argument = argument
            .trim_matches(|character| matches!(character, '"' | '\''))
            .to_ascii_lowercase();
        assert!(
            !argument.starts_with('@'),
            "opaque bridge compiler response files are not admitted"
        );
        let is_option = argument.starts_with('-')
            || evidence.target().ends_with("-windows-msvc") && argument.starts_with('/');
        assert!(
            !is_option || !argument.contains("exceptions") || argument == "-fexceptions",
            "bridge exception ABI contains conflicting {argument}"
        );
    }
    if evidence.target().ends_with("-windows-msvc") {
        assert!(
            arguments
                .iter()
                .any(|argument| argument.eq_ignore_ascii_case("/EHs")),
            "MSVC-compatible bridge builds require /EHs"
        );
        for argument in arguments {
            let argument = argument.to_ascii_lowercase();
            for prefix in ["/eh", "-eh", "/gx", "-gx"] {
                assert!(
                    !argument.starts_with(prefix) || argument == "/ehs",
                    "bridge exception mode contains conflicting {argument}"
                );
            }
        }
    } else {
        assert!(
            arguments.contains(&"-fexceptions"),
            "non-MSVC bridge builds require -fexceptions"
        );
    }
}

fn assert_candidate_source_identity(evidence: NativeBuildEvidence) {
    assert_eq!(
        evidence.source_policy(),
        "b9986+inferspec.ggml-graph-size-defined-arithmetic.v1"
    );
    assert_eq!(
        evidence.source_patch_sha256(),
        "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017"
    );
    assert_eq!(
        evidence.effective_ggml_c_sha256(),
        "f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d"
    );
    assert_eq!(
        evidence.effective_source_changed_files(),
        "ggml/src/ggml.c\n"
    );
}

fn assert_candidate_protocol_identity() {
    assert_eq!(
        STOCK_ADAPTER_ID,
        "inferspec.llama-cpp-b9986-graph-size-fix-uninstrumented-cpu.v1"
    );
    assert_eq!(
        STOCK_EVALUATOR_ID,
        "llama.cpp-b9986-plus-graph-size-fix-f32.v1"
    );
    assert_eq!(
        INSTRUMENTED_ADAPTER_ID,
        "inferspec.llama-cpp-b9986-graph-size-fix-instrumented-cpu.v1"
    );
    assert_eq!(
        INSTRUMENTED_EVALUATOR_ID,
        "llama.cpp-b9986-plus-graph-size-fix-cb-eval-f32.v1"
    );
    for identity in [
        STOCK_ADAPTER_ID,
        STOCK_EVALUATOR_ID,
        INSTRUMENTED_ADAPTER_ID,
        INSTRUMENTED_EVALUATOR_ID,
    ] {
        assert!(!identity.contains("stock"), "candidate mislabeled as stock");
    }
}

fn assert_sanitizer_contract(evidence: NativeBuildEvidence) {
    assert_eq!(
        evidence.sanitizer(),
        std::env::var("INFERSPEC_LLAMA_SANITIZER")
            .as_deref()
            .unwrap_or("none")
    );
    let flags = evidence.bridge_flags();
    assert!(flags.contains(&format!("sanitizer={}", evidence.sanitizer())));
    match evidence.sanitizer() {
        "address" => {
            assert!(flags.contains("-fsanitize=address"));
            assert!(flags.contains("-fno-omit-frame-pointer"));
            assert!(flags.contains("-g"));
        }
        "undefined" => {
            assert!(flags.contains("-fsanitize=undefined"));
            assert!(flags.contains("-fno-sanitize-recover=all"));
            assert!(flags.contains("-fno-omit-frame-pointer"));
            assert!(flags.contains("-g"));
        }
        "none" => assert!(!flags.contains("-fsanitize=")),
        other => panic!("unexpected sanitizer mode {other}"),
    }
}

fn assert_lower_hex_digest(digest: &str) {
    assert_eq!(digest.len(), 64);
    assert!(
        digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    );
}
