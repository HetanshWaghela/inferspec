//! Acceptance contract for the pinned native llama.cpp build.

use inferspec_llama_cpp_adapter::{NativeBuildEvidence, native_build_evidence};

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
    for required in [
        "c++17",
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
    for digest in [
        evidence.source_manifest_sha256(),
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
