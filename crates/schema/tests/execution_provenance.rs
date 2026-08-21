//! Contract tests for strict fixture execution provenance.

use inferspec_schema::{
    BlobDigest, ExecutionProvenance, ExecutionProvenanceError, PinSpecificBasis, RequiredPin,
    UnavailableReason, canonical_json,
};
use serde_json::{Value, json};

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn valid_value() -> Value {
    json!({
        "schema": "inferspec.execution-provenance",
        "version": 0,
        "generation": {
            "kind": "seeded_choice_sequence",
            "version": 0,
            "identity": DIGEST,
        },
        "reviewed_profile": "reference.scalar.v0",
        "required": {
            "batch_ubatch": {
                "state": "recorded",
                "value": {"batch_size": 1, "ubatch_size": 1},
            },
            "threads_affinity": {
                "state": "recorded",
                "value": {
                    "prefill_threads": 1,
                    "decode_threads": 1,
                    "policy": "not_pinned",
                    "enforcement": "none",
                },
            },
            "rust_isa": {
                "state": "recorded",
                "value": {
                    "host": "aarch64_apple_darwin",
                    "target": "aarch64_apple_darwin",
                    "compiler": {"family": "rustc", "identity": DIGEST},
                    "requested_isa": "generic",
                    "effective_isa": "generic",
                },
            },
            "native_build": {
                "state": "recorded",
                "value": {
                    "source_tree": DIGEST,
                    "recipe": DIGEST,
                    "input_inventory": DIGEST,
                    "tools": {
                        "c_compiler": {"family": "apple_clang", "identity": DIGEST},
                        "linker": {"family": "apple_ld", "identity": DIGEST},
                    },
                    "flags": "generic",
                    "backend": "reference_scalar",
                    "closure": "fresh_local_attestation_required",
                },
            },
            "runtime_dispatch": {
                "state": "recorded",
                "value": {
                    "capability": "scalar_only",
                    "backend": "reference_scalar",
                    "dispatch": "static",
                    "graph": "eager",
                    "gemm": "reference_scalar",
                    "kv_cache": "v0_semantic",
                    "quantization": "none",
                    "fallback": "forbidden",
                },
            },
            "floating_point": {
                "state": "unavailable",
                "reason": "not_audited",
            },
            "attention": {
                "state": "recorded",
                "value": {"configured": "standard", "effective": "standard"},
            },
            "sampling": {
                "state": "recorded",
                "value": {"decoding": {"kind": "greedy"}, "tie_policy": "lowest_token_id"},
            },
        },
        "advisory": {
            "labels": {"fixture_purpose": "contract_test", "model_family": "llama_like"},
        },
    })
}

fn canonical(value: &Value) -> Vec<u8> {
    canonical_json::to_vec(value).unwrap()
}

fn valid_provenance() -> ExecutionProvenance {
    ExecutionProvenance::from_canonical_json(&canonical(&valid_value())).unwrap()
}

#[test]
fn exhaustive_synthetic_contract_round_trips_with_a_required_only_digest() {
    let provenance = valid_provenance();
    let bytes = provenance.canonical_json().unwrap();
    assert_eq!(
        ExecutionProvenance::from_canonical_json(&bytes)
            .unwrap()
            .canonical_json()
            .unwrap(),
        bytes
    );
    assert_eq!(
        provenance.reviewed_profile_id().as_str(),
        "reference.scalar.v0"
    );
    assert_eq!(
        provenance.requirements_digest().unwrap(),
        provenance.requirements().digest().unwrap()
    );
    assert_eq!(
        provenance.generation().identity,
        DIGEST.parse::<BlobDigest>().unwrap()
    );
}

#[test]
fn unavailable_never_matches_unavailable_and_not_applicable_is_exact() {
    let unavailable = RequiredPin::<u32>::Unavailable {
        reason: UnavailableReason::NotAudited,
    };
    assert!(!unavailable.matches_observation(&unavailable));

    let same = RequiredPin::<u32>::NotApplicable {
        basis: PinSpecificBasis::GreedyNoSampling,
    };
    let different = RequiredPin::<u32>::NotApplicable {
        basis: PinSpecificBasis::NoAttention,
    };
    assert!(same.matches_observation(&same));
    assert!(!same.matches_observation(&different));
}

#[test]
fn advisory_metadata_changes_document_identity_but_not_requirements_digest() {
    let first = valid_provenance();
    let mut changed = valid_value();
    changed["advisory"]["labels"]["campaign"] = json!("negative_control");
    let second = ExecutionProvenance::from_canonical_json(&canonical(&changed)).unwrap();

    assert_ne!(
        first.canonical_json().unwrap(),
        second.canonical_json().unwrap()
    );
    assert_eq!(
        first.requirements_digest().unwrap(),
        second.requirements_digest().unwrap()
    );
}

#[test]
fn noncanonical_duplicate_reordered_missing_null_unknown_and_type_invalid_documents_fail() {
    let valid = canonical(&valid_value());
    let mut whitespace = valid.clone();
    whitespace.insert(0, b' ');
    assert!(matches!(
        ExecutionProvenance::from_canonical_json(&whitespace),
        Err(ExecutionProvenanceError::CanonicalJson(_))
    ));
    let reordered = String::from_utf8(valid.clone()).unwrap().replacen(
        r#""fixture_purpose":"contract_test","model_family":"llama_like""#,
        r#""model_family":"llama_like","fixture_purpose":"contract_test""#,
        1,
    );
    assert_ne!(reordered.as_bytes(), valid);
    assert!(matches!(
        ExecutionProvenance::from_canonical_json(reordered.as_bytes()),
        Err(ExecutionProvenanceError::CanonicalJson(_))
    ));
    assert!(matches!(
        ExecutionProvenance::from_canonical_json(br#"{"schema":"inferspec.execution-provenance","schema":"inferspec.execution-provenance"}"#),
        Err(ExecutionProvenanceError::CanonicalJson(_))
    ));

    let mut missing = valid_value();
    missing.as_object_mut().unwrap().remove("advisory");
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&missing)).is_err());

    let mut null = valid_value();
    null["required"]["attention"] = Value::Null;
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&null)).is_err());

    let mut unknown = valid_value();
    unknown["unexpected"] = json!(true);
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&unknown)).is_err());

    let mut wrong_type = valid_value();
    wrong_type["reviewed_profile"] = json!(7);
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&wrong_type)).is_err());
}

#[test]
fn all_forbidden_fixture_or_capsule_fields_are_rejected() {
    for forbidden in [
        "executable",
        "executable_digest",
        "path",
        "command",
        "url",
        "credentials",
        "environment",
        "ambient_data",
    ] {
        let mut value = valid_value();
        value[forbidden] = json!("forbidden");
        assert!(
            ExecutionProvenance::from_canonical_json(&canonical(&value)).is_err(),
            "{forbidden} must be rejected"
        );
    }

    let mut nested = valid_value();
    nested["required"]["native_build"]["value"]["executable_digest"] = json!(DIGEST);
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&nested)).is_err());
}

#[test]
fn state_bases_and_recorded_values_are_semantically_checked() {
    let mut wrong_basis = valid_value();
    wrong_basis["required"]["sampling"] = json!({
        "state": "not_applicable",
        "basis": "no_attention",
    });
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&wrong_basis)).is_err());

    let mut zero_batch = valid_value();
    zero_batch["required"]["batch_ubatch"]["value"]["batch_size"] = json!(0);
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&zero_batch)).is_err());

    let mut bad_profile = valid_value();
    bad_profile["reviewed_profile"] = json!("../not-a-profile");
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&bad_profile)).is_err());

    let mut unavailable = valid_value();
    unavailable["required"]["floating_point"] = json!({
        "state": "unavailable",
        "reason": "closure_unresolved",
    });
    assert!(ExecutionProvenance::from_canonical_json(&canonical(&unavailable)).is_ok());
}
