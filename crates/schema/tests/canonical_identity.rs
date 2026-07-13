//! Acceptance tests for canonical JSON and typed content identities.

use std::collections::BTreeMap;
use std::str::FromStr;

use inferspec_schema::{
    BlobDigest, FixtureId, ProfileId, RunId,
    canonical_json::{self, CanonicalJsonError},
};
use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SemanticRecord {
    label: String,
    count: u32,
    flags: BTreeMap<String, bool>,
}

fn record_strategy() -> impl Strategy<Value = SemanticRecord> {
    (
        "[A-Za-z0-9 _-]{0,32}",
        any::<u32>(),
        proptest::collection::btree_map("[a-z]{1,8}", any::<bool>(), 0..8),
    )
        .prop_map(|(label, count, flags)| SemanticRecord {
            label,
            count,
            flags,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(1_000))]

    #[test]
    fn canonical_bytes_and_typed_ids_survive_round_trips(record in record_strategy()) {
        let first = canonical_json::to_vec(&record).expect("valid record canonicalizes");
        let decoded: SemanticRecord = canonical_json::from_slice(&first).expect("canonical bytes parse");
        let second = canonical_json::to_vec(&decoded).expect("round-tripped record canonicalizes");

        prop_assert_eq!(&first, &second);
        prop_assert_eq!(FixtureId::from_canonical_bytes(&first).unwrap(), FixtureId::from_canonical_bytes(&second).unwrap());
        prop_assert_eq!(RunId::from_canonical_bytes(&first).unwrap(), RunId::from_canonical_bytes(&second).unwrap());
        prop_assert_eq!(ProfileId::from_canonical_bytes(&first).unwrap(), ProfileId::from_canonical_bytes(&second).unwrap());
    }
}

#[test]
fn canonicalization_is_insertion_order_independent_and_idempotent() {
    let left = json!({"z": 1, "a": {"y": true, "x": false}});
    let right = json!({"a": {"x": false, "y": true}, "z": 1});

    let left_bytes = canonical_json::to_vec(&left).unwrap();
    let right_bytes = canonical_json::to_vec(&right).unwrap();
    assert_eq!(left_bytes, right_bytes);
    assert_eq!(canonical_json::verify(&left_bytes).unwrap(), left);
}

#[test]
fn canonicalization_uses_utf16_property_order() {
    let value = json!({"\u{20ac}": "euro", "\r": "cr", "1": "one", "\u{1f600}": "grin", "\u{0080}": "control"});
    let canonical = canonical_json::to_vec(&value).unwrap();

    assert_eq!(
        String::from_utf8(canonical).unwrap(),
        r#"{"\r":"cr","1":"one","":"control","€":"euro","😀":"grin"}"#
    );
}

#[test]
fn semantically_distinct_id_domains_never_alias() {
    let bytes = canonical_json::to_vec(&json!({"version": 0})).unwrap();
    let fixture = FixtureId::from_canonical_bytes(&bytes).unwrap().to_string();
    let run = RunId::from_canonical_bytes(&bytes).unwrap().to_string();
    let profile = ProfileId::from_canonical_bytes(&bytes).unwrap().to_string();

    assert_ne!(fixture, run);
    assert_ne!(fixture, profile);
    assert_ne!(run, profile);
}

#[test]
fn digest_strings_are_strict_canonical_lowercase_hex() {
    let digest = BlobDigest::digest(b"InferSpec");
    let encoded = digest.to_string();
    assert_eq!(encoded.len(), 64);
    assert_eq!(BlobDigest::from_str(&encoded).unwrap(), digest);
    assert!(BlobDigest::from_str(&encoded.to_uppercase()).is_err());
    assert!(BlobDigest::from_str("00").is_err());
    assert!(BlobDigest::from_str(&"g".repeat(64)).is_err());

    let json = serde_json::to_string(&digest).unwrap();
    assert_eq!(serde_json::from_str::<BlobDigest>(&json).unwrap(), digest);
}

#[test]
fn blob_digest_matches_the_official_blake3_empty_input_vector() {
    assert_eq!(
        BlobDigest::digest(b"").to_string(),
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
}

#[test]
fn semantic_ids_refuse_noncanonical_bytes() {
    assert!(matches!(
        FixtureId::from_canonical_bytes(br#"{ "version": 0}"#),
        Err(CanonicalJsonError::NonCanonical)
    ));
}

#[test]
fn strict_parser_rejects_noncanonical_and_ambiguous_inputs() {
    assert!(matches!(
        canonical_json::verify(br#"{ "a": 1}"#),
        Err(CanonicalJsonError::NonCanonical)
    ));
    assert!(matches!(
        canonical_json::from_slice::<Value>(br#"{"a":1,"\u0061":2}"#),
        Err(CanonicalJsonError::DuplicateKey(key)) if key == "a"
    ));
    assert!(matches!(
        canonical_json::from_slice::<Value>(br#"{"n":9007199254740992}"#),
        Err(CanonicalJsonError::IntegerOutsideSafeRange)
    ));
    assert!(canonical_json::from_slice::<Value>(br#"{"a":1} trailing"#).is_err());
    assert!(canonical_json::to_vec(&json!({"n": 9_007_199_254_740_992_u64})).is_err());
}

#[test]
fn unicode_is_preserved_without_normalization() {
    let composed = canonical_json::to_vec(&json!({"s": "é"})).unwrap();
    let decomposed = canonical_json::to_vec(&json!({"s": "e\u{301}"})).unwrap();
    assert_ne!(composed, decomposed);
}
