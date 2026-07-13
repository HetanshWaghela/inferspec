//! Public comparison-profile and dependency-boundary acceptance tests for F-10.

use std::fs;

use inferspec_oracles::{ComparisonProfile, PolicyAvailability};

const EXPECTED_PROFILE: &[u8] = br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#;

#[test]
fn committed_v0_profile_is_exact_canonical_and_unavailable() {
    let bytes = fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../spec/profiles/v0-comparison-policy.json"
    ))
    .unwrap();
    assert_eq!(bytes, EXPECTED_PROFILE);
    inferspec_schema::canonical_json::verify(&bytes).unwrap();

    let profile = ComparisonProfile::load_committed().unwrap();
    assert_eq!(profile.schema(), "inferspec.comparison-profile");
    assert_eq!(profile.schema_version(), 0);
    assert_eq!(profile.profile_version(), 0);
    assert_eq!(
        profile.id(),
        inferspec_schema::ProfileId::from_canonical_bytes(EXPECTED_PROFILE).unwrap()
    );
    assert_eq!(
        profile.id().to_string(),
        "66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c"
    );
    assert_eq!(profile.near_tie_policy(), PolicyAvailability::Unavailable);
    assert_eq!(
        profile.numeric_comparison_policy(),
        PolicyAvailability::Unavailable
    );
}

#[test]
fn loader_rejects_every_nonexact_schema_policy_or_encoding() {
    let invalid = [
        br#" {"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}
"#.as_slice(),
        br#"{"profile_version":0,"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"wrong","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":1,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":1}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile"}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":null},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":9007199254740992,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"absolute_tolerance":0,"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable","threshold":0},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable","tolerance":0}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
        br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#.as_slice(),
    ];

    for bytes in invalid {
        assert!(ComparisonProfile::load(bytes).is_err());
    }
}

#[test]
fn production_manifest_depends_only_on_the_normalized_abi() {
    let manifest = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let dependencies = manifest
        .split_once("[dependencies]\n")
        .unwrap()
        .1
        .split_once("\n[")
        .unwrap()
        .0;
    let entries = dependencies
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].starts_with("inferspec-normalize = "));
    assert!(!manifest.contains("comparator-test-policy"));
}
