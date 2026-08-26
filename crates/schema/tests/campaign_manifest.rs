//! Contract tests for the campaign-manifest binding schema (WP-07).
//!
//! Integration tests compile as a separate crate, exercising the manifest
//! exactly as a downstream consumer would. The frozen v0 profile identity is
//! pinned and asserted against the accepted F-10 successor constant.

use inferspec_schema::{
    AdapterBuildExecutionId, BlobDigest, BuildIdentity, CAMPAIGN_MANIFEST_SCHEMA,
    CAMPAIGN_MANIFEST_VERSION, CampaignEntry, CampaignFullRangeU64, CampaignIdentifier,
    CampaignManifest, CampaignManifestError, ComparisonComputePathId, ComparisonWorkloadId,
    DenominatorRules, ExpectedGroundTruth, FROZEN_V0_COMPARISON_PROFILE_BYTES, FaultAssignment,
    FixtureId, GenerationIdentity, GeneratorKind, PredicateVersionTag, ProfileId, ResourcePolicy,
    SemanticFaultKind, UnavailableReason,
};
use std::str::FromStr;

const FROZEN_PROFILE_HEX: &str = "66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c";
const DIGEST_HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn digest(n: u8) -> BlobDigest {
    BlobDigest::digest(&[n])
}

fn frozen_profile() -> ProfileId {
    ProfileId::from_str(FROZEN_PROFILE_HEX).unwrap()
}

fn any_profile() -> ProfileId {
    ProfileId::from_str(DIGEST_HEX).unwrap()
}

fn workload_id(n: u8) -> ComparisonWorkloadId {
    let bytes = serde_json_canonical_via_schema(n);
    ComparisonWorkloadId::from_canonical_bytes(&bytes).unwrap()
}

fn compute_path_id(n: u8) -> ComparisonComputePathId {
    let bytes = serde_json_canonical_via_schema(n + 100);
    ComparisonComputePathId::from_canonical_bytes(&bytes).unwrap()
}

fn fixture_id(n: u8) -> FixtureId {
    let bytes = serde_json_canonical_via_schema(n + 200);
    FixtureId::from_canonical_bytes(&bytes).unwrap()
}

fn serde_json_canonical_via_schema(n: u8) -> Vec<u8> {
    inferspec_schema::canonical_json::to_vec(&serde_json::json!({ "v": n })).unwrap()
}

fn generation() -> GenerationIdentity {
    GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: digest(0),
    }
}

fn adapter_build_exec(n: u8) -> AdapterBuildExecutionId {
    AdapterBuildExecutionId::new(
        "inferspec.reference.v0",
        "scalar-f64-rne",
        "libm-0.2.16",
        BuildIdentity::recorded(digest(n)),
        digest(n),
    )
    .unwrap()
}

fn resource_policy() -> ResourcePolicy {
    ResourcePolicy::new(
        4_000_000, 131_072, 32_768, 32_768, 4_194_304, 4_194_304, 1, true,
    )
    .unwrap()
}

fn entry(ordinal: u64, n: u8) -> CampaignEntry {
    CampaignEntry::new(
        ordinal,
        CampaignFullRangeU64::new(ordinal),
        generation(),
        workload_id(n),
        fixture_id(n),
        digest(n),
        digest(n.wrapping_add(1)),
        adapter_build_exec(n),
        compute_path_id(n),
        FaultAssignment::CleanControl,
        None,
        resource_policy(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
    )
    .unwrap()
}

fn manifest(slot_count: u64) -> CampaignManifest {
    let entries: Vec<CampaignEntry> = (0..slot_count)
        .map(|ordinal| {
            let n = u8::try_from(ordinal).expect("test slot count fits u8");
            entry(ordinal, n)
        })
        .collect();
    let denominator = DenominatorRules::new(slot_count, 0, slot_count - 1).unwrap();
    CampaignManifest::new(
        generation(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
        denominator,
        entries,
    )
    .unwrap()
}

// ===========================================================================
// A. The pinned profile identity is the frozen v0 constant, derived from the
//    frozen canonical bytes (not read at runtime).
// ===========================================================================

#[test]
fn frozen_profile_bytes_derive_the_accepted_identity() {
    let derived = ProfileId::from_canonical_bytes(FROZEN_V0_COMPARISON_PROFILE_BYTES).unwrap();
    assert_eq!(derived.to_string(), FROZEN_PROFILE_HEX);
    // Every entry's pinned profile_id is the frozen identity, not a caller value.
    let m = manifest(2);
    assert_eq!(m.profile_id().to_string(), FROZEN_PROFILE_HEX);
    for entry in m.entries() {
        assert_eq!(entry.profile_id().to_string(), FROZEN_PROFILE_HEX);
    }
}

#[test]
fn entry_rejects_a_non_frozen_profile_via_construction() {
    // The public CampaignEntry::new does not accept a profile_id at all; it
    // pins it internally. A caller cannot supply an arbitrary one.
    let e = entry(0, 0);
    assert_eq!(e.profile_id(), frozen_profile());
    let _ = any_profile(); // confirm an arbitrary profile exists but is not bindable.
}

// ===========================================================================
// B. Canonical RFC-8785 round-trip + identity stability.
// ===========================================================================

#[test]
fn manifest_round_trips_and_identity_is_stable() {
    let m = manifest(5);
    let json = m.canonical_json().unwrap();
    let restored = CampaignManifest::from_canonical_json(&json).unwrap();
    assert_eq!(m, restored);
    assert_eq!(m.identity(), restored.identity());
    // Two independently constructed equal manifests share one identity.
    let m2 = manifest(5);
    assert_eq!(m.identity(), m2.identity());
}

#[test]
fn schema_and_version_are_fixed() {
    let m = manifest(1);
    assert_eq!(m.schema(), CAMPAIGN_MANIFEST_SCHEMA);
    assert_eq!(m.version(), CAMPAIGN_MANIFEST_VERSION);
    let text = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    assert!(text.contains("\"inferspec.comparison-campaign-manifest\""));
    assert!(text.contains("\"version\":0"));
}

// ===========================================================================
// C. Mutated binding rejection (deny_unknown_fields + identity).
// ===========================================================================

#[test]
fn injected_unknown_field_is_rejected() {
    let m = manifest(2);
    let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    json = json.replace("\"schema\"", "\"threshold\":1e-9,\"schema\"");
    assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
}

#[test]
fn mutated_profile_binding_is_rejected() {
    let m = manifest(2);
    let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    let fake = "a".repeat(64);
    json = json.replace(FROZEN_PROFILE_HEX, fake.as_str());
    // Either deny_unknown_fields on the profile field or the semantic check
    // rejects the non-frozen profile; either way, parsing fails.
    assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
}

#[test]
fn tampered_identity_is_rejected() {
    let m = manifest(2);
    let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    let id = m.identity().to_string();
    let fake = "f".repeat(64);
    json = json.replace(id.as_str(), fake.as_str());
    assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
}

#[test]
fn non_canonical_json_is_rejected() {
    let m = manifest(1);
    let json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    // Add whitespace (non-canonical) to force rejection.
    let padded = json.replace(',', ", ");
    assert!(CampaignManifest::from_canonical_json(padded.as_bytes()).is_err());
}

// ===========================================================================
// D. Denominator completeness: a manifest with the wrong slot count is
//    rejected. The denominator is structural, not numerical.
// ===========================================================================

#[test]
fn wrong_slot_count_is_rejected() {
    let entries = vec![entry(0, 0), entry(1, 1)];
    let denominator = DenominatorRules::new(3, 0, 2).unwrap();
    let err = CampaignManifest::new(
        generation(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
        denominator,
        entries,
    )
    .unwrap_err();
    assert!(matches!(err, CampaignManifestError::Invalid(_)));
}

#[test]
fn denominator_rejects_inconsistent_range_and_zero_count() {
    assert!(DenominatorRules::new(0, 0, 0).is_err());
    assert!(DenominatorRules::new(3, 0, 5).is_err());
    assert!(DenominatorRules::new(3, 0, 2).is_ok());
}

#[test]
fn denominator_with_nonzero_first_ordinal_is_accepted() {
    let entries = vec![entry(10, 0), entry(11, 1)];
    let denominator = DenominatorRules::new(2, 10, 11).unwrap();
    let m = CampaignManifest::new(
        generation(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
        denominator,
        entries,
    )
    .unwrap();
    assert_eq!(m.entries().len(), 2);
    assert_eq!(m.entries()[0].ordinal(), 10);
    assert_eq!(m.entries()[1].ordinal(), 11);
}

// ===========================================================================
// E. Fault / negative-control assignment fixed before execution.
// ===========================================================================

#[test]
fn faulted_assignment_with_expected_ground_truth_round_trips() {
    let e = CampaignEntry::new(
        0,
        CampaignFullRangeU64::new(0),
        generation(),
        workload_id(0),
        fixture_id(0),
        digest(0),
        digest(1),
        adapter_build_exec(0),
        compute_path_id(0),
        FaultAssignment::Faulted(SemanticFaultKind::RopePosition),
        Some(ExpectedGroundTruth::new(digest(9))),
        resource_policy(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
    )
    .unwrap();
    let m = CampaignManifest::new(
        generation(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
        DenominatorRules::new(1, 0, 0).unwrap(),
        vec![e],
    )
    .unwrap();
    let json = m.canonical_json().unwrap();
    let restored = CampaignManifest::from_canonical_json(&json).unwrap();
    assert_eq!(m, restored);
    assert!(matches!(
        restored.entries()[0].fault_assignment(),
        FaultAssignment::Faulted(SemanticFaultKind::RopePosition)
    ));
    assert_eq!(
        restored.entries()[0]
            .expected_ground_truth()
            .unwrap()
            .digest(),
        digest(9)
    );
}

#[test]
fn unavailable_build_identity_round_trips() {
    let e = CampaignEntry::new(
        0,
        CampaignFullRangeU64::new(0),
        generation(),
        workload_id(0),
        fixture_id(0),
        digest(0),
        digest(1),
        AdapterBuildExecutionId::new(
            "inferspec.candle-0_11_0-stock-cpu",
            "candle-f32",
            "candle-0.11.0",
            BuildIdentity::unavailable(UnavailableReason::ClosureUnresolved),
            digest(7),
        )
        .unwrap(),
        compute_path_id(0),
        FaultAssignment::CleanControl,
        None,
        resource_policy(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
    )
    .unwrap();
    let m = CampaignManifest::new(
        generation(),
        PredicateVersionTag::new("predicate.v0").unwrap(),
        DenominatorRules::new(1, 0, 0).unwrap(),
        vec![e],
    )
    .unwrap();
    let json = m.canonical_json().unwrap();
    let restored = CampaignManifest::from_canonical_json(&json).unwrap();
    assert_eq!(m, restored);
    assert!(
        !restored.entries()[0]
            .adapter_build_execution()
            .build()
            .is_recorded()
    );
}

// ===========================================================================
// F. Resource policy ceilings are structural (nonzero), not thresholds.
// ===========================================================================

#[test]
fn resource_policy_rejects_zero_ceiling() {
    assert!(ResourcePolicy::new(0, 1, 1, 1, 1, 1, 1, true).is_err());
    assert!(ResourcePolicy::new(1, 0, 1, 1, 1, 1, 1, true).is_err());
    assert!(ResourcePolicy::new(1, 1, 1, 1, 1, 0, 1, true).is_err());
}

#[test]
fn manifest_carries_no_threshold_language() {
    let m = manifest(3);
    let text = String::from_utf8(m.canonical_json().unwrap()).unwrap();
    for forbidden in [
        "threshold",
        "tolerance",
        "margin",
        "epsilon",
        "\"pass\"",
        "\"fail\"",
    ] {
        assert!(
            !text.contains(forbidden),
            "manifest must not carry threshold/verdict language {forbidden:?}"
        );
    }
}

// ===========================================================================
// G. Identifier bounds.
// ===========================================================================

#[test]
fn identifiers_enforce_closed_alphabet() {
    assert!(CampaignIdentifier::parse("").is_err());
    assert!(CampaignIdentifier::parse("a".repeat(129)).is_err());
    assert!(CampaignIdentifier::parse("good.v0_id-1").is_ok());
    assert!(CampaignIdentifier::parse(" bad").is_err());
}

#[test]
fn predicate_version_rejects_empty_oversized_and_nul() {
    assert!(PredicateVersionTag::new("").is_err());
    assert!(PredicateVersionTag::new("v".repeat(129)).is_err());
    assert!(PredicateVersionTag::new("v\0").is_err());
    assert!(PredicateVersionTag::new("predicate.v0").is_ok());
}
