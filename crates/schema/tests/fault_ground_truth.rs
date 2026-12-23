//! Contract tests for the closed v0 fault-ground-truth artifact.

use inferspec_schema::{
    AttentionSelfOnlyMaskFault, BlobDigest, EarliestObservable, FixtureId, GenerationIdentity,
    GeneratorKind, GroundTruthSpec, InstanceClassification, KvKeyPositionAdvanceFault,
    MlpOutputContributionOmissionFault, RopePositionFault, SemanticFault, WeightTranspositionFault,
    canonical_json, choice_sequence_digest,
};
use serde_json::{Value, json};

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn generation() -> GenerationIdentity {
    GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: DIGEST.parse().unwrap(),
    }
}

fn fixture_id() -> FixtureId {
    DIGEST.parse().unwrap()
}

fn spec(seed: u64, choices: &[u64], offset: i64) -> GroundTruthSpec {
    GroundTruthSpec::new(
        generation(),
        seed,
        choices,
        fixture_id(),
        RopePositionFault::new(2, 7, offset),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(2, 7)),
    )
    .unwrap()
}

fn transposition_spec(seed: u64, choices: &[u64]) -> GroundTruthSpec {
    GroundTruthSpec::new(
        generation(),
        seed,
        choices,
        fixture_id(),
        WeightTranspositionFault::new(2, 7),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(2, 7)),
    )
    .unwrap()
}

fn value(spec: &GroundTruthSpec) -> Value {
    serde_json::from_slice(&spec.canonical_json().unwrap()).unwrap()
}

fn canonical(value: &Value) -> Vec<u8> {
    canonical_json::to_vec(value).unwrap()
}

#[test]
fn canonical_bytes_are_exact_and_round_trip_byte_identically() {
    let artifact = spec(42, &[1, 2, 3], -9);
    let bytes = artifact.canonical_json().unwrap();
    let expected = br#"{"base_fixture_id":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","choice_sequence_digest":"26a46fcbf7840f8803ad5baa5205dbc57da380d7ef7fa5077d9de854c3ce6187","classification":{"first_difference":{"kind":"attention_query_post_rope","layer":2,"position":7},"kind":"eligible"},"clean_control":"same_fixture_without_fault","earliest_observable":{"kind":"attention_query_post_rope","layer":2,"position":7},"fault":{"kind":"rope_position","layer":2,"offset":"-9","position":7},"generation":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"seeded_choice_sequence","version":0},"rng":{"algorithm":"rand_chacha::ChaCha8Rng","crate_version":"0.9.0"},"schema":"inferspec.fault-ground-truth","seed":"42","version":0,"visibility":{"instrumented_candidate":"not_established","mathematical_reference":"observation_available","stock_candidate":"not_established"}}"#;
    assert_eq!(bytes, expected);

    let decoded = GroundTruthSpec::from_canonical_json(&bytes).unwrap();
    assert_eq!(decoded.canonical_json().unwrap(), bytes);
    assert_eq!(decoded.seed(), 42);
    assert!(matches!(
        decoded.fault(),
        SemanticFault::RopePosition(fault) if fault.offset() == -9
    ));
    assert_eq!(
        decoded.earliest_observable().layer(),
        decoded.fault().layer()
    );
    assert_eq!(
        decoded.earliest_observable().position(),
        decoded.fault().position()
    );
}

#[test]
fn full_u64_seed_and_i64_min_offset_are_decimal_strings() {
    let artifact = spec(u64::MAX, &[u64::MAX], i64::MIN);
    let bytes = artifact.canonical_json().unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["seed"], json!("18446744073709551615"));
    assert_eq!(json["fault"]["offset"], json!("-9223372036854775808"));

    let decoded = GroundTruthSpec::from_canonical_json(&bytes).unwrap();
    assert_eq!(decoded.seed(), u64::MAX);
    assert!(matches!(
        decoded.fault(),
        SemanticFault::RopePosition(fault) if fault.offset() == i64::MIN
    ));
}

#[test]
fn weight_transposition_has_exact_canonical_shape_and_round_trips() {
    let artifact = transposition_spec(42, &[1, 2, 3]);
    let bytes = artifact.canonical_json().unwrap();
    let expected = br#"{"base_fixture_id":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","choice_sequence_digest":"26a46fcbf7840f8803ad5baa5205dbc57da380d7ef7fa5077d9de854c3ce6187","classification":{"first_difference":{"kind":"attention_query_post_rope","layer":2,"position":7},"kind":"eligible"},"clean_control":"same_fixture_without_fault","earliest_observable":{"kind":"attention_query_post_rope","layer":2,"position":7},"fault":{"kind":"weight_transposition","layer":2,"position":7},"generation":{"identity":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"seeded_choice_sequence","version":0},"rng":{"algorithm":"rand_chacha::ChaCha8Rng","crate_version":"0.9.0"},"schema":"inferspec.fault-ground-truth","seed":"42","version":0,"visibility":{"instrumented_candidate":"not_established","mathematical_reference":"observation_available","stock_candidate":"not_established"}}"#;
    assert_eq!(bytes, expected);
    let decoded = GroundTruthSpec::from_canonical_json(&bytes).unwrap();
    assert_eq!(decoded.canonical_json().unwrap(), bytes);
    assert!(matches!(
        decoded.fault(),
        SemanticFault::WeightTransposition(fault)
            if fault.layer() == 2 && fault.position() == 7
    ));

    let mut irrelevant_offset = value(&artifact);
    irrelevant_offset["fault"]["offset"] = json!("1");
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&irrelevant_offset)).is_err());
}

#[test]
fn key_position_advance_and_mlp_contribution_omission_are_closed_and_exact() {
    let key_advance = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id(),
        KvKeyPositionAdvanceFault::new(2, 7, -1),
        InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(2, 7)),
    )
    .unwrap();
    let key_value = value(&key_advance);
    assert_eq!(key_value["fault"]["kind"], json!("kv_key_position_advance"));
    assert_eq!(key_value["fault"]["offset"], json!("-1"));
    assert_eq!(
        key_value["earliest_observable"]["kind"],
        json!("attention_key_post_rope")
    );
    assert_eq!(
        GroundTruthSpec::from_canonical_json(&key_advance.canonical_json().unwrap())
            .unwrap()
            .canonical_json()
            .unwrap(),
        key_advance.canonical_json().unwrap()
    );

    let omission = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id(),
        MlpOutputContributionOmissionFault::new(2, 7),
        InstanceClassification::eligible(EarliestObservable::block_resid_out(2, 7)),
    )
    .unwrap();
    let omission_value = value(&omission);
    assert_eq!(
        omission_value["fault"]["kind"],
        json!("mlp_output_contribution_omission")
    );
    assert_eq!(
        omission_value["earliest_observable"]["kind"],
        json!("block_resid_out")
    );
    assert!(omission_value["fault"].get("offset").is_none());

    assert!(
        GroundTruthSpec::new(
            generation(),
            42,
            &[1],
            fixture_id(),
            KvKeyPositionAdvanceFault::new(0, 0, 0),
            InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(0, 0)),
        )
        .is_err()
    );
}

#[test]
fn self_only_attention_mask_binds_probability_boundary_and_allows_position_zero_control() {
    let mask = GroundTruthSpec::new(
        generation(),
        42,
        &[1, 2, 3],
        fixture_id(),
        AttentionSelfOnlyMaskFault::new(2, 7),
        InstanceClassification::eligible(EarliestObservable::attention_probabilities(2, 7)),
    )
    .unwrap();
    let mask_value = value(&mask);
    assert_eq!(
        mask_value["fault"]["kind"],
        json!("attention_self_only_mask")
    );
    assert_eq!(
        mask_value["earliest_observable"]["kind"],
        json!("attention_probabilities")
    );
    assert_eq!(
        GroundTruthSpec::from_canonical_json(&mask.canonical_json().unwrap())
            .unwrap()
            .canonical_json()
            .unwrap(),
        mask.canonical_json().unwrap()
    );

    let no_prior_keys = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        AttentionSelfOnlyMaskFault::new(0, 0),
        InstanceClassification::equivalent("selected query has no prior keys").unwrap(),
    )
    .unwrap();
    assert_eq!(no_prior_keys.classification().kind(), "equivalent");
    assert_eq!(no_prior_keys.classification().first_difference(), None);
}

#[test]
fn eligible_records_the_actual_first_difference_and_rejects_impossible_points() {
    let later_key = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        RopePositionFault::new(2, 7, 1),
        InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(2, 7)),
    )
    .unwrap();
    assert_eq!(
        later_key.classification().first_difference(),
        Some(EarliestObservable::attention_key_post_rope(2, 7))
    );

    let wrong_kind = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        WeightTranspositionFault::new(2, 7),
        InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(2, 7)),
    );
    assert!(wrong_kind.is_err());

    let wrong_coordinate = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        RopePositionFault::new(2, 7, 1),
        InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(2, 8)),
    );
    assert!(wrong_coordinate.is_err());
}

#[test]
fn choice_sequence_digest_binds_length_and_order() {
    let first = choice_sequence_digest(&[1, 2, 3]).unwrap();
    let different_value = choice_sequence_digest(&[1, 2, 4]).unwrap();
    let different_length = choice_sequence_digest(&[1, 2, 3, 0]).unwrap();
    assert_ne!(first, different_value);
    assert_ne!(first, different_length);
    assert_eq!(spec(42, &[1, 2, 3], 1).choice_sequence_digest(), first);
}

#[test]
fn wrong_schema_version_unknown_missing_null_and_noncanonical_fail() {
    let base = value(&spec(42, &[1, 2, 3], 1));

    let mut wrong_schema = base.clone();
    wrong_schema["schema"] = json!("inferspec.other");
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&wrong_schema)).is_err());

    let mut wrong_version = base.clone();
    wrong_version["version"] = json!(1);
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&wrong_version)).is_err());

    let mut unknown = base.clone();
    unknown["unexpected"] = json!(true);
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&unknown)).is_err());

    let mut missing = base.clone();
    missing.as_object_mut().unwrap().remove("fault");
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&missing)).is_err());

    let mut null = base.clone();
    null["seed"] = Value::Null;
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&null)).is_err());

    let noncanonical = br#"{ "schema":"inferspec.fault-ground-truth","version":0 }"#;
    assert!(GroundTruthSpec::from_canonical_json(noncanonical).is_err());
    assert!(
        GroundTruthSpec::from_canonical_json(
            br#"{"schema":"inferspec.fault-ground-truth","schema":"inferspec.fault-ground-truth"}"#
        )
        .is_err()
    );
}

#[test]
fn earliest_coordinate_and_visibility_are_closed_and_bound_to_fault() {
    let base = value(&spec(42, &[1, 2, 3], 1));

    let mut mismatched = base.clone();
    mismatched["earliest_observable"]["position"] = json!(8);
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&mismatched)).is_err());

    for field in [
        "mathematical_reference",
        "stock_candidate",
        "instrumented_candidate",
    ] {
        let mut invalid_visibility = base.clone();
        invalid_visibility["visibility"][field] = if field == "mathematical_reference" {
            json!("not_established")
        } else {
            json!("observation_available")
        };
        assert!(GroundTruthSpec::from_canonical_json(&canonical(&invalid_visibility)).is_err());
    }

    let mut wrong_rng = base;
    wrong_rng["rng"]["crate_version"] = json!("0.9.1");
    assert!(GroundTruthSpec::from_canonical_json(&canonical(&wrong_rng)).is_err());
}

#[test]
fn decimal_encodings_and_zero_offset_are_rejected() {
    let base = value(&spec(42, &[1, 2, 3], 1));

    for seed in [json!(""), json!("01"), json!("+1"), json!("-1"), json!(1)] {
        let mut invalid = base.clone();
        invalid["seed"] = seed;
        assert!(GroundTruthSpec::from_canonical_json(&canonical(&invalid)).is_err());
    }
    for offset in [json!("0"), json!("-0"), json!("01"), json!("+1"), json!(1)] {
        let mut invalid = base.clone();
        invalid["fault"]["offset"] = offset;
        assert!(GroundTruthSpec::from_canonical_json(&canonical(&invalid)).is_err());
    }
}

#[test]
fn all_classifications_round_trip_and_reasons_are_bounded_printable_ascii() {
    let eligible = spec(42, &[1], 1);
    let equivalent = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        RopePositionFault::new(0, 0, 1),
        InstanceClassification::equivalent("observationally invariant").unwrap(),
    )
    .unwrap();
    let non_triggered = GroundTruthSpec::new(
        generation(),
        42,
        &[1],
        fixture_id(),
        RopePositionFault::new(0, 0, 1),
        InstanceClassification::non_triggered("target path was not evaluated").unwrap(),
    )
    .unwrap();

    for artifact in [eligible, equivalent, non_triggered] {
        let bytes = artifact.canonical_json().unwrap();
        let decoded = GroundTruthSpec::from_canonical_json(&bytes).unwrap();
        assert_eq!(decoded.canonical_json().unwrap(), bytes);
    }
    assert!(InstanceClassification::equivalent("").is_err());
    assert!(InstanceClassification::non_triggered("x".repeat(257)).is_err());
    assert!(InstanceClassification::equivalent("line\nfeed").is_err());
    assert!(InstanceClassification::non_triggered("é").is_err());
    assert!(InstanceClassification::equivalent(" ".repeat(256)).is_ok());
}

#[test]
fn classification_and_visibility_are_descriptive_not_policy_or_verdict_apis() {
    let artifact = spec(42, &[1], 1);
    assert!(artifact.classification().is_eligible());
    assert_eq!(
        artifact.visibility().mathematical_reference().as_str(),
        "observation_available"
    );
    assert_eq!(
        artifact.visibility().stock_candidate().as_str(),
        "not_established"
    );
    assert_eq!(
        artifact.visibility().instrumented_candidate().as_str(),
        "not_established"
    );
    assert_ne!(
        artifact.canonical_digest().unwrap(),
        BlobDigest::digest(b"verdict")
    );
}
