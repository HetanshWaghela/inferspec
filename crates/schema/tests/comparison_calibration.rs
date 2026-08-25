//! Contract tests for the policy-inert comparison-calibration schema.

use std::str::FromStr;

use inferspec_schema::canonical_json;
use inferspec_schema::{
    BlobDigest, BuildIdentity, ComparisonCalibrationEntry, ComparisonCalibrationError,
    ComparisonCalibrationSpec, ComparisonComputePath, ComparisonComputePathInput,
    ComparisonMetrics, ComparisonSubject, ComparisonWorkload, ExactF64, ExclusionReason,
    FullRangeU64, GeneratorKind, IntendedArm, MarginMetric, NormMetric, PairRelation, ProfileId,
    RunId, SqnrMetric, TopKMetric, UnavailableReason,
};
use serde_json::{Value, json};

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn digest() -> BlobDigest {
    BlobDigest::from_str(DIGEST).unwrap()
}

fn profile() -> ProfileId {
    ProfileId::from_str(DIGEST).unwrap()
}

fn run(suffix: u64) -> RunId {
    let bytes = canonical_json::to_vec(&json!({"run": suffix})).unwrap();
    RunId::from_canonical_bytes(&bytes).unwrap()
}

fn empirical() -> ComparisonWorkload {
    ComparisonWorkload::empirical(
        inferspec_schema::GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: digest(),
        },
        FullRangeU64::new(u64::MAX),
        digest(),
        inferspec_schema::FixtureId::from_str(DIGEST).unwrap(),
        digest(),
        profile(),
    )
    .unwrap()
}

fn constructed(values: &[f64]) -> ComparisonWorkload {
    ComparisonWorkload::constructed(
        "control.v0",
        values
            .iter()
            .map(|value| ExactF64::from_f64(*value).unwrap())
            .collect(),
        profile(),
    )
    .unwrap()
}

fn subject(implementation: &str, build: BuildIdentity, offset: u64) -> ComparisonSubject {
    ComparisonSubject::new(
        implementation,
        digest(),
        vec![run(offset), run(offset + 1), run(offset + 2)],
        build,
    )
    .unwrap()
}

fn stable_subject(implementation: &str, build: BuildIdentity, run_id: RunId) -> ComparisonSubject {
    ComparisonSubject::new(implementation, digest(), vec![run_id; 3], build).unwrap()
}

fn metrics() -> ComparisonMetrics {
    ComparisonMetrics::new(
        NormMetric::Finite(ExactF64::from_f64(2.0).unwrap()),
        NormMetric::Finite(ExactF64::from_f64(1.0).unwrap()),
        SqnrMetric::Undefined,
        MarginMetric::NoCompetitor,
        MarginMetric::NoCompetitor,
        TopKMetric::new(2, vec![1, 2], vec![1, 3]).unwrap(),
    )
    .unwrap()
}

fn all_arms() -> Vec<ComparisonCalibrationEntry> {
    let empirical = empirical();
    let left = stable_subject("reference.v0", BuildIdentity::recorded(digest()), run(1));
    let right = stable_subject("reference.v0", BuildIdentity::recorded(digest()), run(1));
    let path = ComparisonComputePath::new(ComparisonComputePathInput {
        workload_id: empirical.identity().unwrap(),
        implementation_id: "reference.v0".to_owned(),
        adapter_id: "adapter.v0".to_owned(),
        evaluator_id: "evaluator.v0".to_owned(),
        reviewed_execution_profile_id: "reference.scalar.v0".to_owned(),
        target: "aarch64-apple-darwin".to_owned(),
        requested_isa: "generic".to_owned(),
        backend: "scalar".to_owned(),
        device: "cpu".to_owned(),
        dtype: "f64".to_owned(),
        dispatch_requirements: "static".to_owned(),
        floating_point_requirements: "rne-no-fma".to_owned(),
        logical_observation_path: "final-logits".to_owned(),
    })
    .unwrap();
    vec![
        ComparisonCalibrationEntry::same_engine_repetition(
            0,
            empirical.clone(),
            subject(
                "reference.v0",
                BuildIdentity::unavailable(UnavailableReason::NotAudited),
                1,
            ),
            metrics(),
        )
        .unwrap(),
        ComparisonCalibrationEntry::same_compute_path_control(
            1,
            empirical.clone(),
            path,
            left.clone(),
            right.clone(),
            metrics(),
        )
        .unwrap(),
        ComparisonCalibrationEntry::exact_tie_control(
            2,
            constructed(&[0.0, -0.0, -1.0]),
            vec![0, 1],
            0,
            2,
        )
        .unwrap(),
        ComparisonCalibrationEntry::constructed_near_tie_control(
            3,
            constructed(&[1.0, 0.5, 0.0]),
            0,
            1,
            ExactF64::from_f64(0.5).unwrap(),
            2,
        )
        .unwrap(),
        ComparisonCalibrationEntry::clean_cross_implementation_control(
            4,
            empirical,
            left,
            stable_subject("candle.v0", BuildIdentity::recorded(digest()), run(4)),
            metrics(),
        )
        .unwrap(),
        ComparisonCalibrationEntry::excluded(
            5,
            IntendedArm::CleanCrossImplementationControl,
            ExclusionReason::UnavailableProvenance,
        ),
    ]
}

#[test]
fn every_closed_arm_round_trips_and_has_no_decision_fields() {
    let spec = ComparisonCalibrationSpec::new(all_arms()).unwrap();
    let bytes = spec.canonical_json().unwrap();
    let text = String::from_utf8(bytes.clone()).unwrap();
    for forbidden in [
        "threshold",
        "tolerance",
        "verdict",
        "pass",
        "fail",
        "conformance",
        "suspect",
        "policy",
        "equivalence",
    ] {
        assert!(
            !text.contains(forbidden),
            "found prohibited field {forbidden}"
        );
    }
    assert_eq!(
        ComparisonCalibrationSpec::from_canonical_json(&bytes)
            .unwrap()
            .canonical_json()
            .unwrap(),
        bytes
    );
}

#[test]
fn identities_are_deterministic_and_domain_separated() {
    let workload = empirical();
    let bytes = workload.canonical_json().unwrap();
    let workload_id = workload.identity().unwrap();
    assert_eq!(
        workload_id,
        inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&bytes).unwrap()
    );
    let spec = ComparisonCalibrationSpec::new(vec![ComparisonCalibrationEntry::excluded(
        0,
        IntendedArm::SameEngineRepetition,
        ExclusionReason::Timeout,
    )])
    .unwrap();
    assert_ne!(workload_id.as_bytes(), spec.identity().unwrap().as_bytes());
}

#[test]
fn unsafe_seed_bits_and_nonfinite_values_are_rejected() {
    assert!(FullRangeU64::parse("01").is_err());
    assert!(FullRangeU64::parse("18446744073709551616").is_err());
    assert!(ExactF64::parse_bits("7ff0000000000000").is_err());
    assert!(ExactF64::parse_bits("7ff8000000000000").is_err());
    assert!(ExactF64::parse_bits("ABCDEF0123456789").is_err());
}

#[test]
fn repetition_and_metric_semantic_bounds_are_enforced() {
    assert!(
        ComparisonSubject::new(
            "reference.v0",
            digest(),
            vec![run(1)],
            BuildIdentity::unavailable(UnavailableReason::NotAudited),
        )
        .is_err()
    );
    let negative = ExactF64::from_f64(-1.0).unwrap();
    let negative_zero = ExactF64::from_f64(-0.0).unwrap();
    for (norm, margin) in [
        (NormMetric::Finite(negative), MarginMetric::NoCompetitor),
        (
            NormMetric::Finite(negative_zero),
            MarginMetric::NoCompetitor,
        ),
        (
            NormMetric::Finite(ExactF64::from_f64(0.0).unwrap()),
            MarginMetric::Finite(negative),
        ),
    ] {
        assert!(
            ComparisonMetrics::new(
                norm,
                NormMetric::Finite(ExactF64::from_f64(0.0).unwrap()),
                SqnrMetric::Undefined,
                margin,
                MarginMetric::NoCompetitor,
                TopKMetric::new(1, vec![0], vec![0]).unwrap(),
            )
            .is_err()
        );
    }
    assert!(TopKMetric::new(6, vec![0; 100_000], vec![0; 100_000]).is_err());
}

#[test]
fn exact_tie_uses_numeric_signed_zero_and_validates_winner() {
    let workload = constructed(&[0.0, -0.0, -1.0]);
    assert!(
        ComparisonCalibrationEntry::exact_tie_control(0, workload.clone(), vec![0, 1], 0, 2)
            .is_ok()
    );
    assert!(ComparisonCalibrationEntry::exact_tie_control(0, workload, vec![0, 1], 1, 2).is_err());
    assert!(
        ComparisonCalibrationEntry::exact_tie_control(
            0,
            constructed(&[0.0, 1.0, 0.0]),
            vec![0, 2],
            0,
            2,
        )
        .is_err()
    );
}

#[test]
fn near_tie_recomputes_exact_margin_and_pair_relation_is_run_id_based() {
    let workload = constructed(&[1.0, 0.5, 0.0]);
    assert!(
        ComparisonCalibrationEntry::constructed_near_tie_control(
            0,
            workload.clone(),
            0,
            1,
            ExactF64::from_f64(0.5).unwrap(),
            2,
        )
        .is_ok()
    );
    assert!(
        ComparisonCalibrationEntry::constructed_near_tie_control(
            0,
            workload,
            0,
            1,
            ExactF64::from_f64(0.25).unwrap(),
            2,
        )
        .is_err()
    );
    let left = stable_subject("reference.v0", BuildIdentity::recorded(digest()), run(10));
    let right = stable_subject("reference.v0", BuildIdentity::recorded(digest()), run(10));
    assert_eq!(
        PairRelation::derive(&left, &right),
        PairRelation::ExactEqual
    );
    let different = stable_subject("reference.v0", BuildIdentity::recorded(digest()), run(20));
    assert_eq!(
        PairRelation::derive(&left, &different),
        PairRelation::Different
    );
}

#[test]
fn repeated_run_ids_are_valid_same_engine_evidence_but_pairs_need_stability() {
    let repeated = stable_subject(
        "reference.v0",
        BuildIdentity::unavailable(UnavailableReason::NotAudited),
        run(30),
    );
    assert_eq!(repeated.distinct_output_count(), 1);
    let distinct = subject(
        "reference.v0",
        BuildIdentity::unavailable(UnavailableReason::NotAudited),
        30,
    );
    assert_eq!(distinct.distinct_output_count(), 3);
    assert!(
        ComparisonCalibrationEntry::same_compute_path_control(
            0,
            empirical(),
            ComparisonComputePath::new(ComparisonComputePathInput {
                workload_id: empirical().identity().unwrap(),
                implementation_id: "reference.v0".to_owned(),
                adapter_id: "adapter.v0".to_owned(),
                evaluator_id: "evaluator.v0".to_owned(),
                reviewed_execution_profile_id: "reference.scalar.v0".to_owned(),
                target: "aarch64-apple-darwin".to_owned(),
                requested_isa: "generic".to_owned(),
                backend: "scalar".to_owned(),
                device: "cpu".to_owned(),
                dtype: "f64".to_owned(),
                dispatch_requirements: "static".to_owned(),
                floating_point_requirements: "rne-no-fma".to_owned(),
                logical_observation_path: "final-logits".to_owned(),
            })
            .unwrap(),
            repeated,
            subject("reference.v0", BuildIdentity::recorded(digest()), 30),
            metrics(),
        )
        .is_err()
    );
}

#[test]
fn malformed_structure_and_semantic_tampering_fail() {
    let spec = ComparisonCalibrationSpec::new(vec![ComparisonCalibrationEntry::excluded(
        0,
        IntendedArm::SameEngineRepetition,
        ExclusionReason::Timeout,
    )])
    .unwrap();
    let bytes = spec.canonical_json().unwrap();
    let mut value: Value = serde_json::from_slice(&bytes).unwrap();
    value["unknown"] = json!(true);
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&canonical_json::to_vec(&value).unwrap()),
        Err(ComparisonCalibrationError::CanonicalJson(_))
    ));
    let mut wrong = serde_json::from_slice::<Value>(&bytes).unwrap();
    wrong["entries"][0]["ordinal"] = json!(1);
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&canonical_json::to_vec(&wrong).unwrap()),
        Err(ComparisonCalibrationError::Invalid(_))
    ));
    let mut noncanonical = bytes.clone();
    noncanonical.push(b' ');
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&noncanonical),
        Err(ComparisonCalibrationError::CanonicalJson(_))
    ));

    let mut missing = serde_json::from_slice::<Value>(&bytes).unwrap();
    missing.as_object_mut().unwrap().remove("schema");
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&canonical_json::to_vec(&missing).unwrap()),
        Err(ComparisonCalibrationError::CanonicalJson(_))
    ));
    let mut null = serde_json::from_slice::<Value>(&bytes).unwrap();
    null["schema"] = Value::Null;
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&canonical_json::to_vec(&null).unwrap()),
        Err(ComparisonCalibrationError::CanonicalJson(_))
    ));

    let duplicate = String::from_utf8(bytes.clone()).unwrap().replacen(
        '{',
        r#"{"schema":"inferspec.comparison-calibration","#,
        1,
    );
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(duplicate.as_bytes()),
        Err(ComparisonCalibrationError::CanonicalJson(_))
    ));

    let oversized = vec![b' '; canonical_json::MAX_CANONICAL_JSON_BYTES + 1];
    assert!(matches!(
        ComparisonCalibrationSpec::from_canonical_json(&oversized),
        Err(ComparisonCalibrationError::CanonicalJson(
            canonical_json::CanonicalJsonError::InputTooLarge
        ))
    ));
}
