//! Contract tests for the policy-inert comparison-calibration schema.

use std::str::FromStr;

use inferspec_schema::canonical_json;
use inferspec_schema::{
    BlobDigest, BuildIdentity, ComparisonCalibrationEntry, ComparisonCalibrationError,
    ComparisonCalibrationSpec, ComparisonComputePath, ComparisonComputePathInput,
    ComparisonMetrics, ComparisonSubject, ComparisonWorkload, ExactF64, ExclusionReason,
    FullRangeU64, GeneratorKind, IntendedArm, MarginMetric, NormMetric, PairRelation,
    PreregisteredCalibrationRosterV0, ProfileId, RunId, SqnrMetric, TopKMetric, UnavailableReason,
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

/// Builds a `RunId` whose canonical bytes encode the seed as a decimal string,
/// so full-range `u64` seeds (including `u64::MAX`) stay inside the I-JSON
/// safe-integer range.
fn run_id_for_seed(seed: u64) -> RunId {
    let bytes = canonical_json::to_vec(&json!({"run": seed.to_string()})).unwrap();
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

// ---------------------------------------------------------------------------
// Preregistered v0 roster wrapper (WP-01 defects #2 and #6).
// ---------------------------------------------------------------------------

const SCALAR_REFERENCE: &str =
    "inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats";
const CANDLE_STOCK: &str = "inferspec.candle-0_11_0-stock-cpu.v1";

/// A scalar-reference subject with the roster's three serialized repetitions.
fn ref_subject(seed: u64) -> ComparisonSubject {
    let run_id = run_id_for_seed(seed);
    ComparisonSubject::new(
        SCALAR_REFERENCE,
        digest(),
        vec![run_id, run_id, run_id],
        BuildIdentity::recorded(digest()),
    )
    .unwrap()
}

/// A Candle candidate subject with the roster's three serialized repetitions.
fn candle_subject(seed: u64) -> ComparisonSubject {
    let run_id = run_id_for_seed(seed);
    ComparisonSubject::new(
        CANDLE_STOCK,
        digest(),
        vec![run_id, run_id, run_id],
        BuildIdentity::recorded(digest()),
    )
    .unwrap()
}

/// An empirical workload bound to one of the preregistered seeds.
fn seeded_workload(seed: u64) -> ComparisonWorkload {
    ComparisonWorkload::empirical(
        inferspec_schema::GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: digest(),
        },
        FullRangeU64::new(seed),
        digest(),
        inferspec_schema::FixtureId::from_str(DIGEST).unwrap(),
        digest(),
        profile(),
    )
    .unwrap()
}

/// A constructed workload carrying exact binary64 vector bits.
fn vector_workload(values: &[f64]) -> ComparisonWorkload {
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

/// A reviewed common compute path bound to one empirical workload identity.
fn path_for(workload: &ComparisonWorkload, implementation: &str) -> ComparisonComputePath {
    ComparisonComputePath::new(ComparisonComputePathInput {
        workload_id: workload.identity().unwrap(),
        implementation_id: implementation.to_owned(),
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
    .unwrap()
}

/// The complete 38-slot preregistered v0 roster, all slots included.
fn same_engine_entries() -> Vec<ComparisonCalibrationEntry> {
    let same_engine_seeds = [0u64, 1, 2, 3, 4, 5, 6, 7, 42, 123, 999, u64::MAX];
    same_engine_seeds
        .iter()
        .enumerate()
        .map(|(ordinal, &seed)| {
            ComparisonCalibrationEntry::same_engine_repetition(
                ordinal as u64,
                seeded_workload(seed),
                ref_subject(seed),
                metrics(),
            )
            .unwrap()
        })
        .collect()
}

fn same_compute_path_entries() -> Vec<ComparisonCalibrationEntry> {
    let same_engine_seeds = [0u64, 1, 2, 3, 4, 5, 6, 7, 42, 123, 999, u64::MAX];
    same_engine_seeds
        .iter()
        .enumerate()
        .map(|(slot, &seed)| {
            let ordinal = 12 + slot;
            let workload = seeded_workload(seed);
            ComparisonCalibrationEntry::same_compute_path_control(
                ordinal as u64,
                workload.clone(),
                path_for(&workload, SCALAR_REFERENCE),
                ref_subject(seed),
                ref_subject(seed),
                metrics(),
            )
            .unwrap()
        })
        .collect()
}

fn exact_tie_entries() -> Vec<ComparisonCalibrationEntry> {
    let exact_tie_vectors: &[&[f64]] =
        &[&[1.0, 1.0, 1.0], &[2.0, 0.0, 2.0, 1.0], &[0.0, -0.0, -1.0]];
    let exact_tie_tied: &[Vec<u32>] = &[vec![0, 1, 2], vec![0, 2], vec![0, 1]];
    exact_tie_vectors
        .iter()
        .zip(exact_tie_tied.iter())
        .enumerate()
        .map(|(slot, (values, tied))| {
            ComparisonCalibrationEntry::exact_tie_control(
                (24 + slot) as u64,
                vector_workload(values),
                tied.clone(),
                0,
                2,
            )
            .unwrap()
        })
        .collect()
}

fn valid_roster() -> Vec<ComparisonCalibrationEntry> {
    let mut entries = Vec::with_capacity(38);
    // Ordinals 0–11: same-engine repeatability.
    entries.extend(same_engine_entries());
    // Ordinals 12–23: same-compute-path pairs for the same workloads.
    entries.extend(same_compute_path_entries());
    // Ordinals 24–26: three exact-tie controls.
    entries.extend(exact_tie_entries());
    // Ordinals 27–32: six near-tie controls in family/gap order. Each vector
    // places the winner and runner-up at their token IDs (0 and 1), then the
    // third value at token ID 2.
    let one_bits = ExactF64::from_f64(1.0).unwrap().bits();
    let below = |steps: u64| ExactF64::from_bits(one_bits - steps).unwrap();
    let zero = ExactF64::from_f64(0.0).unwrap();
    let top = ExactF64::from_bits(one_bits).unwrap();
    let near_tie_defs: &[(u64, u32, u32)] = &[
        (1, 0, 1),
        (4, 0, 1),
        (256, 0, 1),
        (1, 1, 0),
        (4, 1, 0),
        (256, 1, 0),
    ];
    for (slot, &(steps, win_id, run_id)) in near_tie_defs.iter().enumerate() {
        let ordinal = 27 + slot;
        let runner = below(steps);
        let margin = ExactF64::from_f64(top.value() - runner.value()).unwrap();
        let mut values = [zero, zero, zero];
        values[win_id as usize] = top;
        values[run_id as usize] = runner;
        entries.push(
            ComparisonCalibrationEntry::constructed_near_tie_control(
                ordinal as u64,
                vector_workload(&[values[0].value(), values[1].value(), values[2].value()]),
                win_id,
                run_id,
                margin,
                2,
            )
            .unwrap(),
        );
    }
    // Ordinals 33–37: clean cross-implementation pairs for seeds 0..4.
    for (slot, &seed) in [0u64, 1, 2, 3, 4].iter().enumerate() {
        let ordinal = 33 + slot;
        let workload = seeded_workload(seed);
        entries.push(
            ComparisonCalibrationEntry::clean_cross_implementation_control(
                ordinal as u64,
                workload,
                ref_subject(seed),
                candle_subject(seed),
                metrics(),
            )
            .unwrap(),
        );
    }
    assert_eq!(entries.len(), 38);
    entries
}

#[test]
fn complete_roster_accepts_exactly_thirty_eight_slots() {
    let spec = ComparisonCalibrationSpec::new(valid_roster()).unwrap();
    let roster = PreregisteredCalibrationRosterV0::from_spec(&spec).unwrap();
    let bytes = spec.canonical_json().unwrap();
    assert_eq!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::from_canonical_json(&bytes).unwrap()
        )
        .unwrap()
        .identity()
        .unwrap(),
        roster.identity().unwrap()
    );
}

#[test]
fn complete_roster_rejects_thirty_seven_and_thirty_nine_slots() {
    let mut short = valid_roster();
    short.remove(37);
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(short).unwrap()
        )
        .is_err()
    );
    let mut long = valid_roster();
    long.push(ComparisonCalibrationEntry::excluded(
        38,
        IntendedArm::SameEngineRepetition,
        ExclusionReason::Timeout,
    ));
    let spec = ComparisonCalibrationSpec::new(long).unwrap();
    assert!(PreregisteredCalibrationRosterV0::from_spec(&spec).is_err());
}

#[test]
fn complete_roster_rejects_reordered_duplicated_and_missing_slots() {
    // Reorder: put seed 1's same-engine content at ordinal 0 and seed 0's
    // content at ordinal 1, keeping the ordinals consecutive so the spec is
    // valid but the roster slot-to-seed binding breaks.
    let mut reordered = valid_roster();
    let workload_0 = seeded_workload(0);
    let workload_1 = seeded_workload(1);
    reordered[0] = ComparisonCalibrationEntry::same_engine_repetition(
        0,
        workload_1,
        ref_subject(1),
        metrics(),
    )
    .unwrap();
    reordered[1] = ComparisonCalibrationEntry::same_engine_repetition(
        1,
        workload_0,
        ref_subject(0),
        metrics(),
    )
    .unwrap();
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(reordered).unwrap()
        )
        .is_err()
    );
    // Duplicate: replace slot 11 with a copy of slot 0's entry but keep the
    // ordinal, so the seed at ordinal 11 becomes 0 instead of u64::MAX.
    let mut duplicated = valid_roster();
    // Re-emit the same-engine entry at ordinal 11 with seed 0, so seed 0
    // appears twice and the u64::MAX seed is missing.
    let workload = seeded_workload(0);
    duplicated[11] =
        ComparisonCalibrationEntry::same_engine_repetition(11, workload, ref_subject(0), metrics())
            .unwrap();
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(duplicated).unwrap()
        )
        .is_err()
    );
    // Missing arm type: put an exact-tie control at ordinal 0.
    let mut wrong_arm = valid_roster();
    wrong_arm[0] = ComparisonCalibrationEntry::exact_tie_control(
        0,
        vector_workload(&[1.0, 1.0, 1.0]),
        vec![0, 1, 2],
        0,
        2,
    )
    .unwrap();
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(wrong_arm).unwrap()
        )
        .is_err()
    );
}

#[test]
fn complete_roster_rejects_every_seed_mutation_including_max_minus_one() {
    for (slot, &seed) in [0u64, 1, 2, 3, 4, 5, 6, 7, 42, 123, 999, u64::MAX]
        .iter()
        .enumerate()
    {
        let mutated = if seed == 0 { 1 } else { seed - 1 };
        let mut roster = valid_roster();
        let workload = seeded_workload(mutated);
        roster[slot] = ComparisonCalibrationEntry::same_engine_repetition(
            slot as u64,
            workload,
            ref_subject(mutated),
            metrics(),
        )
        .unwrap();
        assert!(
            PreregisteredCalibrationRosterV0::from_spec(
                &ComparisonCalibrationSpec::new(roster).unwrap()
            )
            .is_err(),
            "seed mutation at slot {slot} ({seed} -> {mutated}) must be rejected"
        );
    }
    // Specifically u64::MAX - 1 at the u64::MAX slot (ordinal 11).
    let mut roster = valid_roster();
    let workload = seeded_workload(u64::MAX - 1);
    roster[11] = ComparisonCalibrationEntry::same_engine_repetition(
        11,
        workload,
        ref_subject(u64::MAX - 1),
        metrics(),
    )
    .unwrap();
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(roster).unwrap()
        )
        .is_err()
    );
}

#[test]
fn complete_roster_rejects_wrong_repetition_count() {
    let mut roster = valid_roster();
    let workload = seeded_workload(0);
    let two_run_subject = ComparisonSubject::new(
        SCALAR_REFERENCE,
        digest(),
        vec![run(0), run(0)],
        BuildIdentity::recorded(digest()),
    )
    .unwrap();
    roster[0] =
        ComparisonCalibrationEntry::same_engine_repetition(0, workload, two_run_subject, metrics())
            .unwrap();
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(roster).unwrap()
        )
        .is_err()
    );
}

#[test]
fn complete_roster_rejects_exclusion_with_wrong_intended_arm_for_its_ordinal() {
    let mut roster = valid_roster();
    // Ordinal 0 expects SameEngineRepetition; name a different arm.
    roster[0] = ComparisonCalibrationEntry::excluded(
        0,
        IntendedArm::ExactTieControl,
        ExclusionReason::Timeout,
    );
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(roster).unwrap()
        )
        .is_err()
    );
}

#[test]
fn complete_roster_rejects_excluded_constructed_mechanics_slots() {
    // Ordinals 24–32 are constructed mechanics and must never be excluded.
    for slot in 24_usize..=32 {
        let mut roster = valid_roster();
        roster[slot] = ComparisonCalibrationEntry::excluded(
            slot as u64,
            IntendedArm::ExactTieControl,
            ExclusionReason::Timeout,
        );
        assert!(
            PreregisteredCalibrationRosterV0::from_spec(
                &ComparisonCalibrationSpec::new(roster).unwrap()
            )
            .is_err(),
            "constructed mechanics slot {slot} must not be excludable"
        );
    }
}

#[test]
fn complete_roster_accepts_infrastructural_exclusions_with_matching_arm() {
    // Same-engine slot 0 may be excluded for an infrastructure reason with the
    // matching intended arm.
    let mut roster = valid_roster();
    roster[0] = ComparisonCalibrationEntry::excluded(
        0,
        IntendedArm::SameEngineRepetition,
        ExclusionReason::Timeout,
    );
    assert!(
        PreregisteredCalibrationRosterV0::from_spec(
            &ComparisonCalibrationSpec::new(roster).unwrap()
        )
        .is_ok()
    );
}

#[test]
fn pair_relation_classifies_complete_sequences_not_just_the_first_element() {
    let same_first: Vec<RunId> = vec![run(1), run(2), run(3)];
    let diverge_later: Vec<RunId> = vec![run(1), run(2), run(4)];
    let left = ComparisonSubject::new(
        SCALAR_REFERENCE,
        digest(),
        same_first,
        BuildIdentity::recorded(digest()),
    )
    .unwrap();
    let right = ComparisonSubject::new(
        SCALAR_REFERENCE,
        digest(),
        diverge_later,
        BuildIdentity::recorded(digest()),
    )
    .unwrap();
    assert_eq!(PairRelation::derive(&left, &right), PairRelation::Different);
    // And a length difference classifies different too.
    let shorter = ComparisonSubject::new(
        SCALAR_REFERENCE,
        digest(),
        vec![run(1), run(2)],
        BuildIdentity::recorded(digest()),
    )
    .unwrap();
    assert_eq!(
        PairRelation::derive(&left, &shorter),
        PairRelation::Different
    );
}

#[test]
fn top_k_rejects_lists_shorter_or_longer_than_k_and_duplicate_ids() {
    assert!(TopKMetric::new(2, vec![0], vec![0, 1]).is_err());
    assert!(TopKMetric::new(2, vec![0, 1], vec![0]).is_err());
    assert!(TopKMetric::new(2, vec![0, 0], vec![0, 1]).is_err());
    assert!(TopKMetric::new(2, vec![0, 1], vec![1, 1]).is_err());
    assert!(TopKMetric::from_counts(2, vec![0, 1], vec![0, 1], 1, 2).is_err());
}

#[test]
fn near_tie_rejects_equal_maxima_as_an_exact_tie_not_a_near_tie() {
    // Two tokens tied for the maximum value: this is an exact tie, and a
    // near-tie record claiming token 0 as winner must be rejected.
    let workload = vector_workload(&[1.0, 1.0, 0.0]);
    assert!(
        ComparisonCalibrationEntry::constructed_near_tie_control(
            0,
            workload,
            0,
            1,
            ExactF64::from_f64(0.0).unwrap(),
            2,
        )
        .is_err()
    );
    // Equal maxima at a lower index than the stated winner must also reject.
    let workload = vector_workload(&[2.0, 2.0, 1.0]);
    assert!(
        ComparisonCalibrationEntry::constructed_near_tie_control(
            0,
            workload,
            1,
            2,
            ExactF64::from_f64(1.0).unwrap(),
            2,
        )
        .is_err()
    );
}

#[test]
fn exact_tie_selects_the_lowest_tied_token_id_as_winner() {
    let workload = vector_workload(&[0.0, -0.0, -1.0]);
    assert!(ComparisonCalibrationEntry::exact_tie_control(0, workload, vec![0, 1], 0, 2).is_ok());
    // A higher tied token ID as winner is rejected.
    let workload = vector_workload(&[0.0, -0.0, -1.0]);
    assert!(ComparisonCalibrationEntry::exact_tie_control(0, workload, vec![0, 1], 1, 2).is_err());
}
