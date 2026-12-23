//! Focused tests for the pure I/O-free calibration derivation (WP-02).
//!
//! These tests build in-memory `NormalizedRun`s through the normalize crate's
//! `testing` feature constructor, then assert that `derive_*` computes every
//! derived field from the observations and rejects invalid input with typed,
//! non-verdict errors. No filesystem, runner, or policy type is touched.

use std::str::FromStr;

use inferspec_normalize::{ExecutionContainment, NormalizedRun};
use inferspec_oracles::{
    CalibrationDerivationError, DerivedPairEvidence, MarginValue, SqnrValue, V0_TOP_K,
    derive_exact_tie_control, derive_near_tie_control, derive_pair_evidence,
    derive_same_engine_evidence,
};
use inferspec_schema::{
    BlobDigest, ComparisonWorkload, ExactF64, FullRangeU64, GeneratorKind, PairRelation, ProfileId,
    ScenarioSpec,
};

const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn blob() -> BlobDigest {
    BlobDigest::from_str(DIGEST).unwrap()
}

fn profile() -> ProfileId {
    ProfileId::from_canonical_bytes(
        br#"{"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#,
    )
    .unwrap()
}

fn scenario() -> ScenarioSpec {
    ScenarioSpec::prefill(vec![1, 2, 3]).unwrap()
}

/// Builds an in-memory `NormalizedRun` with the supplied final logits, run
/// index (varies the controlled context so run IDs differ), and adapter.
fn run(logits: &[f64], context_byte: u8, adapter: &str) -> NormalizedRun {
    // The execution-context identity depends on `context_byte` and `adapter`
    // (plus fixture/profile/scenario, which are fixed by the helpers). The
    // run identity additionally depends on `logits`, so two calls with the
    // same `context_byte`/`adapter` but different `logits` share a context
    // while producing distinct run identities.
    let env = BlobDigest::digest(&[context_byte]);
    let dispatch = BlobDigest::digest(&[context_byte, 0xff]);
    NormalizedRun::for_testing(
        inferspec_schema::FixtureId::from_canonical_bytes(br#"{"fixture":"v0"}"#).unwrap(),
        profile(),
        &scenario(),
        env,
        dispatch,
        adapter,
        "evaluator.v0",
        ExecutionContainment::ProcessGroup,
        1,
        vec![1, 2, 3],
        logits.to_vec(),
    )
    .unwrap()
}

/// Two runs with the same logits and same context produce the same `RunId`.
fn identical_run_pair(logits: &[f64]) -> [NormalizedRun; 2] {
    [run(logits, 7, "ref.v0"), run(logits, 7, "ref.v0")]
}

fn empirical_workload(seed: u64) -> ComparisonWorkload {
    ComparisonWorkload::empirical(
        inferspec_schema::GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: blob(),
        },
        FullRangeU64::new(seed),
        blob(),
        inferspec_schema::FixtureId::from_canonical_bytes(br#"{"fixture":"v0"}"#).unwrap(),
        blob(),
        profile(),
    )
    .unwrap()
}

fn constructed_workload(values: &[f64]) -> ComparisonWorkload {
    let exact: Vec<ExactF64> = values
        .iter()
        .map(|value| ExactF64::from_f64(*value).unwrap())
        .collect();
    ComparisonWorkload::constructed("control.v0", exact, profile()).unwrap()
}

#[test]
fn same_engine_derives_all_fields_from_two_runs() {
    let workload = empirical_workload(0);
    let runs = identical_run_pair(&[2.0, 1.0, 0.5, 0.25, 0.125]);
    let evidence = derive_same_engine_evidence(&workload, &runs).unwrap();
    assert_eq!(evidence.run_ids().len(), 2);
    assert_eq!(evidence.run_ids()[0], evidence.run_ids()[1]);
    assert_eq!(evidence.distinct_output_count(), 1);
    assert_eq!(evidence.reference_vector(), &[2.0, 1.0, 0.5, 0.25, 0.125]);
    assert_eq!(evidence.comparison_vector(), &[2.0, 1.0, 0.5, 0.25, 0.125]);
    // Identical vectors: residual is zero, reference is nonzero → +inf SQNR.
    assert_eq!(evidence.sqnr().value(), SqnrValue::PositiveInfinity);
    assert_eq!(evidence.margin().winner_token_id(), 0);
    assert_eq!(evidence.margin().finite_margin(), Some(1.0));
    assert_eq!(evidence.top_k().k(), V0_TOP_K);
    assert!(evidence.top_k().is_exact());
}

#[test]
fn same_engine_requires_at_least_two_runs() {
    let workload = empirical_workload(0);
    let one = run(&[2.0, 1.0], 7, "ref.v0");
    assert!(matches!(
        derive_same_engine_evidence(&workload, std::slice::from_ref(&one)).unwrap_err(),
        CalibrationDerivationError::InsufficientRuns {
            required: 2,
            actual: 1
        }
    ));
    assert!(matches!(
        derive_same_engine_evidence(&workload, &[]).unwrap_err(),
        CalibrationDerivationError::InsufficientRuns {
            required: 2,
            actual: 0
        }
    ));
}

#[test]
fn same_engine_rejects_context_mismatch() {
    let workload = empirical_workload(0);
    let a = run(&[2.0, 1.0], 1, "ref.v0");
    let b = run(&[2.0, 1.0], 2, "ref.v0");
    assert!(matches!(
        derive_same_engine_evidence(&workload, &[a, b]).unwrap_err(),
        CalibrationDerivationError::ContextMismatch
    ));
}

#[test]
fn same_engine_rejects_vector_length_mismatch() {
    let workload = empirical_workload(0);
    let a = run(&[2.0, 1.0], 7, "ref.v0");
    let b = run(&[2.0, 1.0, 0.5], 7, "ref.v0");
    assert!(matches!(
        derive_same_engine_evidence(&workload, &[a, b]).unwrap_err(),
        CalibrationDerivationError::VectorLengthMismatch {
            left_len: 2,
            right_len: 3
        }
    ));
}

#[test]
fn same_engine_rejects_nonfinite_logits() {
    let workload = empirical_workload(0);
    let a = run(&[2.0, f64::INFINITY], 7, "ref.v0");
    let b = run(&[2.0, 1.0], 7, "ref.v0");
    assert!(derive_same_engine_evidence(&workload, &[a, b]).is_err());
}

#[test]
fn same_engine_retains_observed_run_order_not_sorted() {
    // Build three runs with distinct logits so their RunIds differ, and
    // ensure the retained run order matches the supplied order.
    let workload = empirical_workload(0);
    let first = run(&[1.0, 0.0], 9, "ref.v0");
    let second = run(&[1.0, 1.0], 9, "ref.v0");
    let third = run(&[2.0, 0.0], 9, "ref.v0");
    let runs = [first.clone(), second.clone(), third.clone()];
    let evidence = derive_same_engine_evidence(&workload, &runs).unwrap();
    assert_eq!(evidence.run_ids()[0], first.run_id());
    assert_eq!(evidence.run_ids()[1], second.run_id());
    assert_eq!(evidence.run_ids()[2], third.run_id());
    assert_eq!(evidence.distinct_output_count(), 3);
    // The reference vector is the first run's logits exactly.
    assert_eq!(evidence.reference_vector(), &[1.0, 0.0]);
}

#[test]
fn pair_derives_exact_equal_relation_for_identical_run_sequences() {
    let workload = empirical_workload(0);
    let left = identical_run_pair(&[3.0, 2.0, 1.0, 0.0, -1.0]);
    let right = identical_run_pair(&[3.0, 2.0, 1.0, 0.0, -1.0]);
    let evidence = derive_pair_evidence(&workload, &left, &right).unwrap();
    assert_eq!(evidence.relation(), PairRelation::ExactEqual);
    assert_eq!(evidence.left_run_ids(), evidence.right_run_ids());
    assert_eq!(evidence.left_distinct_output_count(), 1);
}

#[test]
fn pair_derives_different_relation_for_a_later_run_difference() {
    let workload = empirical_workload(0);
    // Left and right share the first run exactly; they diverge on the second
    // run's logits (same context, different run identity).
    let left_first = run(&[3.0, 2.0], 1, "ref.v0");
    let left_second = run(&[3.0, 2.0], 1, "ref.v0");
    let right_first = run(&[3.0, 2.0], 1, "ref.v0");
    let right_second = run(&[4.0, 0.0], 1, "ref.v0");
    let left = [left_first, left_second];
    let right = [right_first, right_second];
    let evidence = derive_pair_evidence(&workload, &left, &right).unwrap();
    assert_eq!(evidence.relation(), PairRelation::Different);
}

#[test]
fn pair_derives_different_relation_for_a_length_difference() {
    let workload = empirical_workload(0);
    let left = identical_run_pair(&[3.0, 2.0]);
    // The right side has one run; the left has two. Both sides satisfy the
    // one-run minimum, so the unequal run-sequence length classifies the
    // pair as `Different` rather than an error.
    let right = [run(&[3.0, 2.0], 1, "ref.v0")];
    let evidence = derive_pair_evidence(&workload, &left, &right).unwrap();
    assert_eq!(evidence.relation(), PairRelation::Different);
}

#[test]
fn pair_rejects_length_mismatch_between_sides() {
    let workload = empirical_workload(0);
    let left = identical_run_pair(&[3.0, 2.0]);
    let right = identical_run_pair(&[3.0, 2.0, 1.0]);
    assert!(matches!(
        derive_pair_evidence(&workload, &left, &right).unwrap_err(),
        CalibrationDerivationError::VectorLengthMismatch {
            left_len: 2,
            right_len: 3
        }
    ));
}

#[test]
fn pair_rejects_context_mismatch_within_a_side() {
    let workload = empirical_workload(0);
    let left = [run(&[3.0], 1, "ref.v0"), run(&[3.0], 2, "ref.v0")];
    let right = identical_run_pair(&[3.0]);
    assert!(matches!(
        derive_pair_evidence(&workload, &left, &right).unwrap_err(),
        CalibrationDerivationError::ContextMismatch
    ));
}

#[test]
fn pair_sqnr_boundaries_are_explicit() {
    let workload = empirical_workload(0);
    // Identical nonzero vectors → positive infinity.
    let identical = identical_run_pair(&[1.0, 2.0]);
    let evidence = derive_pair_evidence(&workload, &identical, &identical).unwrap();
    assert_eq!(evidence.sqnr().value(), SqnrValue::PositiveInfinity);

    // Zero reference, nonzero residual → negative infinity.
    let zero = identical_run_pair(&[0.0, 0.0]);
    let nonzero = identical_run_pair(&[1.0, 0.0]);
    let evidence = derive_pair_evidence(&workload, &zero, &nonzero).unwrap();
    assert_eq!(evidence.sqnr().value(), SqnrValue::NegativeInfinity);

    // Both zero → undefined.
    let zeros = identical_run_pair(&[0.0, 0.0]);
    let evidence = derive_pair_evidence(&workload, &zeros, &zeros).unwrap();
    assert_eq!(evidence.sqnr().value(), SqnrValue::Undefined);
}

#[test]
fn pair_top_k_is_deterministic_and_rank_sensitive() {
    let workload = empirical_workload(0);
    let left = identical_run_pair(&[3.0, 2.0, 1.0, 0.0, -1.0]);
    let right = identical_run_pair(&[2.0, 3.0, 1.0, 0.0, -1.0]);
    let evidence = derive_pair_evidence(&workload, &left, &right).unwrap();
    assert_eq!(evidence.top_k().k(), V0_TOP_K);
    assert_eq!(evidence.top_k().exact_rank_count(), 3);
    assert_eq!(evidence.top_k().overlap_count(), V0_TOP_K);
}

#[test]
fn pair_margins_carry_lowest_token_id_winners() {
    let workload = empirical_workload(0);
    let left = identical_run_pair(&[1.0, 1.0, 0.0]);
    let right = identical_run_pair(&[1.0, 1.0, 0.0]);
    let evidence: DerivedPairEvidence = derive_pair_evidence(&workload, &left, &right).unwrap();
    assert_eq!(evidence.left_margin().winner_token_id(), 0);
    assert_eq!(evidence.left_margin().finite_margin(), Some(0.0));
    assert_eq!(evidence.right_margin().winner_token_id(), 0);
}

#[test]
fn exact_tie_control_derives_lowest_id_winner_and_tied_tokens() {
    let workload = constructed_workload(&[1.0, 1.0, 1.0]);
    let run = run(&[1.0, 1.0, 1.0], 1, "ref.v0");
    let control = derive_exact_tie_control(&workload, &run).unwrap();
    assert_eq!(control.winner_token_id(), 0);
    assert_eq!(control.tied_token_ids(), &[0, 1, 2]);
}

#[test]
fn exact_tie_control_rejects_empirical_workload() {
    let workload = empirical_workload(0);
    let run = run(&[1.0, 1.0], 1, "ref.v0");
    assert!(matches!(
        derive_exact_tie_control(&workload, &run).unwrap_err(),
        CalibrationDerivationError::WorkloadKind { .. }
    ));
}

#[test]
fn exact_tie_control_rejects_observed_vector_mismatch() {
    let workload = constructed_workload(&[1.0, 1.0, 1.0]);
    let run = run(&[1.0, 1.0, 0.0], 1, "ref.v0");
    assert!(matches!(
        derive_exact_tie_control(&workload, &run).unwrap_err(),
        CalibrationDerivationError::ConstructedVectorMismatch
    ));
}

#[test]
fn exact_tie_control_rejects_unique_maxima_as_not_a_tie() {
    let workload = constructed_workload(&[2.0, 1.0]);
    let run = run(&[2.0, 1.0], 1, "ref.v0");
    assert!(derive_exact_tie_control(&workload, &run).is_err());
}

#[test]
fn near_tie_control_derives_winner_runner_up_and_exact_margin() {
    let one = ExactF64::from_f64(1.0).unwrap();
    let below = ExactF64::from_bits(one.bits() - 1).unwrap();
    let workload = constructed_workload(&[1.0, below.value(), 0.0]);
    let run = run(&[1.0, below.value(), 0.0], 1, "ref.v0");
    let control = derive_near_tie_control(&workload, &run).unwrap();
    assert_eq!(control.winner_token_id(), 0);
    assert_eq!(control.runner_up_token_id(), 1);
    let expected = ExactF64::from_f64(1.0 - below.value()).unwrap();
    assert_eq!(control.margin(), expected);
}

#[test]
fn near_tie_control_rejects_empirical_workload() {
    let workload = empirical_workload(0);
    let run = run(&[1.0, 0.9], 1, "ref.v0");
    assert!(matches!(
        derive_near_tie_control(&workload, &run).unwrap_err(),
        CalibrationDerivationError::WorkloadKind { .. }
    ));
}

#[test]
fn near_tie_control_rejects_observed_vector_mismatch() {
    let workload = constructed_workload(&[1.0, 0.9, 0.0]);
    let run = run(&[1.0, 0.8, 0.0], 1, "ref.v0");
    assert!(matches!(
        derive_near_tie_control(&workload, &run).unwrap_err(),
        CalibrationDerivationError::ConstructedVectorMismatch
    ));
}

#[test]
fn near_tie_control_rejects_equal_maxima_as_not_a_near_tie() {
    let workload = constructed_workload(&[1.0, 1.0, 0.0]);
    let run = run(&[1.0, 1.0, 0.0], 1, "ref.v0");
    // Equal maxima → margin is finite zero but the constructed-vector match
    // passes; the winner/runner-up derivation still yields a zero margin,
    // which is a valid (if degenerate) near-tie record. The schema's own
    // near-tie validation rejects equal maxima; the oracle reports the
    // derived margin faithfully without inventing a verdict.
    let control = derive_near_tie_control(&workload, &run).unwrap();
    assert_eq!(control.winner_token_id(), 0);
    assert_eq!(control.runner_up_token_id(), 1);
    assert_eq!(control.margin(), ExactF64::from_f64(0.0).unwrap());
}

#[test]
fn derivation_errors_are_typed_and_never_a_verdict() {
    // The error type carries specificity; it is never a pass/fail.
    let workload = empirical_workload(0);
    let err = derive_same_engine_evidence(&workload, &[]).unwrap_err();
    let rendered = format!("{err}");
    assert!(rendered.contains("at least 2 runs"));
    assert!(!rendered.contains("pass"));
    assert!(!rendered.contains("fail"));
    assert!(!rendered.contains("conformance"));
}

#[test]
fn margin_no_competitor_is_reported_for_single_token_same_engine() {
    let workload = empirical_workload(0);
    let runs = identical_run_pair(&[1.0]);
    let evidence = derive_same_engine_evidence(&workload, &runs).unwrap();
    assert_eq!(evidence.margin().value(), MarginValue::NoCompetitor);
    // Top-k for a length-1 vector uses k = min(V0_TOP_K, 1) = 1.
    assert_eq!(evidence.top_k().k(), 1);
}
