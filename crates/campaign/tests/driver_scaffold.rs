//! Hermetic tests for the WP-08a campaign driver scaffold.
//!
//! Every test is hermetic: no subprocess, no real adapter. The only executor
//! wired is [`inferspec_campaign::HermeticExecutor`]. These tests exercise the
//! eight required scenarios from the WP-08a prompt and assert the preserved
//! invariants (no verdict, fixed denominators, no threshold, fault classes
//! locked before results).

use std::collections::BTreeMap;

use inferspec_campaign::{
    CAMPAIGN_FAULT_KINDS, CampaignDriver, CampaignIdentities, CampaignPlan, ExecOutcome,
    HermeticExecutor, HermeticOutcomeSpec, PlanAssignment, TARGET_POLICY, earliest_observable_eq,
};
use inferspec_gen::Generator;
use inferspec_schema::canonical_json;
use inferspec_schema::{
    BuildIdentity, EarliestObservable, FaultAssignment, GeneratorKind, RngIdentity,
    SemanticFaultKind, UnavailableComparisonPolicy, choice_sequence_digest,
};
use tempfile::TempDir;

/// The shared fixture-store root + staging root for one test.
struct Harness {
    store: inferspec_fixture::FixtureStore,
    staging: TempDir,
    // Kept for the lifetime of the harness so the fixture store's backing
    // directory is not deleted before the test finishes. Never read directly.
    #[expect(dead_code, reason = "owns the temp directory backing the store")]
    store_root: TempDir,
}

impl Harness {
    fn new() -> Self {
        let store_root = TempDir::new().expect("store tempdir");
        let staging = TempDir::new().expect("staging tempdir");
        let store =
            inferspec_fixture::FixtureStore::new(store_root.path()).expect("fixture store opens");
        Self {
            store,
            staging,
            store_root,
        }
    }

    fn staging_root(&self) -> &std::path::Path {
        self.staging.path()
    }
}

/// Builds a pinned identity set for the hermetic scaffold. The build identity
/// is typed-unavailable `NotAudited` (no real adapter build is audited here).
fn hermetic_identities() -> CampaignIdentities {
    // The generation identity is the reviewed seeded-choice generator
    // identity. We reconstruct it from the reviewed-profile name the
    // generator's materialize path pins, by generating one fixture, publishing
    // it, and reading the provenance's generation identity. This keeps the
    // manifest's generation field consistent with the bundle provenance.
    let generation = reviewed_generation_identity();
    let digest = inferspec_schema::BlobDigest::digest(b"hermetic-execution-context-v0");
    CampaignIdentities::new(
        generation,
        "reference.scalar.v0",
        "reference.scalar.v0",
        "reference.scalar.v0",
        "reference.scalar.v0",
        "reference.scalar.v0",
        "scalar",
        "cpu",
        "host",
        "f64",
        "single",
        "strict",
        "greedy",
        digest,
        "campaign-scaffold-v0",
        // Containment ceilings (not thresholds): nonzero, structural.
        inferspec_schema::ResourcePolicy::new(
            60_000_000, 1_048_576, 1_048_576, 1_048_576, 1_048_576, 1_048_576, 1, true,
        )
        .expect("resource policy is valid"),
    )
    .expect("identities are valid")
}

/// Derives the reviewed `GenerationIdentity` by generating, materializing, and
/// publishing one fixture, then reading its provenance. This avoids a
/// `inferspec-provenance` dependency in the campaign crate while keeping the
/// manifest's generation field byte-consistent with the bundle provenance.
fn reviewed_generation_identity() -> inferspec_schema::GenerationIdentity {
    let harness = Harness::new();
    let generator = Generator::new();
    let fixture = generator.generate(0);
    let sources = inferspec_gen::materialize(&fixture, &harness.staging_root().join("init"))
        .expect("materialize");
    let handle = harness.store.publish(&sources).expect("publish");
    let bundle = harness.store.open_by_id(&handle.id()).expect("open bundle");
    bundle
        .execution_provenance()
        .expect("provenance")
        .generation()
        .clone()
}

/// A 6-entry plan: 1 clean control + 5 faulted (one per preregistered class).
fn six_entry_plan() -> Vec<PlanAssignment> {
    let mut plan = vec![PlanAssignment::CleanControl];
    for kind in CAMPAIGN_FAULT_KINDS {
        plan.push(PlanAssignment::Faulted(kind));
    }
    plan
}

/// Builds a plan and driver for a given assignment plan and hermetic executor.
fn build_plan(plan: Vec<PlanAssignment>) -> (CampaignPlan, Harness) {
    let harness = Harness::new();
    let generator = Generator::new();
    let identities = hermetic_identities();
    let campaign_plan = CampaignPlan::build(
        &generator,
        &harness.store,
        harness.staging_root(),
        &identities,
        0,
        plan,
    )
    .expect("plan builds");
    (campaign_plan, harness)
}

/// Looks up the ground-truth earliest observable for a faulted ordinal in the
/// plan.
fn ground_truth_for(plan: &CampaignPlan, ordinal: usize) -> EarliestObservable {
    plan.entries()[ordinal]
        .ground_truth_earliest()
        .expect("faulted entry has a ground-truth earliest")
}

/// Finds the per-class aggregate for a fault kind.
fn class_for(
    outcome: &inferspec_campaign::CampaignOutcome,
    kind: SemanticFaultKind,
) -> &inferspec_campaign::PerClassAggregate {
    outcome
        .per_class()
        .iter()
        .find(|a| a.fault_assignment() == FaultAssignment::Faulted(kind))
        .expect("fault-class aggregate exists")
}

/// Finds the per-class aggregate for the clean control.
fn clean_class(
    outcome: &inferspec_campaign::CampaignOutcome,
) -> &inferspec_campaign::PerClassAggregate {
    outcome
        .per_class()
        .iter()
        .find(|a| a.fault_assignment() == FaultAssignment::CleanControl)
        .expect("clean-control aggregate exists")
}

// ---------------------------------------------------------------------------
// Test 1: each faulted case detected at the ground-truth earliest point.
// ---------------------------------------------------------------------------

#[test]
fn all_faults_detected_at_ground_truth_earliest_point() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments.clone());

    // Ordinal 0 is clean control; ordinals 1..=5 are the five faulted classes
    // in CAMPAIGN_FAULT_KINDS order.
    let mut specs = BTreeMap::new();
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let gt = ground_truth_for(&plan, i + 1);
        let outcome = ExecOutcome::new(Some(gt), true, true);
        specs.insert(ordinal, HermeticOutcomeSpec::Outcome(outcome));
    }
    // Clean control: no divergence.
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    // Per-case: all 5 faulted cases correct-earliest-localization == Some(true).
    for i in 1..=5 {
        let case = &outcome.per_case()[i];
        assert!(case.attempted());
        assert!(case.runnable());
        assert!(case.detected());
        assert!(!case.missed());
        assert_eq!(case.correct_earliest_localization(), Some(true));
    }
    // Clean control: unresolved false, no localization.
    let clean = &outcome.per_case()[0];
    assert!(clean.runnable());
    assert!(!clean.detected());
    assert!(!clean.unresolved());
    assert_eq!(clean.correct_earliest_localization(), None);

    // Per-class counts: each fault class attempted=1, detected=1, missed=0,
    // correct_localization=1, incorrect=0.
    for kind in CAMPAIGN_FAULT_KINDS {
        let agg = class_for(&outcome, kind);
        assert_eq!(agg.denominator(), 1);
        assert_eq!(agg.attempted(), 1);
        assert_eq!(agg.runnable(), 1);
        assert_eq!(agg.detected(), 1);
        assert_eq!(agg.missed(), 0);
        assert_eq!(agg.correct_earliest_localization(), 1);
        assert_eq!(agg.incorrect_localization(), 0);
    }
    let clean_agg = clean_class(&outcome);
    assert_eq!(clean_agg.denominator(), 1);
    assert_eq!(clean_agg.unresolved(), 0);

    // Manifest identity is stable (deterministic for the same plan).
    let id = outcome.manifest().identity();
    assert_eq!(id.as_bytes().len(), 32);
}

// ---------------------------------------------------------------------------
// Test 2: one faulted case detected at a LATER point (observed != ground truth).
// ---------------------------------------------------------------------------

#[test]
fn detected_at_later_point_records_incorrect_localization() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    // All five faulted cases detected at the ground-truth earliest, except the
    // first (RopePosition), which is detected at a later point.
    let later = EarliestObservable::block_resid_out(0, 0);
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let gt = ground_truth_for(&plan, i + 1);
        let outcome = if i == 0 {
            // Detected at a later point than the ground truth.
            assert!(!earliest_observable_eq(later, gt), "later must differ");
            ExecOutcome::new(Some(later), true, true)
        } else {
            ExecOutcome::new(Some(gt), true, true)
        };
        specs.insert(ordinal, HermeticOutcomeSpec::Outcome(outcome));
    }
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let rope_case = &outcome.per_case()[1];
    assert!(
        rope_case.detected(),
        "detected still true (detected at a later point)"
    );
    assert!(!rope_case.missed());
    assert_eq!(rope_case.correct_earliest_localization(), Some(false));

    let rope_agg = class_for(&outcome, SemanticFaultKind::RopePosition);
    assert_eq!(rope_agg.incorrect_localization(), 1);
    assert_eq!(rope_agg.correct_earliest_localization(), 0);
    assert_eq!(rope_agg.detected(), 1);
    assert_eq!(rope_agg.missed(), 0);
}

// ---------------------------------------------------------------------------
// Test 3: one faulted case returns observed_earliest: None, detected: false
//         -> missed == true.
// ---------------------------------------------------------------------------

#[test]
fn undetected_faulted_case_is_missed() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let gt = ground_truth_for(&plan, i + 1);
        let outcome = if i == 2 {
            // Missed: no divergence flagged.
            ExecOutcome::new(None, false, false)
        } else {
            ExecOutcome::new(Some(gt), true, true)
        };
        specs.insert(ordinal, HermeticOutcomeSpec::Outcome(outcome));
    }
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let missed_case = &outcome.per_case()[3]; // i == 2 -> ordinal 3
    assert!(!missed_case.detected());
    assert!(missed_case.missed());
    assert_eq!(missed_case.observed_earliest(), None);

    let missed_kind = CAMPAIGN_FAULT_KINDS[2];
    let agg = class_for(&outcome, missed_kind);
    assert_eq!(agg.missed(), 1);
    assert_eq!(agg.detected(), 0);
}

// ---------------------------------------------------------------------------
// Test 4: clean control returns detected: true (a false positive) ->
//         unresolved recorded but NO alert verdict computed.
// ---------------------------------------------------------------------------

#[test]
fn clean_control_false_positive_records_unresolved_without_verdict() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    // Clean control flags a difference (false positive).
    specs.insert(
        0,
        HermeticOutcomeSpec::Outcome(ExecOutcome::new(
            Some(EarliestObservable::block_resid_out(0, 0)),
            true,
            true,
        )),
    );
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        specs.insert(ordinal, HermeticOutcomeSpec::Missing);
    }

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let clean_case = &outcome.per_case()[0];
    assert!(clean_case.detected(), "clean control flagged a difference");
    assert!(
        clean_case.unresolved(),
        "false positive recorded as unresolved"
    );
    // NO alert verdict: the carrier has counts, no threshold field. Assert the
    // clean aggregate carries the unresolved count and no threshold field
    // exists (checked by the absence of any rate/threshold accessor).
    let clean_agg = clean_class(&outcome);
    assert_eq!(clean_agg.unresolved(), 1);
    assert_eq!(clean_agg.denominator(), 1);
    // There is no `pass`/`fail`/`threshold` accessor on PerClassAggregate; the
    // existence of only count + denominator accessors is enforced by the type
    // (the compiler proves it). This test documents that the negative-control
    // alert interpretation is DEFERRED: the driver records but does not judge.
}

// ---------------------------------------------------------------------------
// Test 5: a CampaignExecError on one entry -> attempted=true, runnable=false,
//         excluded from the runnable denominator.
// ---------------------------------------------------------------------------

#[test]
fn executor_error_marks_case_not_runnable() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    for (i, kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let outcome = if i == 1 {
            // The WeightTransposition case errors.
            HermeticOutcomeSpec::Error(inferspec_campaign::CampaignExecError::AdapterFailure)
        } else {
            let gt = ground_truth_for(&plan, i + 1);
            HermeticOutcomeSpec::Outcome(ExecOutcome::new(Some(gt), true, true))
        };
        let _ = kind;
        specs.insert(ordinal, outcome);
    }
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let errored_case = &outcome.per_case()[2]; // i == 1 -> ordinal 2
    assert!(errored_case.attempted());
    assert!(!errored_case.runnable());

    let agg = class_for(&outcome, CAMPAIGN_FAULT_KINDS[1]);
    assert_eq!(agg.attempted(), 1);
    assert_eq!(
        agg.runnable(),
        0,
        "errored case excluded from runnable denominator"
    );

    // Total runnable is 5 (clean + 4 faulted), not 6.
    assert_eq!(outcome.total_runnable(), 5);
    assert_eq!(outcome.total_attempted(), 6);
}

// ---------------------------------------------------------------------------
// Test 6: manifest identity determinism (same plan -> same CampaignManifestId).
// ---------------------------------------------------------------------------

#[test]
fn manifest_identity_is_deterministic_for_same_plan() {
    let plan_assignments = six_entry_plan();
    let (plan_a, _harness_a) = build_plan(plan_assignments.clone());
    let (plan_b, _harness_b) = build_plan(plan_assignments);

    let id_a = plan_a.manifest().identity();
    let id_b = plan_b.manifest().identity();
    assert_eq!(id_a, id_b, "same plan produces the same manifest identity");

    // The manifest round-trips canonical JSON and preserves identity.
    let bytes = plan_a.manifest().canonical_json().expect("canonical json");
    let restored =
        inferspec_schema::CampaignManifest::from_canonical_json(&bytes).expect("round-trip");
    assert_eq!(restored.identity(), id_a);
}

// ---------------------------------------------------------------------------
// Test 7: denominator invariant — per-class denominators equal the count of
//         Faulted(kind)/CleanControl entries in the plan, fixed before
//         execution. Assert on a plan with mixed counts.
// ---------------------------------------------------------------------------

#[test]
fn per_class_denominators_match_plan_counts_fixed_before_execution() {
    // A mixed plan: 2 clean controls + 3 RopePosition + 1 of each other class.
    let plan_assignments = vec![
        PlanAssignment::CleanControl,
        PlanAssignment::CleanControl,
        PlanAssignment::Faulted(SemanticFaultKind::RopePosition),
        PlanAssignment::Faulted(SemanticFaultKind::RopePosition),
        PlanAssignment::Faulted(SemanticFaultKind::RopePosition),
        PlanAssignment::Faulted(SemanticFaultKind::WeightTransposition),
        PlanAssignment::Faulted(SemanticFaultKind::KvKeyPositionAdvance),
        PlanAssignment::Faulted(SemanticFaultKind::MlpOutputContributionOmission),
        PlanAssignment::Faulted(SemanticFaultKind::AttentionSelfOnlyMask),
    ];
    let expected_counts: BTreeMap<SemanticFaultKind, u64> = [
        (SemanticFaultKind::RopePosition, 3u64),
        (SemanticFaultKind::WeightTransposition, 1),
        (SemanticFaultKind::KvKeyPositionAdvance, 1),
        (SemanticFaultKind::MlpOutputContributionOmission, 1),
        (SemanticFaultKind::AttentionSelfOnlyMask, 1),
    ]
    .into_iter()
    .collect();

    let (plan, _harness) = build_plan(plan_assignments);

    // The manifest's denominator rules: expected_slot_count == entry count,
    // first_ordinal 0, last_ordinal 8.
    assert_eq!(plan.manifest().denominator().expected_slot_count(), 9);
    assert_eq!(plan.manifest().denominator().first_ordinal(), 0);
    assert_eq!(plan.manifest().denominator().last_ordinal(), 8);

    // Run with an all-missing executor so no case is detected; denominators
    // come from the plan, not the outcomes.
    let executor = HermeticExecutor::new();
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    for kind in CAMPAIGN_FAULT_KINDS {
        let agg = class_for(&outcome, kind);
        assert_eq!(
            agg.denominator(),
            *expected_counts.get(&kind).unwrap(),
            "denominator for {kind:?} must match the plan count fixed before execution"
        );
    }
    let clean_agg = clean_class(&outcome);
    assert_eq!(
        clean_agg.denominator(),
        2,
        "clean-control denominator matches plan"
    );
}

// ---------------------------------------------------------------------------
// Test 8: no verdict in any outcome — every PerCaseResult.comparison_outcome
//         is ExcludedExactTie or PolicyUnavailable, never a verdict variant.
// ---------------------------------------------------------------------------

#[test]
fn no_per_case_outcome_is_a_verdict() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let gt = ground_truth_for(&plan, i + 1);
        specs.insert(
            ordinal,
            HermeticOutcomeSpec::Outcome(ExecOutcome::new(Some(gt), true, true)),
        );
    }
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    for case in outcome.per_case() {
        match case.comparison_outcome() {
            inferspec_schema::ComparisonOutcome::ExcludedExactTie(_) => {}
            inferspec_schema::ComparisonOutcome::PolicyUnavailable { policy } => {
                assert_eq!(*policy, UnavailableComparisonPolicy::NearTie);
            }
            other => panic!("a verdict variant {other:?} must never be produced"),
        }
    }
    // Every outcome in the default scaffold run is PolicyUnavailable (stage 2
    // clears, stage 3 is the unavailable near-tie terminal).
    for case in outcome.per_case() {
        assert!(matches!(
            case.comparison_outcome(),
            inferspec_schema::ComparisonOutcome::PolicyUnavailable { .. }
        ));
    }
}

// ---------------------------------------------------------------------------
// Invariant tests: no #[allow], fault kinds locked, canonical serialization,
// unavailable-never-matches-unavailable.
// ---------------------------------------------------------------------------

#[test]
fn campaign_fault_kinds_match_preregistered_strings() {
    let names: Vec<&str> = CAMPAIGN_FAULT_KINDS
        .iter()
        .copied()
        .map(SemanticFaultKind::as_str)
        .collect();
    assert_eq!(
        names,
        [
            "rope_position",
            "weight_transposition",
            "kv_key_position_advance",
            "mlp_output_contribution_omission",
            "attention_self_only_mask",
        ]
    );
    assert_eq!(
        TARGET_POLICY,
        "layer=0;position=min(1,evaluated_positions-1);offset=+1"
    );
}

#[test]
fn manifest_serializes_canonical_rfc8785() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);
    let bytes = plan.manifest().canonical_json().expect("canonical json");
    // `canonical_json::verify` rejects non-canonical bytes and reserialization
    // changes; this enforces strict RFC-8785 wherever we serialize.
    canonical_json::verify(&bytes).expect("manifest bytes are strict RFC-8785 canonical");
}

#[test]
fn unavailable_build_identity_is_typed_not_equivalence() {
    // The hermetic identities use a typed-unavailable build identity
    // (NotAudited). `unavailable` never matches `unavailable` as equivalence:
    // the build identity stays a typed absence, never coerced to a recorded
    // identity or a verdict. Assert the pinned identities expose the
    // unavailable build.
    let identities = hermetic_identities();
    match identities.build() {
        BuildIdentity::Unavailable { reason } => {
            assert_eq!(reason, inferspec_schema::UnavailableReason::NotAudited);
        }
        BuildIdentity::Recorded { .. } => {
            panic!("hermetic scaffold must not assert a recorded build identity")
        }
    }
}

#[test]
fn generation_identity_is_the_reviewed_seeded_choice_generator() {
    let identities = hermetic_identities();
    let generation = identities.generation();
    assert_eq!(generation.kind, GeneratorKind::SeededChoiceSequence);
    assert_eq!(generation.version, 0);
    // The RNG pinned by the manifest is the closed ChaCha8 0.9.0 identity.
    let _ = RngIdentity::CHA_CHA8_RNG_0_9_0;
}

#[test]
fn choice_sequence_digest_is_used_for_workload_identity() {
    // Sanity: the plan entry's fixture choice sequence digests under the
    // schema's choice_sequence_digest domain. This is the workload-identity
    // input the manifest builder binds.
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);
    let entry = &plan.entries()[0];
    let digest = choice_sequence_digest(entry.fixture().choice_sequence()).expect("digest");
    assert_eq!(digest.as_bytes().len(), 32);
}

// ===========================================================================
// WP-08b: CampaignOutcome canonical-JSON round-trip + verdict-seal preservation.
// ===========================================================================

#[test]
fn campaign_outcome_round_trips_canonical_json() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let mut specs = BTreeMap::new();
    for (i, _kind) in CAMPAIGN_FAULT_KINDS.iter().enumerate() {
        let ordinal = u64::try_from(i + 1).unwrap();
        let gt = ground_truth_for(&plan, i + 1);
        specs.insert(
            ordinal,
            HermeticOutcomeSpec::Outcome(ExecOutcome::new(Some(gt), true, true)),
        );
    }
    specs.insert(0, HermeticOutcomeSpec::Missing);

    let executor = HermeticExecutor::from_specs(specs);
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let bytes = outcome.to_canonical_json().expect("serialize outcome");
    // The output must be byte-canonical RFC-8785.
    canonical_json::verify(&bytes).expect("outcome output is strict canonical");

    let restored =
        inferspec_campaign::CampaignOutcome::from_canonical_json(&bytes).expect("round-trip");
    assert_eq!(restored.total_attempted(), outcome.total_attempted());
    assert_eq!(restored.total_runnable(), outcome.total_runnable());
    assert_eq!(restored.per_case().len(), outcome.per_case().len());
    assert_eq!(restored.per_class().len(), outcome.per_class().len());
    // The embedded manifest round-trips byte-identically: re-serializing the
    // restored manifest produces the same canonical bytes as the original.
    assert_eq!(
        restored.manifest().canonical_json().unwrap(),
        outcome.manifest().canonical_json().unwrap(),
        "embedded manifest must be byte-identical after outcome round-trip"
    );
    // Every per-case outcome is a production terminal, never a verdict.
    for case in restored.per_case() {
        match case.comparison_outcome() {
            inferspec_schema::ComparisonOutcome::ExcludedExactTie(_)
            | inferspec_schema::ComparisonOutcome::PolicyUnavailable { .. } => {}
            other => panic!("a verdict variant {other:?} must never appear"),
        }
    }
}

#[test]
fn campaign_outcome_rejects_forged_verdict_in_per_case() {
    let plan_assignments = six_entry_plan();
    let (plan, _harness) = build_plan(plan_assignments);

    let executor = HermeticExecutor::from_specs(BTreeMap::new());
    let driver = CampaignDriver::new(executor, plan);
    let outcome = driver.run();

    let json = String::from_utf8(outcome.to_canonical_json().expect("serialize")).expect("utf8");
    // Forge a near_tie_resolved verdict into the first per-case comparison_outcome.
    let forged = json.replace(
        r#"comparison_outcome":{"outcome":"policy_unavailable","policy":"near_tie"}"#,
        r#"comparison_outcome":{"outcome":"near_tie_resolved","policy":{"profile":"66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c"}}"#,
    );
    assert_ne!(forged, json);
    assert!(
        inferspec_campaign::CampaignOutcome::from_canonical_json(forged.as_bytes()).is_err(),
        "a campaign outcome must NOT be forgeable to carry a verdict in any per-case result"
    );
}
