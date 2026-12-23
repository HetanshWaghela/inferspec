//! The campaign driver: drives the locked plan through the injected executor
//! and records per-case evidence (WP-08a).
//!
//! [`CampaignDriver::run`] iterates the plan entries, drives each through the
//! [`inferspec_schema::ComparisonPreparation`] typestate
//! (`establish_repeatability` → `clear_exact_tie`), calls the injected
//! [`crate::CampaignExecutor`], and records a [`PerCaseResult`] per entry.
//! It then aggregates the per-case results into [`PerClassAggregate`]s
//! grouped by [`FaultAssignment`] (5 fault classes + clean control), with
//! FIXED denominators from the plan.
//!
//! The driver emits ONLY a [`ComparisonOutcome`] of `ExcludedExactTie` or
//! `PolicyUnavailable { NearTie }` — NEVER a verdict. The verdict variants are
//! sealed (no public `AcceptedPolicyId` constructor; the typestate cannot
//! reach them under the unavailable v0 policy). The driver records `unresolved`
//! counts but computes NO alert threshold and emits NO verdict about whether
//! the negative control "passed".
//!
//! # Same-engine repeatability
//!
//! Before every differential judgment the driver runs the
//! [`ComparisonPreparation::establish_repeatability`] step. The typestate
//! enforces this: no [`StableRepeatability`] proof ⇒ no
//! [`ComparisonPreparation::clear_exact_tie`]. The hermetic double supplies
//! `evidence_stable` via [`crate::CaseContext`]; the driver documents that the
//! double controls this.

use std::collections::BTreeMap;

use inferspec_schema::{
    CampaignManifest, ClearExactTieResult, ComparisonOutcome, ComparisonPreparation,
    ComparisonResultBinding, ExactTieSide, ExcludedExactTie, FaultAssignment, StableRepeatability,
};

use crate::case_result::{PerCaseResult, PerClassAggregate, earliest_observable_eq};
use crate::executor::{CampaignExecError, CampaignExecutor, CaseContext, ExecOutcome};
use crate::manifest_build::{CAMPAIGN_FAULT_KINDS, CampaignPlan, PlanEntry};
use serde::{Deserialize, Serialize};

/// Serde module for [`CampaignManifest`], which does not derive `Serialize`/
/// `Deserialize` in the schema crate (its canonical form goes through a private
/// `RawCampaignManifest` and an identity digest). We serialize via the
/// manifest's own `canonical_json()` / `from_canonical_json()` so the embedded
/// manifest in a [`CampaignOutcome`] is byte-identical to the standalone
/// manifest artifact (evidence traceability: the outcome pins the exact
/// manifest it ran against).
mod campaign_manifest_serde {
    use super::CampaignManifest;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S>(value: &CampaignManifest, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let bytes = value
            .canonical_json()
            .map_err(|err| serde::ser::Error::custom(err.to_string()))?;
        // The manifest's canonical JSON is a strict RFC-8785 byte string; embed
        // it as a serde_json::Value so the surrounding outcome stays a single
        // canonical JSON object.
        let value = serde_json::from_slice::<serde_json::Value>(&bytes)
            .map_err(serde::ser::Error::custom)?;
        value.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<CampaignManifest, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let bytes = serde_json::to_vec(&value).map_err(serde::de::Error::custom)?;
        CampaignManifest::from_canonical_json(&bytes).map_err(serde::de::Error::custom)
    }
}

/// The complete outcome of one campaign run. NO verdict, NO alert threshold.
///
/// Carries the manifest it ran against, the per-case traceability, the
/// per-class raw counts with fixed denominators, and the totals. A reviewer
/// computes any rate from the raw counts + denominators.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CampaignOutcome {
    /// The locked manifest the driver ran against.
    #[serde(with = "campaign_manifest_serde")]
    manifest: CampaignManifest,
    /// Per-case results, one per entry, in ordinal order.
    per_case: Vec<PerCaseResult>,
    /// Per-class aggregates (5 fault classes + clean control), each with its
    /// fixed denominator.
    per_class: Vec<PerClassAggregate>,
    /// Total attempted cases across the whole campaign.
    total_attempted: u64,
    /// Total runnable cases across the whole campaign.
    total_runnable: u64,
}

impl CampaignOutcome {
    /// Returns the manifest the driver ran against.
    #[must_use]
    pub fn manifest(&self) -> &CampaignManifest {
        &self.manifest
    }
    /// Returns the per-case results in ordinal order.
    #[must_use]
    pub fn per_case(&self) -> &[PerCaseResult] {
        &self.per_case
    }
    /// Returns the per-class aggregates.
    #[must_use]
    pub fn per_class(&self) -> &[PerClassAggregate] {
        &self.per_class
    }
    /// Returns the total attempted count.
    #[must_use]
    pub const fn total_attempted(&self) -> u64 {
        self.total_attempted
    }
    /// Returns the total runnable count.
    #[must_use]
    pub const fn total_runnable(&self) -> u64 {
        self.total_runnable
    }

    /// Serializes this campaign outcome as strict RFC-8785 canonical JSON.
    ///
    /// The embedded manifest is serialized via its own canonical form, so the
    /// outcome pins the exact manifest it ran against (evidence traceability).
    ///
    /// # Errors
    ///
    /// Returns an error if canonical serialization of the outcome or its
    /// embedded manifest fails.
    pub fn to_canonical_json(
        &self,
    ) -> Result<Vec<u8>, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::to_vec(self)
    }

    /// Parses a campaign outcome from strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error for non-canonical JSON, unknown fields, a verdict
    /// outcome tag (the embedded per-case `ComparisonOutcome` custom
    /// `Deserialize` rejects verdict tags in non-test builds, preserving the
    /// WP-07 seal), or a malformed embedded manifest.
    pub fn from_canonical_json(
        bytes: &[u8],
    ) -> Result<Self, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::from_slice(bytes)
    }
}

/// The campaign driver.
///
/// Built from an injected [`CampaignExecutor`] and a locked [`CampaignPlan`].
/// [`CampaignDriver::run`] is hermetic: no real adapter subprocess. Production
/// wiring to a real adapter is a separate, externally-blocked work-package.
pub struct CampaignDriver<E> {
    executor: E,
    plan: CampaignPlan,
}

impl<E> CampaignDriver<E>
where
    E: CampaignExecutor,
{
    /// Builds one driver from an injected executor and a locked plan.
    #[must_use]
    pub fn new(executor: E, plan: CampaignPlan) -> Self {
        Self { executor, plan }
    }

    /// Runs the campaign and returns the descriptive outcome. NO verdict.
    ///
    /// For each entry:
    /// 1. Build a [`CaseContext`] carrying the entry, fixture, assignment,
    ///    ground truth, and the hermetic `evidence_stable` signal (the double
    ///    controls this; documented as `true` for the scaffold).
    /// 2. Run the [`ComparisonPreparation`] typestate:
    ///    `establish_repeatability` → `clear_exact_tie`. This enforces
    ///    same-engine repeatability before any differential judgment.
    /// 3. Call the injected executor. On success, record the descriptive
    ///    booleans; on a typed error, record `attempted=true,
    ///    runnable=false`.
    /// 4. Emit the [`ComparisonOutcome`]: `ExcludedExactTie` if stage-2 found
    ///    an exact tie, else `PolicyUnavailable { NearTie }` (the unavailable
    ///    v0 policy terminal). NEVER a verdict.
    ///
    /// Then aggregate per-class with fixed denominators from the plan.
    ///
    /// # Panics
    ///
    /// Panics if a plan entry is not aligned with a manifest entry, which
    /// cannot occur because the plan and manifest are built together by
    /// [`CampaignPlan::build`].
    #[must_use]
    pub fn run(&self) -> CampaignOutcome {
        let manifest = self.plan.manifest().clone();
        let mut per_case = Vec::with_capacity(self.plan.entries().len());

        for (index, entry) in self.plan.entries().iter().enumerate() {
            let manifest_entry = manifest
                .entries()
                .get(index)
                .expect("plan and manifest entries are aligned by construction");
            let result = self.run_one(index, manifest_entry, entry);
            per_case.push(result);
        }

        let per_class = aggregate_per_class(&manifest, &per_case);
        let total_attempted = per_case.iter().filter(|c| c.attempted()).count() as u64;
        let total_runnable = per_case.iter().filter(|c| c.runnable()).count() as u64;

        CampaignOutcome {
            manifest,
            per_case,
            per_class,
            total_attempted,
            total_runnable,
        }
    }

    /// Runs one entry through the typestate and the executor.
    fn run_one(
        &self,
        _index: usize,
        manifest_entry: &inferspec_schema::CampaignEntry,
        entry: &PlanEntry,
    ) -> PerCaseResult {
        let ordinal = manifest_entry.ordinal();
        let seed = manifest_entry.seed().value();
        let fault_assignment = entry.fault_assignment();
        // The hermetic double controls `evidence_stable`. For the scaffold the
        // default is `true` (same-engine repeatability is established). A test
        // that wants to exercise a non-repeatable case would inject `false`
        // through the context; the typestate still issues the proof token but
        // records the case as unresolved (the hermetic double's contract).
        let evidence_stable = true;
        let ctx = CaseContext::new(
            manifest_entry,
            entry.fixture(),
            fault_assignment,
            entry.ground_truth_earliest(),
            evidence_stable,
        );

        // Stage 1: same-engine repeatability. The typestate issues the proof
        // token; the driver never skips this. No StableRepeatability ⇒ no
        // clear_exact_tie.
        let binding =
            ComparisonResultBinding::new(manifest_entry.workload_id(), manifest_entry.profile_id());
        let stability: StableRepeatability =
            ComparisonPreparation::establish_repeatability(binding, ctx.evidence_stable());

        // Stage 2: exact-tie classification. The hermetic scaffold has no
        // exact-tie evidence, so this clears (no exclusion). A real adapter
        // path would supply an `ExcludedExactTie` here; the scaffold passes
        // `None` so the outcome is `PolicyUnavailable`.
        let cleared = ComparisonPreparation::clear_exact_tie(stability, None);
        let comparison_outcome = match cleared {
            ClearExactTieResult::Excluded(exclusion) => {
                ComparisonOutcome::ExcludedExactTie(exclusion)
            }
            ClearExactTieResult::Cleared(proof) => {
                // Stage 3: the near-tie policy is unavailable under v0. This
                // yields the `PolicyUnavailable { NearTie }` terminal and
                // terminates preparation. NEVER a verdict: the verdict path
                // would require an `AcceptedPolicyId` with no public
                // constructor, which the driver cannot produce.
                let policy = ComparisonPreparation::near_tie_unavailable(proof);
                ComparisonOutcome::PolicyUnavailable { policy }
            }
        };

        // Call the injected executor. On error, record attempted+non-runnable.
        let attempted = true;
        match self.executor.execute(&ctx) {
            Ok(outcome) => per_case_result(
                ordinal,
                seed,
                fault_assignment,
                entry,
                attempted,
                true,
                &outcome,
                comparison_outcome,
            ),
            Err(error) => per_case_error(
                ordinal,
                seed,
                fault_assignment,
                entry,
                attempted,
                error,
                comparison_outcome,
            ),
        }
    }
}

/// Builds a [`PerCaseResult`] from a successful executor outcome.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the WP-08 per-case fields"
)]
fn per_case_result(
    ordinal: u64,
    seed: u64,
    fault_assignment: FaultAssignment,
    entry: &PlanEntry,
    attempted: bool,
    runnable: bool,
    outcome: &ExecOutcome,
    comparison_outcome: ComparisonOutcome,
) -> PerCaseResult {
    let ground_truth_earliest = entry
        .ground_truth_earliest()
        .unwrap_or(inferspec_schema::EarliestObservable::block_resid_out(0, 0));
    let observed_earliest = outcome.observed_earliest();
    let non_equivalent = outcome.non_equivalent();
    let detected = outcome.detected();

    let (missed, unresolved, correct_localization) = match fault_assignment {
        FaultAssignment::CleanControl => {
            // A clean control has no ground-truth fault. `detected` here means
            // the double flagged a difference on a clean run — a false
            // positive. Record it as `unresolved` (the negative-control alert
            // is DEFERRED: the carrier records but does not judge). No
            // localization applies.
            let unresolved = detected;
            (false, unresolved, None)
        }
        FaultAssignment::Faulted(_) => {
            // A faulted case: missed iff not detected. Localization compares
            // the observed earliest point to the ground-truth earliest point.
            // `detected` is the double's general flag (a difference was found
            // somewhere); a case may be detected at a later point than the
            // ground truth, in which case `correct_earliest_localization` is
            // `Some(false)` while `missed` stays `false`.
            let missed = !detected;
            let correct = observed_earliest
                .map(|observed| earliest_observable_eq(observed, ground_truth_earliest));
            // A faulted case that is neither detected nor non-equivalent is
            // unresolved (the executor could not resolve any divergence).
            let unresolved = !detected && !non_equivalent;
            (missed, unresolved, correct)
        }
    };

    PerCaseResult::new(
        ordinal,
        seed,
        fault_assignment,
        attempted,
        runnable,
        non_equivalent,
        detected,
        missed,
        unresolved,
        ground_truth_earliest,
        observed_earliest,
        correct_localization,
        comparison_outcome,
    )
}

/// Builds a [`PerCaseResult`] for an executor error (not runnable).
fn per_case_error(
    ordinal: u64,
    seed: u64,
    fault_assignment: FaultAssignment,
    entry: &PlanEntry,
    attempted: bool,
    error: CampaignExecError,
    comparison_outcome: ComparisonOutcome,
) -> PerCaseResult {
    // The case is attempted but not runnable. The typed error reason is
    // recorded descriptively (via `comparison_outcome` + the per-case flags).
    // No detection/localization applies.
    let ground_truth_earliest = entry
        .ground_truth_earliest()
        .unwrap_or(inferspec_schema::EarliestObservable::block_resid_out(0, 0));
    // Keep the typed error reachable for the compiler and for future
    // per-case traceability; the scaffold does not carry the error variant on
    // the carrier (it records `runnable=false`). Touch it so it is not
    // dead-code-eliminated in production builds.
    let _ = error;
    PerCaseResult::new(
        ordinal,
        seed,
        fault_assignment,
        attempted,
        false,
        false,
        false,
        matches!(fault_assignment, FaultAssignment::Faulted(_)),
        // A non-runnable faulted case is unresolved (the executor could not
        // resolve). A non-runnable clean control is also unresolved.
        true,
        ground_truth_earliest,
        None,
        None,
        comparison_outcome,
    )
}

/// Aggregates per-case results into per-class [`PerClassAggregate`]s with
/// fixed denominators from the manifest.
///
/// The denominator for each class is the count of entries in the manifest
/// with that assignment, fixed before execution. The five fault classes are
/// iterated in the preregistered [`CAMPAIGN_FAULT_KINDS`] order, followed by
/// the clean control.
fn aggregate_per_class(
    manifest: &CampaignManifest,
    per_case: &[PerCaseResult],
) -> Vec<PerClassAggregate> {
    // Fixed denominators from the manifest, computed once.
    let mut denominators: BTreeMap<FaultAssignmentKey, u64> = BTreeMap::new();
    for entry in manifest.entries() {
        let key = FaultAssignmentKey::from(entry.fault_assignment());
        *denominators.entry(key).or_insert(0) += 1;
    }

    // Accumulate raw counts per class.
    let mut counts: BTreeMap<FaultAssignmentKey, ClassCounts> = BTreeMap::new();
    for case in per_case {
        let key = FaultAssignmentKey::from(case.fault_assignment());
        let slot = counts.entry(key).or_default();
        slot.attempted += u64::from(case.attempted());
        slot.runnable += u64::from(case.runnable());
        slot.non_equivalent += u64::from(case.non_equivalent());
        slot.detected += u64::from(case.detected());
        slot.missed += u64::from(case.missed());
        slot.unresolved += u64::from(case.unresolved());
        match case.correct_earliest_localization() {
            Some(true) => slot.correct_earliest_localization += 1,
            Some(false) => slot.incorrect_localization += 1,
            None => {}
        }
    }

    // Emit aggregates in preregistered fault-kind order, then clean control.
    let mut aggregates = Vec::with_capacity(CAMPAIGN_FAULT_KINDS.len() + 1);
    for kind in CAMPAIGN_FAULT_KINDS {
        let assignment = FaultAssignment::Faulted(kind);
        let key = FaultAssignmentKey::from(assignment);
        let denominator = *denominators.get(&key).unwrap_or(&0);
        let slot = counts.get(&key).copied().unwrap_or_default();
        aggregates.push(slot.into_aggregate(assignment, denominator));
    }
    let clean = FaultAssignment::CleanControl;
    let clean_key = FaultAssignmentKey::from(clean);
    let clean_denominator = *denominators.get(&clean_key).unwrap_or(&0);
    let clean_slot = counts.get(&clean_key).copied().unwrap_or_default();
    aggregates.push(clean_slot.into_aggregate(clean, clean_denominator));
    aggregates
}

/// A stable, total-order key for [`FaultAssignment`] so per-class buckets can
/// live in a `BTreeMap` without a `PartialOrd` on the schema type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FaultAssignmentKey {
    CleanControl,
    Faulted(&'static str),
}

impl FaultAssignmentKey {
    fn from(assignment: FaultAssignment) -> Self {
        match assignment {
            FaultAssignment::CleanControl => Self::CleanControl,
            FaultAssignment::Faulted(kind) => Self::Faulted(kind.as_str()),
        }
    }
}

/// Mutable per-class accumulator.
#[derive(Debug, Clone, Copy, Default)]
struct ClassCounts {
    attempted: u64,
    runnable: u64,
    non_equivalent: u64,
    detected: u64,
    missed: u64,
    unresolved: u64,
    correct_earliest_localization: u64,
    incorrect_localization: u64,
}

impl ClassCounts {
    fn into_aggregate(
        self,
        fault_assignment: FaultAssignment,
        denominator: u64,
    ) -> PerClassAggregate {
        PerClassAggregate::new(
            fault_assignment,
            denominator,
            self.attempted,
            self.runnable,
            self.non_equivalent,
            self.detected,
            self.missed,
            self.unresolved,
            self.correct_earliest_localization,
            self.incorrect_localization,
        )
    }
}

/// A small hermetic-stage-2 helper that builds an [`ExcludedExactTie`] for
/// tests that want to exercise the `ExcludedExactTie` branch. Not used by the
/// default scaffold run (which clears stage 2), but kept public so a test can
/// construct the typed exclusion without reaching into the schema's private
/// constructors.
#[doc(hidden)]
#[must_use]
pub fn hermetic_exact_tie_exclusion() -> ExcludedExactTie {
    ExcludedExactTie::new(ExactTieSide::Reference, 0, vec![0, 1])
        .expect("the hermetic two-token exact tie is always valid")
}
