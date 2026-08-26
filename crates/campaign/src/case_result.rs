//! Per-case and per-class evidence recording for the campaign driver (WP-08a).
//!
//! This module carries the **descriptive** evidence a campaign run produces.
//! It encodes no verdict, no alert threshold, no tolerance, and no rate field.
//! A reviewer computes any rate from the raw counts and the fixed denominator
//! carried on [`PerClassAggregate`].
//!
//! The recording mirrors the WP-08 procedure step-6 fields (see
//! `GATE_A_EXECUTION_PLAN.md` §WP-08):
//!
//! - `attempted`, `runnable`, `non_equivalent`, `detected`, `missed`,
//!   `unresolved` as per-case `bool`s;
//! - the ground-truth [`EarliestObservable`] reference (from
//!   [`inferspec_schema::SemanticFault::earliest_observable()`]) and the observed earliest
//!   point reported by the injected executor;
//! - `correct_earliest_localization: Option<bool>` — `None` when not
//!   applicable (clean control, or equivalent/non-triggered), `Some(bool)`
//!   when an observed earliest point exists and is/is not equal to the
//!   ground-truth earliest; and
//! - the per-class raw counts with the FIXED denominator, so the carrier
//!   holds raw counts + denominator and a reviewer computes any rate.
//!
//! # Nonclaims
//!
//! - There is no `pass`/`fail`/`equivalent`/`threshold`/`margin`/`epsilon`
//!   field anywhere on these types. The negative-control alert interpretation
//!   ("very low" unresolved rate) is deferred: the carrier records `unresolved`
//!   counts but computes no alert threshold and emits no verdict about whether
//!   the negative control "passed".
//! - [`EarliestObservable`] has no public `PartialEq` on the schema side that we
//!   may rely on (we must not edit the schema crate). Two earliest points are
//!   equal iff their `kind.as_str()`, `layer`, and `position` all match. This
//!   module defines a private [`earliest_observable_eq`] helper for that test;
//!   it does not invent a new identity.

use inferspec_schema::{
    ComparisonOutcome, EarliestObservable, EarliestObservableKind, FaultAssignment,
};
use serde::{Deserialize, Serialize};

// ===========================================================================
// Canonical-JSON (strict RFC-8785) serialization for the evidence carriers.
// ===========================================================================
//
// The campaign evidence carriers (`PerCaseResult`, `PerClassAggregate`,
// `CampaignOutcome`) are descriptive records a reviewer audits after a run.
// `plan.md` §6 requires per-case results "traceable to canonical manifests and
// per-case results", so the carriers serialize as strict RFC-8785 canonical
// JSON via `inferspec_schema::canonical_json::to_vec` / `from_slice` (never
// `serde_json::to_vec_pretty`).
//
// The schema types embedded in the carriers (`FaultAssignment`,
// `EarliestObservable`) do not derive `Serialize`/`Deserialize` in the schema
// crate (the schema's manifest serialization uses private `Raw*` intermediates).
// We must NOT edit the schema crate, so we define `#[serde(with = ...)]` modules
// here whose wire shape EXACTLY matches the schema's private `RawFaultAssignment`
// (`crates/schema/src/campaign_manifest.rs`) and `RawEarliestObservable`
// (`crates/schema/src/fault_ground_truth.rs`) so a campaign-serialized evidence
// record is byte-compatible with the manifest's serialization of the same
// values. The round-trip + byte-compatibility tests in
// `tests/canonical_serialization.rs` pin this contract.
// ===========================================================================

/// Serde module for [`FaultAssignment`], matching the schema's private
/// `RawFaultAssignment` wire shape: `"clean_control"` for the unit variant and
/// `{"faulted":{"kind":"rope_position"}}` for the struct variant.
mod fault_assignment_serde {
    use super::{FaultAssignment, semantic_fault_kind_from_str};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum Repr {
        CleanControl,
        Faulted { kind: String },
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde's `with` convention passes `&T`; the module signature is fixed"
    )]
    pub(super) fn serialize<S>(value: &FaultAssignment, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let repr = match value {
            FaultAssignment::CleanControl => Repr::CleanControl,
            FaultAssignment::Faulted(kind) => Repr::Faulted {
                kind: kind.as_str().to_owned(),
            },
        };
        repr.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<FaultAssignment, D::Error>
    where
        D: Deserializer<'de>,
    {
        let repr = Repr::deserialize(deserializer)?;
        Ok(match repr {
            Repr::CleanControl => FaultAssignment::CleanControl,
            Repr::Faulted { kind } => {
                let parsed = semantic_fault_kind_from_str(&kind).ok_or_else(|| {
                    serde::de::Error::custom(format!("unknown semantic fault kind `{kind}`"))
                })?;
                FaultAssignment::Faulted(parsed)
            }
        })
    }
}

/// Parses a [`SemanticFaultKind`] from its canonical `as_str()` wire string.
/// Mirrors the schema's private `fault_kind_from_raw` closed mapping so the
/// campaign crate's deserialization accepts exactly the closed v0 kinds.
#[must_use]
fn semantic_fault_kind_from_str(s: &str) -> Option<inferspec_schema::SemanticFaultKind> {
    use inferspec_schema::SemanticFaultKind;
    [
        SemanticFaultKind::RopePosition,
        SemanticFaultKind::WeightTransposition,
        SemanticFaultKind::KvKeyPositionAdvance,
        SemanticFaultKind::MlpOutputContributionOmission,
        SemanticFaultKind::AttentionSelfOnlyMask,
    ]
    .into_iter()
    .find(|kind| kind.as_str() == s)
}

/// Serde module for [`EarliestObservable`], matching the schema's private
/// `RawEarliestObservable` wire shape:
/// `{"kind":"attention_query_post_rope","layer":0,"position":1}`.
mod earliest_observable_serde {
    use super::{EarliestObservable, EarliestObservableKind};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub(super) enum KindRepr {
        AttentionQueryPostRope,
        AttentionKeyPostRope,
        AttentionProbabilities,
        BlockResidOut,
    }

    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(super) struct Repr {
        kind: KindRepr,
        layer: u32,
        position: u32,
    }

    /// Reconstructs an [`EarliestObservable`] from a parsed [`Repr`]. Shared by
    /// the direct deserialize path and the `Option` deserialize path.
    pub(super) fn from_repr(repr: &Repr) -> EarliestObservable {
        use super::EarliestObservableKind;
        let kind = match repr.kind {
            KindRepr::AttentionQueryPostRope => EarliestObservableKind::AttentionQueryPostRope,
            KindRepr::AttentionKeyPostRope => EarliestObservableKind::AttentionKeyPostRope,
            KindRepr::AttentionProbabilities => EarliestObservableKind::AttentionProbabilities,
            KindRepr::BlockResidOut => EarliestObservableKind::BlockResidOut,
        };
        match kind {
            EarliestObservableKind::AttentionQueryPostRope => {
                EarliestObservable::attention_query_post_rope(repr.layer, repr.position)
            }
            EarliestObservableKind::AttentionKeyPostRope => {
                EarliestObservable::attention_key_post_rope(repr.layer, repr.position)
            }
            EarliestObservableKind::AttentionProbabilities => {
                EarliestObservable::attention_probabilities(repr.layer, repr.position)
            }
            EarliestObservableKind::BlockResidOut => {
                EarliestObservable::block_resid_out(repr.layer, repr.position)
            }
        }
    }

    pub(super) fn serialize<S>(value: &EarliestObservable, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let repr = Repr {
            kind: match value.kind() {
                EarliestObservableKind::AttentionQueryPostRope => KindRepr::AttentionQueryPostRope,
                EarliestObservableKind::AttentionKeyPostRope => KindRepr::AttentionKeyPostRope,
                EarliestObservableKind::AttentionProbabilities => KindRepr::AttentionProbabilities,
                EarliestObservableKind::BlockResidOut => KindRepr::BlockResidOut,
            },
            layer: value.layer(),
            position: value.position(),
        };
        repr.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<EarliestObservable, D::Error>
    where
        D: Deserializer<'de>,
    {
        let repr = Repr::deserialize(deserializer)?;
        Ok(from_repr(&repr))
    }
}

/// Serde module for `Option<EarliestObservable>` (the observed earliest point,
/// which is `None` when the executor reports no divergence). Serializes `None`
/// as JSON `null` and `Some(eo)` via [`earliest_observable_serde`]'s shape.
mod observed_earliest_serde {
    use super::EarliestObservable;
    use serde::{Deserialize, Deserializer, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "serde's `with` convention passes `&Option<T>`; the module signature is fixed"
    )]
    pub(super) fn serialize<S>(
        value: &Option<EarliestObservable>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match value {
            None => serializer.serialize_none(),
            Some(eo) => super::earliest_observable_serde::serialize(eo, serializer),
        }
    }

    pub(super) fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<Option<EarliestObservable>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<super::earliest_observable_serde::Repr>::deserialize(deserializer)?;
        Ok(opt.map(|repr| super::earliest_observable_serde::from_repr(&repr)))
    }
}

/// Returns `true` iff two [`EarliestObservable`]s are equal by content.
///
/// Two earliest points are equal iff their [`inferspec_schema::EarliestObservableKind::as_str`],
/// `layer`, and `position` all match. This is the documented equality rule for
/// the campaign scaffold; it does not introduce a new identity type and does
/// not add a `PartialEq` impl to the schema crate (which we must not edit).
#[must_use]
pub fn earliest_observable_eq(a: EarliestObservable, b: EarliestObservable) -> bool {
    a.kind().as_str() == b.kind().as_str() && a.layer() == b.layer() && a.position() == b.position()
}

/// One per-case result.
///
/// Carries NO verdict: `detected`/`missed`/`unresolved` are descriptive
/// booleans derived from the executor outcome versus the ground-truth
/// [`EarliestObservable`]. `correct_earliest_localization` compares the
/// observed earliest point (from the executor double) to the ground-truth
/// earliest point.
///
/// The `comparison_outcome` is the policy-bound [`ComparisonOutcome`] the
/// typestate produced for this case. Under the unavailable v0 policy the only
/// production-reachable variants are [`ComparisonOutcome::ExcludedExactTie`]
/// and [`ComparisonOutcome::PolicyUnavailable`]; a verdict variant is never
/// produced (see `WP-07` sealed proof tokens).
///
/// The six `bool` fields (`attempted`, `runnable`, `non_equivalent`,
/// `detected`, `missed`, `unresolved`) are exactly the `WP-08` procedure
/// step-6 descriptive flags; they are not a state machine and cannot be
/// collapsed into enums without losing the per-case traceability the procedure
/// requires.
#[expect(
    clippy::struct_excessive_bools,
    reason = "the six bools are the exact WP-08 procedure step-6 descriptive flags"
)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PerCaseResult {
    /// The consecutive campaign ordinal this case occupies.
    ordinal: u64,
    /// The full-range generation seed for this case.
    seed: u64,
    /// The fault or negative-control assignment fixed before execution.
    #[serde(with = "fault_assignment_serde")]
    fault_assignment: FaultAssignment,
    /// Whether this case was attempted (an entry was driven through the
    /// preparation typestate). An entry that errored before the executor was
    /// consulted has `attempted == true` and `runnable == false`.
    attempted: bool,
    /// Whether the entry was runnable: the executor returned an
    /// [`crate::ExecOutcome`] rather than a [`crate::CampaignExecError`].
    runnable: bool,
    /// Whether the executor double reported the clean/faulted runs as
    /// non-equivalent (a divergence was observable).
    non_equivalent: bool,
    /// Whether the executor double flagged a difference somewhere in the
    /// observation path. SCAFFOLD definition for the hermetic double; a real
    /// adapter's detection semantics are out of scope. The driver compares the
    /// observed earliest point to the ground-truth earliest point separately
    /// via `correct_earliest_localization`.
    detected: bool,
    /// Whether a faulted case was not detected (`detected == false` for a
    /// faulted entry).
    missed: bool,
    /// Whether the case is unresolved. For a clean control this records that
    /// the negative control flagged a difference (a false positive) — the
    /// carrier records this but computes NO alert threshold and emits NO
    /// verdict. For a faulted case this records that the executor could not
    /// resolve a divergence.
    unresolved: bool,
    /// The ground-truth earliest observable for a faulted case, or a
    /// `block_resid_out(0,0)` sentinel for a clean control (where it is not
    /// applicable; see [`Self::correct_earliest_localization`]).
    #[serde(with = "earliest_observable_serde")]
    ground_truth_earliest: EarliestObservable,
    /// The observed earliest-difference point reported by the executor double,
    /// or `None` when the double reports no divergence.
    #[serde(with = "observed_earliest_serde")]
    observed_earliest: Option<EarliestObservable>,
    /// `None` when localization is not applicable (clean control, or an
    /// equivalent/non-triggered faulted case with no observed earliest point);
    /// `Some(true)`/`Some(false)` when an observed earliest point exists and
    /// is/is not equal to the ground-truth earliest.
    correct_earliest_localization: Option<bool>,
    /// The policy-bound comparison outcome the typestate produced for this
    /// case. Production-reachable variants are `ExcludedExactTie` and
    /// `PolicyUnavailable` only; never a verdict.
    comparison_outcome: ComparisonOutcome,
}

impl PerCaseResult {
    /// Builds one per-case result.
    ///
    /// This constructor is descriptive: it stores exactly the fields supplied.
    /// It does not derive any rate, threshold, or verdict. The caller (the
    /// driver) computes the descriptive booleans from the executor outcome
    /// versus the ground truth.
    #[expect(
        clippy::too_many_arguments,
        clippy::fn_params_excessive_bools,
        reason = "the six bool parameters are the exact WP-08 procedure step-6 descriptive flags"
    )]
    #[must_use]
    pub fn new(
        ordinal: u64,
        seed: u64,
        fault_assignment: FaultAssignment,
        attempted: bool,
        runnable: bool,
        non_equivalent: bool,
        detected: bool,
        missed: bool,
        unresolved: bool,
        ground_truth_earliest: EarliestObservable,
        observed_earliest: Option<EarliestObservable>,
        correct_earliest_localization: Option<bool>,
        comparison_outcome: ComparisonOutcome,
    ) -> Self {
        Self {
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
            correct_earliest_localization,
            comparison_outcome,
        }
    }

    /// Returns the campaign ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        self.ordinal
    }
    /// Returns the generation seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }
    /// Returns the fault or negative-control assignment.
    #[must_use]
    pub const fn fault_assignment(&self) -> FaultAssignment {
        self.fault_assignment
    }
    /// Returns whether the case was attempted.
    #[must_use]
    pub const fn attempted(&self) -> bool {
        self.attempted
    }
    /// Returns whether the case was runnable.
    #[must_use]
    pub const fn runnable(&self) -> bool {
        self.runnable
    }
    /// Returns whether the executor double reported non-equivalence.
    #[must_use]
    pub const fn non_equivalent(&self) -> bool {
        self.non_equivalent
    }
    /// Returns whether the executor double flagged a difference at or before
    /// the ground-truth earliest point.
    #[must_use]
    pub const fn detected(&self) -> bool {
        self.detected
    }
    /// Returns whether a faulted case was missed (not detected).
    #[must_use]
    pub const fn missed(&self) -> bool {
        self.missed
    }
    /// Returns whether the case is unresolved.
    ///
    /// For a clean control this records a false-positive flag from the
    /// negative control. The carrier computes NO alert threshold and emits NO
    /// verdict about whether the negative control "passed".
    #[must_use]
    pub const fn unresolved(&self) -> bool {
        self.unresolved
    }
    /// Returns the ground-truth earliest observable reference.
    #[must_use]
    pub const fn ground_truth_earliest(&self) -> EarliestObservable {
        self.ground_truth_earliest
    }
    /// Returns the observed earliest-difference point, if any.
    #[must_use]
    pub const fn observed_earliest(&self) -> Option<EarliestObservable> {
        self.observed_earliest
    }
    /// Returns the earliest-localization correctness, if applicable.
    #[must_use]
    pub const fn correct_earliest_localization(&self) -> Option<bool> {
        self.correct_earliest_localization
    }
    /// Returns the policy-bound comparison outcome.
    ///
    /// Production-reachable variants are `ExcludedExactTie` and
    /// `PolicyUnavailable` only; never a verdict.
    #[must_use]
    pub fn comparison_outcome(&self) -> &ComparisonOutcome {
        &self.comparison_outcome
    }

    /// Serializes this per-case result as strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if canonical serialization fails.
    pub fn to_canonical_json(
        &self,
    ) -> Result<Vec<u8>, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::to_vec(self)
    }

    /// Parses a per-case result from strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error for non-canonical JSON, unknown fields, or a verdict
    /// outcome tag (the embedded [`ComparisonOutcome`] custom `Deserialize`
    /// rejects verdict tags in non-test builds, preserving the WP-07 seal).
    pub fn from_canonical_json(
        bytes: &[u8],
    ) -> Result<Self, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::from_slice(bytes)
    }
}

/// One per-class aggregate over the per-case results for a single
/// [`FaultAssignment`] (one of the five preregistered
/// [`inferspec_schema::SemanticFaultKind`] classes, or [`FaultAssignment::CleanControl`]).
///
/// This carries the WP-08 procedure-step-6 fields as raw `u64` counts plus the
/// FIXED denominator (the count of `Faulted(kind)` entries, or `CleanControl`
/// entries, computed from the manifest before execution). Rates are NOT
/// stored as floats: the carrier holds raw counts + the fixed denominator so
/// a reviewer computes any rate. A rate field would invite thresholding.
///
/// There is NO `pass`/`fail`/`equivalent`/`threshold` field. The
/// negative-control alert interpretation ("very low" unresolved rate) is
/// deferred: `unresolved` is a raw count and the carrier computes no alert.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct PerClassAggregate {
    /// The fault or negative-control assignment this aggregate covers.
    #[serde(with = "fault_assignment_serde")]
    fault_assignment: FaultAssignment,
    /// The FIXED denominator: the number of entries in the manifest with this
    /// assignment, fixed before execution. No seed shopping — an invalid
    /// fixture is a recorded failure, never replaced by another seed.
    denominator: u64,
    /// Count of attempted cases for this class.
    attempted: u64,
    /// Count of runnable cases (the executor returned an outcome, not an
    /// error). Excluded from this count: cases where the executor errored.
    runnable: u64,
    /// Count of cases the executor double reported as non-equivalent.
    non_equivalent: u64,
    /// Count of cases the executor double flagged at or before the
    /// ground-truth earliest point.
    detected: u64,
    /// Count of faulted cases not detected.
    missed: u64,
    /// Count of unresolved cases. For the clean control this is the raw
    /// false-positive count; the carrier computes NO alert threshold.
    unresolved: u64,
    /// Count of cases whose observed earliest point equaled the ground-truth
    /// earliest point (localization was correct).
    correct_earliest_localization: u64,
    /// Count of faulted cases whose observed earliest point existed but did
    /// not equal the ground-truth earliest point (localization was incorrect).
    incorrect_localization: u64,
}

impl PerClassAggregate {
    /// Builds one per-class aggregate from the fixed denominator and the raw
    /// counts. The caller computes the counts by grouping the per-case
    /// results; this constructor stores them and computes nothing.
    #[expect(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        fault_assignment: FaultAssignment,
        denominator: u64,
        attempted: u64,
        runnable: u64,
        non_equivalent: u64,
        detected: u64,
        missed: u64,
        unresolved: u64,
        correct_earliest_localization: u64,
        incorrect_localization: u64,
    ) -> Self {
        Self {
            fault_assignment,
            denominator,
            attempted,
            runnable,
            non_equivalent,
            detected,
            missed,
            unresolved,
            correct_earliest_localization,
            incorrect_localization,
        }
    }

    /// Returns the fault or negative-control assignment.
    #[must_use]
    pub const fn fault_assignment(&self) -> FaultAssignment {
        self.fault_assignment
    }
    /// Returns the FIXED denominator (entries in the manifest with this
    /// assignment, fixed before execution).
    #[must_use]
    pub const fn denominator(&self) -> u64 {
        self.denominator
    }
    /// Returns the attempted count.
    #[must_use]
    pub const fn attempted(&self) -> u64 {
        self.attempted
    }
    /// Returns the runnable count.
    #[must_use]
    pub const fn runnable(&self) -> u64 {
        self.runnable
    }
    /// Returns the non-equivalent count.
    #[must_use]
    pub const fn non_equivalent(&self) -> u64 {
        self.non_equivalent
    }
    /// Returns the detected count.
    #[must_use]
    pub const fn detected(&self) -> u64 {
        self.detected
    }
    /// Returns the missed count.
    #[must_use]
    pub const fn missed(&self) -> u64 {
        self.missed
    }
    /// Returns the unresolved count (raw; no alert threshold computed).
    #[must_use]
    pub const fn unresolved(&self) -> u64 {
        self.unresolved
    }
    /// Returns the correct-earliest-localization count.
    #[must_use]
    pub const fn correct_earliest_localization(&self) -> u64 {
        self.correct_earliest_localization
    }
    /// Returns the incorrect-localization count.
    #[must_use]
    pub const fn incorrect_localization(&self) -> u64 {
        self.incorrect_localization
    }

    /// Serializes this per-class aggregate as strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if canonical serialization fails.
    pub fn to_canonical_json(
        &self,
    ) -> Result<Vec<u8>, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::to_vec(self)
    }

    /// Parses a per-class aggregate from strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error for non-canonical JSON or unknown fields.
    pub fn from_canonical_json(
        bytes: &[u8],
    ) -> Result<Self, inferspec_schema::canonical_json::CanonicalJsonError> {
        inferspec_schema::canonical_json::from_slice(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earliest_observable_eq_matches_all_three_components() {
        let base = EarliestObservable::attention_query_post_rope(0, 1);
        let same = EarliestObservable::attention_query_post_rope(0, 1);
        assert!(earliest_observable_eq(base, same));

        let other_kind = EarliestObservable::attention_key_post_rope(0, 1);
        assert!(!earliest_observable_eq(base, other_kind));

        let other_layer = EarliestObservable::attention_query_post_rope(1, 1);
        assert!(!earliest_observable_eq(base, other_layer));

        let other_position = EarliestObservable::attention_query_post_rope(0, 2);
        assert!(!earliest_observable_eq(base, other_position));
    }
}
