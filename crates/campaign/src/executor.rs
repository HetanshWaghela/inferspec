//! The injected campaign execution surface (WP-08a hermetic scaffold).
//!
//! [`CampaignExecutor`] is the injected execution trait, mirroring WP-03's
//! injected `CalibrationExecutor` and WP-10's injected `ReducePredicate`.
//! The hermetic scaffold has no real adapter: production wiring to a real
//! adapter subprocess is a separate, externally-blocked work-package (paused on
//! W3/llama.cpp). The only executor wired in tests is [`HermeticExecutor`].
//!
//! The executor returns a typed [`ExecOutcome`] (the observed earliest
//! difference, non-equivalence, and detection flag) or a typed
//! [`CampaignExecError`]. It NEVER returns a verdict and NEVER produces a
//! threshold. Detection here means "the executor double flagged a difference
//! at or before the ground-truth earliest point" — the SCAFFOLD definition for
//! the hermetic double; a real adapter's detection semantics are out of scope
//! and deferred.
//!
//! # Nonclaims
//!
//! - The executor does not select an adapter, authorize a program, or
//!   establish a cross-engine comparability identity.
//! - `ExecOutcome` carries no verdict language and no threshold.
//! - `CampaignExecError` is a closed typed error with no verdict language.

use std::collections::HashMap;
use std::fmt;

use inferspec_gen::GeneratedFixture;
use inferspec_schema::{CampaignEntry, EarliestObservable, FaultAssignment, SemanticFaultKind};
use thiserror::Error;

/// The per-case execution context handed to the injected executor.
///
/// Carries the [`CampaignEntry`], the [`GeneratedFixture`] it bound (or its
/// materialized path, supplied opaquely via the store root), the
/// [`FaultAssignment`], and the ground-truth [`EarliestObservable`] for
/// faulted cases — all descriptive. For a clean control the ground-truth
/// earliest point is `None`.
#[derive(Debug, Clone)]
pub struct CaseContext<'a> {
    /// The manifest entry being executed.
    entry: &'a CampaignEntry,
    /// The generated fixture for this entry (clean, or a structurally-valid
    /// provisional variant). Carried for traceability; the hermetic double
    /// does not execute it.
    fixture: &'a GeneratedFixture,
    /// The fault or negative-control assignment fixed before execution.
    fault_assignment: FaultAssignment,
    /// The ground-truth earliest observable, if this is a faulted case.
    ground_truth_earliest: Option<EarliestObservable>,
    /// The hermetic same-engine repeatability signal from the executor double.
    /// The driver feeds this into
    /// [`inferspec_schema::ComparisonPreparation::establish_repeatability`];
    /// the typestate enforces that no differential judgment proceeds without
    /// it.
    evidence_stable: bool,
}

impl<'a> CaseContext<'a> {
    /// Builds one execution context.
    #[must_use]
    pub fn new(
        entry: &'a CampaignEntry,
        fixture: &'a GeneratedFixture,
        fault_assignment: FaultAssignment,
        ground_truth_earliest: Option<EarliestObservable>,
        evidence_stable: bool,
    ) -> Self {
        Self {
            entry,
            fixture,
            fault_assignment,
            ground_truth_earliest,
            evidence_stable,
        }
    }

    /// Returns the manifest entry.
    #[must_use]
    pub fn entry(&self) -> &CampaignEntry {
        self.entry
    }
    /// Returns the generated fixture.
    #[must_use]
    pub fn fixture(&self) -> &GeneratedFixture {
        self.fixture
    }
    /// Returns the fault or negative-control assignment.
    #[must_use]
    pub const fn fault_assignment(&self) -> FaultAssignment {
        self.fault_assignment
    }
    /// Returns the ground-truth earliest observable, if faulted.
    #[must_use]
    pub const fn ground_truth_earliest(&self) -> Option<EarliestObservable> {
        self.ground_truth_earliest
    }
    /// Returns the hermetic same-engine repeatability signal.
    #[must_use]
    pub const fn evidence_stable(&self) -> bool {
        self.evidence_stable
    }
}

/// What the (hermetic double) executor reports for one entry.
///
/// `observed_earliest` is the earliest-difference point the double reports
/// (`None` when it reports no divergence). `non_equivalent` records whether
/// the double reported the clean/faulted runs as non-equivalent. `detected`
/// is the SCAFFOLD detection flag: the double flagged a difference somewhere
/// in the observation path. The driver compares `observed_earliest` to the
/// ground-truth earliest point separately (via `correct_earliest_localization`),
/// so a case may be `detected` at a later point than the ground truth. None of
/// these is a verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecOutcome {
    /// The observed earliest-difference point, or `None` when the double
    /// reports no divergence.
    observed_earliest: Option<EarliestObservable>,
    /// Whether the double reported the clean/faulted runs as non-equivalent.
    non_equivalent: bool,
    /// Whether the double flagged a difference at or before the ground-truth
    /// earliest point (the SCAFFOLD detection definition).
    detected: bool,
}

impl ExecOutcome {
    /// Builds one execution outcome.
    #[must_use]
    pub const fn new(
        observed_earliest: Option<EarliestObservable>,
        non_equivalent: bool,
        detected: bool,
    ) -> Self {
        Self {
            observed_earliest,
            non_equivalent,
            detected,
        }
    }

    /// Returns the observed earliest-difference point, if any.
    #[must_use]
    pub const fn observed_earliest(&self) -> Option<EarliestObservable> {
        self.observed_earliest
    }
    /// Returns whether the double reported non-equivalence.
    #[must_use]
    pub const fn non_equivalent(&self) -> bool {
        self.non_equivalent
    }
    /// Returns the SCAFFOLD detection flag (the double flagged a difference
    /// somewhere in the observation path).
    #[must_use]
    pub const fn detected(&self) -> bool {
        self.detected
    }
}

/// A typed campaign-execution failure. Closed, no verdict language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CampaignExecError {
    /// The bounded executor timed out.
    #[error("campaign executor timed out")]
    Timeout,
    /// A bounded resource was exhausted.
    #[error("a bounded resource was exhausted")]
    ResourceExhaustion,
    /// The adapter failed (spawn, crash, malformed, partial, blob).
    #[error("adapter failed")]
    AdapterFailure,
    /// The fixture changed before execution.
    #[error("fixture changed before execution")]
    FixtureChanged,
    /// Required provenance was unavailable (a typed exclusion, never
    /// equivalence).
    #[error("required provenance unavailable")]
    UnavailableProvenance,
}

/// The campaign execution surface. Injected so the hermetic scaffold has no
/// real adapter; production wiring is a separate, externally-blocked
/// work-package. Mirrors WP-03's `CalibrationExecutor` and WP-10's injected
/// `ReducePredicate`.
///
/// The executor MUST be deterministic for a given context: two `execute`
/// calls on equal contexts MUST return equal outcomes. The driver relies on
/// this for reproducible per-case recording. The executor MUST NOT return a
/// verdict.
pub trait CampaignExecutor {
    /// Runs one entry's fixture through the observation path and returns the
    /// observed earliest-difference point (and the non-equivalence / detection
    /// flags), or a typed [`CampaignExecError`] on failure. Never a verdict.
    ///
    /// # Errors
    ///
    /// Returns [`CampaignExecError`] for any execution, normalization, or
    /// provenance failure. The driver records `attempted == true,
    /// runnable == false` and the typed reason; it never coerces the error to
    /// a verdict or to equivalence.
    fn execute(&self, ctx: &CaseContext<'_>) -> Result<ExecOutcome, CampaignExecError>;
}

/// The outcome spec injected into the hermetic double for one ordinal.
///
/// The double reports `detected`/`non_equivalent`/`observed_earliest` exactly
/// as supplied. `missing` maps to "the double reports no divergence"
/// (`observed_earliest: None, non_equivalent: false, detected: false`).
#[derive(Debug, Clone, Copy)]
pub enum HermeticOutcomeSpec {
    /// The double reports the supplied outcome verbatim.
    Outcome(ExecOutcome),
    /// The double reports no divergence (a clean-like miss).
    Missing,
    /// The double returns the supplied typed error (the case is not runnable).
    Error(CampaignExecError),
}

/// A hermetic executor test double.
///
/// It takes a per-ordinal map of [`HermeticOutcomeSpec`]s so tests control
/// `observed_earliest`/`detected`/`non_equivalent` (or a typed error)
/// precisely. Ordinals not in the map default to "no divergence"
/// (`HermeticOutcomeSpec::Missing`). This double is the ONLY executor wired
/// in tests; production wiring to a real adapter is out of scope and deferred.
///
/// The double does NOT execute the fixture. It only reports the injected
/// outcome for the entry's ordinal.
///
/// `ExecOutcome` and [`CampaignExecError`] are both `Copy`, so
/// [`HermeticOutcomeSpec`] is `Copy` and the double stores it by value.
#[derive(Debug, Default)]
pub struct HermeticExecutor {
    specs: HashMap<u64, HermeticOutcomeSpec>,
}

impl HermeticExecutor {
    /// Builds an empty hermetic executor (every ordinal reports no
    /// divergence).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a hermetic executor from an iterator of `(ordinal, spec)`.
    #[must_use]
    pub fn from_specs<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = (u64, HermeticOutcomeSpec)>,
    {
        Self {
            specs: iter.into_iter().collect(),
        }
    }

    /// Sets the outcome spec for one ordinal.
    pub fn set(&mut self, ordinal: u64, spec: HermeticOutcomeSpec) {
        self.specs.insert(ordinal, spec);
    }

    /// Returns the outcome spec for an ordinal, or `Missing` if unset.
    #[must_use]
    pub fn spec_for(&self, ordinal: u64) -> HermeticOutcomeSpec {
        self.specs
            .get(&ordinal)
            .copied()
            .unwrap_or(HermeticOutcomeSpec::Missing)
    }
}

impl CampaignExecutor for HermeticExecutor {
    fn execute(&self, ctx: &CaseContext<'_>) -> Result<ExecOutcome, CampaignExecError> {
        // The double ignores the fixture and the ground truth; it reports the
        // injected outcome for the entry's ordinal. This is the hermetic
        // contract: tests control exactly what the (would-be) observation path
        // reports.
        match self.spec_for(ctx.entry().ordinal()) {
            HermeticOutcomeSpec::Outcome(outcome) => Ok(outcome),
            HermeticOutcomeSpec::Missing => Ok(ExecOutcome::new(None, false, false)),
            HermeticOutcomeSpec::Error(error) => Err(error),
        }
    }
}

impl fmt::Display for HermeticOutcomeSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Outcome(_) => formatter.write_str("hermetic-outcome"),
            Self::Missing => formatter.write_str("hermetic-missing"),
            Self::Error(error) => write!(formatter, "hermetic-error({error})"),
        }
    }
}

/// Re-exports the fault-assignment helper used by the manifest builder so the
/// driver can group per-class aggregates by the preregistered fault kinds.
#[doc(hidden)]
#[must_use]
pub fn fault_kind_of(assignment: FaultAssignment) -> Option<SemanticFaultKind> {
    match assignment {
        FaultAssignment::CleanControl => None,
        FaultAssignment::Faulted(kind) => Some(kind),
    }
}
