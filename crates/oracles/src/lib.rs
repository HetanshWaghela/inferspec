//! Scientific comparison oracles for `InferSpec`.

pub mod calibration;
pub mod metrics;

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

use inferspec_normalize::{
    ExecutionContextId, NormalizedRun, ObservationAvailability, ObservationFamily, ProfileId,
};

pub use metrics::{
    MarginToFlip, MarginValue, MetricError, MetricSide, Norm, SqnrMeasurement, SqnrValue,
    TopKRankAgreement, margin_to_flip, sqnr, top_k_rank_agreement,
};

pub use calibration::{
    CalibrationDerivationError, DerivedExactTieControl, DerivedNearTieControl, DerivedPairEvidence,
    DerivedSameEngineEvidence, V0_TOP_K, derive_exact_tie_control, derive_near_tie_control,
    derive_pair_evidence, derive_same_engine_evidence,
};

const PROFILE_SCHEMA: &str = "inferspec.comparison-profile";
const COMMITTED_PROFILE_BYTES: &[u8] =
    include_bytes!("../../../spec/profiles/v0-comparison-policy.json");
const EXPECTED_PROFILE_BYTES: &[u8] = br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#;

/// Whether an architect-reviewed comparison policy is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyAvailability {
    /// No policy is defined, so the corresponding comparison must stop.
    Unavailable,
}

/// The exact committed v0 comparison-profile artifact.
///
/// Fields are private and the only constructor accepts the exact reviewed
/// canonical bytes, so callers cannot add a tolerance or policy bypass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComparisonProfile {
    id: ProfileId,
}

impl ComparisonProfile {
    /// Loads only the exact reviewed v0 canonical bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ProfileLoadError`] for whitespace, reordered or duplicate
    /// keys, an unknown key, a tolerance key, or any schema/value change.
    pub fn load(bytes: &[u8]) -> Result<Self, ProfileLoadError> {
        if bytes == EXPECTED_PROFILE_BYTES {
            let id = ProfileId::from_canonical_bytes(bytes).map_err(|_| ProfileLoadError)?;
            Ok(Self { id })
        } else {
            Err(ProfileLoadError)
        }
    }

    /// Loads the committed repository artifact through the same strict path.
    ///
    /// # Errors
    ///
    /// Returns [`ProfileLoadError`] if the committed file no longer contains
    /// the exact reviewed canonical bytes.
    pub fn load_committed() -> Result<Self, ProfileLoadError> {
        Self::load(COMMITTED_PROFILE_BYTES)
    }

    /// Returns the exact comparison-profile schema name.
    #[must_use]
    pub const fn schema(self) -> &'static str {
        PROFILE_SCHEMA
    }

    /// Returns the immutable comparison-artifact schema version.
    #[must_use]
    pub const fn schema_version(self) -> u32 {
        0
    }

    /// Returns the immutable mathematical-profile version.
    #[must_use]
    pub const fn profile_version(self) -> u32 {
        0
    }

    /// Returns the domain-separated identity of the exact canonical artifact.
    #[must_use]
    pub const fn id(self) -> ProfileId {
        self.id
    }

    /// Reports that no near-tie policy is currently reviewed.
    #[must_use]
    pub const fn near_tie_policy(self) -> PolicyAvailability {
        PolicyAvailability::Unavailable
    }

    /// Reports that no numerical comparison policy is currently reviewed.
    #[must_use]
    pub const fn numeric_comparison_policy(self) -> PolicyAvailability {
        PolicyAvailability::Unavailable
    }
}

/// Failure to load the exact committed comparison profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfileLoadError;

impl fmt::Display for ProfileLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("comparison profile is not the exact reviewed canonical v0 artifact")
    }
}

impl Error for ProfileLoadError {}

/// Invalid input to a same-engine repeatability probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatabilityError {
    /// Fewer than two repetitions were supplied.
    InsufficientRuns {
        /// Actual number of supplied repetitions.
        actual: usize,
    },
    /// At least one repetition has a different controlled execution context.
    ContextMismatch,
}

impl fmt::Display for RepeatabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientRuns { actual } => {
                write!(
                    formatter,
                    "repeatability requires at least two runs, got {actual}"
                )
            }
            Self::ContextMismatch => formatter
                .write_str("repeatability runs do not share one controlled execution context"),
        }
    }
}

impl Error for RepeatabilityError {}

/// Exact same-context output variation observed by a repeatability probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelfNoise {
    execution_context_id: ExecutionContextId,
    run_count: usize,
    distinct_output_count: usize,
}

impl SelfNoise {
    /// Returns the controlled execution identity shared by all repetitions.
    #[must_use]
    pub const fn execution_context_id(self) -> ExecutionContextId {
        self.execution_context_id
    }

    /// Returns the number of repetitions measured.
    #[must_use]
    pub const fn run_count(self) -> usize {
        self.run_count
    }

    /// Returns the number of distinct exact normalized output identities.
    #[must_use]
    pub const fn distinct_output_count(self) -> usize {
        self.distinct_output_count
    }
}

/// Opaque proof that at least two same-context runs had one exact [`RunId`](inferspec_normalize::NormalizedRun::run_id).
///
/// There is no public constructor. Downstream comparison preparation requires
/// this value, so a nondeterministic probe cannot reach token comparison.
#[derive(Debug)]
pub struct StableRepeatability<'a> {
    evidence: StableEvidence<'a, NormalizedRun>,
}

impl StableRepeatability<'_> {
    /// Returns the controlled execution identity of the repetitions.
    #[must_use]
    pub fn execution_context_id(&self) -> ExecutionContextId {
        self.evidence.baseline.execution_context_id()
    }

    /// Returns the number of exact repetitions measured.
    #[must_use]
    pub const fn run_count(&self) -> usize {
        self.evidence.run_count
    }
}

/// Result of measuring one engine in one controlled execution context.
#[derive(Debug)]
pub enum RepeatabilityAssessment<'a> {
    /// All repetitions have one exact run identity.
    Stable(StableRepeatability<'a>),
    /// At least one exact output bit or other normalized result changed.
    Nondeterministic(SelfNoise),
}

/// Same-engine, same-context repeatability measurement.
pub struct RepeatabilityProbe;

impl RepeatabilityProbe {
    /// Measures exact normalized run identity over at least two repetitions.
    ///
    /// [`ExecutionContextId`] is used only inside this same-engine probe. It is
    /// not a cross-engine comparability identity. Exact [`NormalizedRun::run_id`]
    /// comparison preserves signed-zero and every other normalized output bit.
    ///
    /// # Errors
    ///
    /// Returns [`RepeatabilityError`] when fewer than two runs are supplied or
    /// their controlled execution contexts differ. A context mismatch is invalid
    /// input, not self-noise.
    pub fn measure<'a>(
        runs: &'a [&'a NormalizedRun],
    ) -> Result<RepeatabilityAssessment<'a>, RepeatabilityError> {
        match measure_evidence(runs)? {
            ProbeStatus::Stable(evidence) => {
                Ok(RepeatabilityAssessment::Stable(StableRepeatability {
                    evidence,
                }))
            }
            ProbeStatus::Nondeterministic {
                run_count,
                distinct_output_count,
            } => Ok(RepeatabilityAssessment::Nondeterministic(SelfNoise {
                execution_context_id: runs[0].execution_context_id(),
                run_count,
                distinct_output_count,
            })),
        }
    }
}

trait RunEvidence {
    fn execution_context_bits(&self) -> [u8; 32];
    fn run_identity_bits(&self) -> [u8; 32];
    fn final_logits(&self) -> Result<&[f64], TieClassificationError>;
}

impl RunEvidence for NormalizedRun {
    fn execution_context_bits(&self) -> [u8; 32] {
        *self.execution_context_id().as_bytes()
    }

    fn run_identity_bits(&self) -> [u8; 32] {
        *self.run_id().as_bytes()
    }

    fn final_logits(&self) -> Result<&[f64], TieClassificationError> {
        extract_final_logits(self)
    }
}

#[derive(Debug, PartialEq)]
struct StableEvidence<'a, T> {
    baseline: &'a T,
    run_count: usize,
}

#[derive(Debug, PartialEq)]
enum ProbeStatus<'a, T> {
    Stable(StableEvidence<'a, T>),
    Nondeterministic {
        run_count: usize,
        distinct_output_count: usize,
    },
}

fn measure_evidence<'a, T: RunEvidence>(
    runs: &'a [&'a T],
) -> Result<ProbeStatus<'a, T>, RepeatabilityError> {
    if runs.len() < 2 {
        return Err(RepeatabilityError::InsufficientRuns { actual: runs.len() });
    }
    let context_id = runs[0].execution_context_bits();
    if runs
        .iter()
        .any(|run| run.execution_context_bits() != context_id)
    {
        return Err(RepeatabilityError::ContextMismatch);
    }
    let distinct_output_count = runs
        .iter()
        .map(|run| run.run_identity_bits())
        .collect::<BTreeSet<_>>()
        .len();
    if distinct_output_count > 1 {
        return Ok(ProbeStatus::Nondeterministic {
            run_count: runs.len(),
            distinct_output_count,
        });
    }
    Ok(ProbeStatus::Stable(StableEvidence {
        baseline: runs[0],
        run_count: runs.len(),
    }))
}

/// Exact classification of the greatest final logit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactTieClassification {
    /// Exactly one token has the greatest numeric logit.
    Unique {
        /// The unique greatest-logit token ID.
        winner_token_id: u32,
    },
    /// At least two tokens have numerically equal greatest logits.
    Tied {
        /// The deterministic v0 winner, always the lowest tied token ID.
        winner_token_id: u32,
        /// Every greatest-logit token ID in ascending order.
        tied_token_ids: Vec<u32>,
    },
}

impl ExactTieClassification {
    /// Returns the deterministic lowest-ID winner.
    #[must_use]
    pub const fn winner_token_id(&self) -> u32 {
        match self {
            Self::Unique { winner_token_id }
            | Self::Tied {
                winner_token_id, ..
            } => *winner_token_id,
        }
    }

    /// Reports whether more than one token shares the greatest numeric logit.
    #[must_use]
    pub const fn is_tied(&self) -> bool {
        matches!(self, Self::Tied { .. })
    }
}

/// Failure to extract or classify mandatory final logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TieClassificationError {
    /// A run contains no evaluated position.
    MissingFinalPosition,
    /// The mandatory final-logits capability is absent.
    FinalLogitsUnavailable,
    /// The capability exists but the final evaluated observation is missing.
    FinalLogitsMissing,
    /// The final-logit vector is empty.
    EmptyFinalLogits,
    /// A non-finite value reached this defensive boundary.
    NonFiniteLogit {
        /// Token ID whose logit was non-finite.
        token_id: u32,
    },
    /// A vocabulary index cannot be represented as a v0 token ID.
    TokenIdOverflow,
}

impl fmt::Display for TieClassificationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFinalPosition => {
                formatter.write_str("run has no final evaluated position")
            }
            Self::FinalLogitsUnavailable => formatter.write_str("final logits are unavailable"),
            Self::FinalLogitsMissing => formatter.write_str("final logits are missing"),
            Self::EmptyFinalLogits => formatter.write_str("final logits are empty"),
            Self::NonFiniteLogit { token_id } => {
                write!(formatter, "final logit for token {token_id} is non-finite")
            }
            Self::TokenIdOverflow => formatter.write_str("vocabulary index exceeds v0 token IDs"),
        }
    }
}

impl Error for TieClassificationError {}

/// Extracts the mandatory final-logit vector from a normalized run.
///
/// This is the single policy-inert observation path used by exact-tie
/// classification and calibration evidence builders. It does not compare the
/// values, select a numerical rule, or issue a verdict.
///
/// # Errors
///
/// Returns [`TieClassificationError`] when the run has no evaluated position,
/// does not advertise final logits, or omits the advertised final-position
/// observation. Finite and nonempty validation remains the responsibility of
/// the consuming operation so it can return the precise typed boundary error.
pub fn extract_final_logits(run: &NormalizedRun) -> Result<&[f64], TieClassificationError> {
    let final_position = run
        .committed_positions()
        .checked_sub(1)
        .ok_or(TieClassificationError::MissingFinalPosition)?;
    let ObservationAvailability::Available(_) = run.availability(ObservationFamily::FinalLogits)
    else {
        return Err(TieClassificationError::FinalLogitsUnavailable);
    };
    run.observations()
        .find(|observation| {
            observation.logical_point().family() == ObservationFamily::FinalLogits
                && observation.position_range().start() == final_position
        })
        .map(inferspec_normalize::CanonicalObservation::values)
        .ok_or(TieClassificationError::FinalLogitsMissing)
}

/// Classifies an exact top-logit tie at the final evaluated position.
///
/// Numeric IEEE equality is intentional: `+0.0` and `-0.0` tie here even
/// though their exact output bits differ for repeatability identity.
///
/// # Errors
///
/// Returns [`TieClassificationError`] if mandatory final logits cannot be
/// extracted or a defensive finite/nonempty condition fails.
pub fn classify_exact_top_tie(
    run: &NormalizedRun,
) -> Result<ExactTieClassification, TieClassificationError> {
    classify_logits(run.final_logits()?)
}

fn classify_logits(logits: &[f64]) -> Result<ExactTieClassification, TieClassificationError> {
    if logits.is_empty() {
        return Err(TieClassificationError::EmptyFinalLogits);
    }
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(TieClassificationError::NonFiniteLogit {
                token_id: u32::try_from(index)
                    .map_err(|_| TieClassificationError::TokenIdOverflow)?,
            });
        }
    }
    let mut winner = 0_usize;
    for index in 1..logits.len() {
        if logits[index] > logits[winner] {
            winner = index;
        }
    }
    let maximum = logits[winner];
    let tied_token_ids = logits
        .iter()
        .enumerate()
        .filter(|(_, value)| (**value).partial_cmp(&maximum) == Some(Ordering::Equal))
        .map(|(index, _)| u32::try_from(index).map_err(|_| TieClassificationError::TokenIdOverflow))
        .collect::<Result<Vec<_>, _>>()?;
    let winner_token_id = tied_token_ids[0];
    if tied_token_ids.len() == 1 {
        Ok(ExactTieClassification::Unique { winner_token_id })
    } else {
        Ok(ExactTieClassification::Tied {
            winner_token_id,
            tied_token_ids,
        })
    }
}

/// Side of a two-implementation preparation boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonSide {
    /// Normative/reference side.
    Reference,
    /// Candidate implementation side.
    Candidate,
}

/// Deferred comparison policy whose absence stopped preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonPolicyKind {
    /// The reviewed near-tie region is unavailable.
    NearTie,
    /// The reviewed numerical comparison rule is unavailable.
    NumericComparison,
}

/// Terminal result of comparator preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComparisonPreparation {
    /// An exact greatest-logit tie excluded token-level comparison.
    ExcludedExactTie {
        /// Side on which the first exact tie was found.
        side: ComparisonSide,
        /// Deterministic lowest-ID winner.
        winner_token_id: u32,
        /// All tied maximum token IDs in ascending order.
        tied_token_ids: Vec<u32>,
    },
    /// A test-only reviewed near-tie boundary excluded comparison.
    #[cfg(test)]
    ExcludedNearTie {
        /// Side on which the first near tie was found.
        side: ComparisonSide,
        /// Greatest minus second-greatest logit.
        margin: u64,
    },
    /// The required architect-reviewed policy is unavailable.
    PolicyUnavailable {
        /// First unavailable policy in the preparation order.
        policy: ComparisonPolicyKind,
    },
    /// Boundary result available only while compiling this crate's unit tests.
    #[cfg(test)]
    TestOnlyCompared(TestComparison),
}

/// Invalid normalized evidence at comparator preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComparisonError {
    /// Mandatory final-logit classification failed closed.
    TieClassification {
        /// Side carrying invalid evidence.
        side: ComparisonSide,
        /// Exact defensive failure.
        source: TieClassificationError,
    },
    /// Test-only numeric mechanics received different vocabulary lengths.
    #[cfg(test)]
    LogitLengthMismatch,
}

impl fmt::Display for ComparisonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TieClassification { side, source } => {
                write!(formatter, "{side:?} tie classification failed: {source}")
            }
            #[cfg(test)]
            Self::LogitLengthMismatch => formatter.write_str("final-logit lengths differ"),
        }
    }
}

impl Error for ComparisonError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TieClassification { source, .. } => Some(source),
            #[cfg(test)]
            Self::LogitLengthMismatch => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NearTiePolicy {
    #[cfg(test)]
    maximum_margin: Option<f64>,
}

impl NearTiePolicy {
    const fn unavailable() -> Self {
        Self {
            #[cfg(test)]
            maximum_margin: None,
        }
    }

    fn threshold(self) -> Option<f64> {
        #[cfg(test)]
        {
            self.maximum_margin
        }
        #[cfg(not(test))]
        {
            let _ = self;
            None
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NumericPolicy {
    #[cfg(test)]
    absolute: Option<f64>,
}

impl NumericPolicy {
    const fn unavailable() -> Self {
        Self {
            #[cfg(test)]
            absolute: None,
        }
    }

    fn tolerance(self) -> Option<f64> {
        #[cfg(test)]
        {
            self.absolute
        }
        #[cfg(not(test))]
        {
            let _ = self;
            None
        }
    }
}

/// Fail-closed v0 comparator preparation.
///
/// ```compile_fail
/// use inferspec_oracles::{Comparator, ComparisonProfile};
/// let profile = ComparisonProfile::load_committed().unwrap();
/// let _ = Comparator::with_tolerances(profile, 1e-6, 1e-6);
/// ```
pub struct Comparator {
    _profile: ComparisonProfile,
    near_tie_policy: NearTiePolicy,
    numeric_policy: NumericPolicy,
}

impl Comparator {
    /// Builds the production comparator from the exact reviewed profile.
    #[must_use]
    pub const fn new(profile: ComparisonProfile) -> Self {
        Self {
            _profile: profile,
            near_tie_policy: NearTiePolicy::unavailable(),
            numeric_policy: NumericPolicy::unavailable(),
        }
    }

    /// Applies the exact-tie gate, then the reviewed near-tie and numerical
    /// policy gates to already stable evidence.
    ///
    /// Distinct [`ExecutionContextId`] values are expected across engines and
    /// are not used as cross-engine comparability evidence.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonError`] if mandatory normalized final logits fail a
    /// defensive check. Current production policy otherwise stops at an exact
    /// tie or unavailable near-tie policy.
    pub fn prepare(
        &self,
        reference: &StableRepeatability<'_>,
        candidate: &StableRepeatability<'_>,
    ) -> Result<ComparisonPreparation, ComparisonError> {
        self.prepare_evidence(&reference.evidence, &candidate.evidence)
    }

    #[cfg(test)]
    fn with_test_policies(
        profile: ComparisonProfile,
        near_tie_threshold: Option<f64>,
        absolute_tolerance: Option<f64>,
    ) -> Self {
        assert!(near_tie_threshold.is_none_or(|value| value.is_finite() && value >= 0.0));
        assert!(absolute_tolerance.is_none_or(|value| value.is_finite() && value >= 0.0));
        Self {
            _profile: profile,
            near_tie_policy: NearTiePolicy {
                maximum_margin: near_tie_threshold,
            },
            numeric_policy: NumericPolicy {
                absolute: absolute_tolerance,
            },
        }
    }

    fn prepare_evidence<T: RunEvidence>(
        &self,
        reference: &StableEvidence<'_, T>,
        candidate: &StableEvidence<'_, T>,
    ) -> Result<ComparisonPreparation, ComparisonError> {
        let reference_logits = reference.baseline.final_logits().map_err(|source| {
            ComparisonError::TieClassification {
                side: ComparisonSide::Reference,
                source,
            }
        })?;
        let candidate_logits = candidate.baseline.final_logits().map_err(|source| {
            ComparisonError::TieClassification {
                side: ComparisonSide::Candidate,
                source,
            }
        })?;
        let reference_tie = classify_logits(reference_logits).map_err(|source| {
            ComparisonError::TieClassification {
                side: ComparisonSide::Reference,
                source,
            }
        })?;
        if let ExactTieClassification::Tied {
            winner_token_id,
            tied_token_ids,
        } = reference_tie
        {
            return Ok(ComparisonPreparation::ExcludedExactTie {
                side: ComparisonSide::Reference,
                winner_token_id,
                tied_token_ids,
            });
        }
        let candidate_tie = classify_logits(candidate_logits).map_err(|source| {
            ComparisonError::TieClassification {
                side: ComparisonSide::Candidate,
                source,
            }
        })?;
        if let ExactTieClassification::Tied {
            winner_token_id,
            tied_token_ids,
        } = candidate_tie
        {
            return Ok(ComparisonPreparation::ExcludedExactTie {
                side: ComparisonSide::Candidate,
                winner_token_id,
                tied_token_ids,
            });
        }

        let Some(near_tie_threshold) = self.near_tie_policy.threshold() else {
            return Ok(ComparisonPreparation::PolicyUnavailable {
                policy: ComparisonPolicyKind::NearTie,
            });
        };
        #[cfg(test)]
        for (side, logits) in [
            (ComparisonSide::Reference, reference_logits),
            (ComparisonSide::Candidate, candidate_logits),
        ] {
            let margin = greatest_margin(logits);
            if margin <= near_tie_threshold {
                return Ok(ComparisonPreparation::ExcludedNearTie {
                    side,
                    margin: margin.to_bits(),
                });
            }
        }
        #[cfg(not(test))]
        let _ = near_tie_threshold;

        let Some(absolute_tolerance) = self.numeric_policy.tolerance() else {
            return Ok(ComparisonPreparation::PolicyUnavailable {
                policy: ComparisonPolicyKind::NumericComparison,
            });
        };
        #[cfg(test)]
        {
            if reference_logits.len() != candidate_logits.len() {
                return Err(ComparisonError::LogitLengthMismatch);
            }
            let difference =
                reference_logits
                    .iter()
                    .zip(candidate_logits)
                    .position(|(reference, candidate)| {
                        (reference - candidate).abs() > absolute_tolerance
                    });
            Ok(ComparisonPreparation::TestOnlyCompared(difference.map_or(
                TestComparison::Equivalent,
                |index| TestComparison::Different {
                    first_logit: u32::try_from(index).unwrap_or(u32::MAX),
                },
            )))
        }
        #[cfg(not(test))]
        {
            let _ = (absolute_tolerance, reference_logits, candidate_logits);
            Ok(ComparisonPreparation::PolicyUnavailable {
                policy: ComparisonPolicyKind::NumericComparison,
            })
        }
    }
}

#[cfg(test)]
fn greatest_margin(logits: &[f64]) -> f64 {
    if logits.len() < 2 {
        return f64::INFINITY;
    }
    let mut greatest = f64::NEG_INFINITY;
    let mut second = f64::NEG_INFINITY;
    for &value in logits {
        if value > greatest {
            second = greatest;
            greatest = value;
        } else if value > second {
            second = value;
        }
    }
    greatest - second
}

/// Unit-test-only numerical boundary result.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestComparison {
    /// Every final logit lies on or within the test boundary.
    Equivalent,
    /// The first final-logit index outside the test boundary.
    Different {
        /// First differing logit index.
        first_logit: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct TestRun {
        context_id: [u8; 32],
        run_id: [u8; 32],
        final_logits: Vec<f64>,
    }

    impl TestRun {
        fn new(context: u8, final_logits: Vec<f64>) -> Self {
            let mut run_id = [0_u8; 32];
            for (index, value) in final_logits.iter().enumerate() {
                let bits = value.to_bits().to_le_bytes();
                for (offset, byte) in bits.into_iter().enumerate() {
                    run_id[(index * 8 + offset) % run_id.len()] ^= byte;
                }
            }
            Self {
                context_id: [context; 32],
                run_id,
                final_logits,
            }
        }
    }

    impl RunEvidence for TestRun {
        fn execution_context_bits(&self) -> [u8; 32] {
            self.context_id
        }

        fn run_identity_bits(&self) -> [u8; 32] {
            self.run_id
        }

        fn final_logits(&self) -> Result<&[f64], TieClassificationError> {
            Ok(&self.final_logits)
        }
    }

    fn stable<'a>(runs: &'a [&'a TestRun]) -> StableEvidence<'a, TestRun> {
        match measure_evidence(runs).unwrap() {
            ProbeStatus::Stable(stable) => stable,
            ProbeStatus::Nondeterministic { .. } => panic!("test runs must be stable"),
        }
    }

    #[test]
    fn repeatability_requires_two_runs_and_context_mismatch_is_not_noise() {
        let one = TestRun::new(1, vec![1.0, 0.0]);
        assert_eq!(
            measure_evidence::<TestRun>(&[]).unwrap_err(),
            RepeatabilityError::InsufficientRuns { actual: 0 }
        );
        assert_eq!(
            measure_evidence(&[&one]).unwrap_err(),
            RepeatabilityError::InsufficientRuns { actual: 1 }
        );

        let other_context = TestRun::new(2, vec![1.0, 0.0]);
        assert_eq!(
            measure_evidence(&[&one, &other_context]).unwrap_err(),
            RepeatabilityError::ContextMismatch
        );
    }

    #[test]
    fn repeatability_is_permutation_stable_and_bit_exact() {
        let first = TestRun::new(7, vec![1.0, 0.0]);
        let same = TestRun::new(7, vec![1.0, 0.0]);
        let third = TestRun::new(7, vec![1.0, 0.0]);
        for runs in [
            [&first, &same, &third],
            [&third, &first, &same],
            [&same, &third, &first],
        ] {
            let ProbeStatus::Stable(evidence) = measure_evidence(&runs).unwrap() else {
                panic!("identical runs must be stable");
            };
            assert_eq!(evidence.run_count, 3);
        }

        let plus_zero = TestRun::new(7, vec![1.0, 0.0]);
        let minus_zero = TestRun::new(7, vec![1.0, -0.0]);
        for runs in [[&plus_zero, &minus_zero], [&minus_zero, &plus_zero]] {
            assert_eq!(
                measure_evidence(&runs).unwrap(),
                ProbeStatus::Nondeterministic {
                    run_count: 2,
                    distinct_output_count: 2,
                }
            );
        }

        let jitter = TestRun::new(7, vec![1.0, f64::from_bits(1)]);
        assert!(matches!(
            measure_evidence(&[&plus_zero, &jitter]).unwrap(),
            ProbeStatus::Nondeterministic { .. }
        ));
    }

    #[test]
    fn exact_top_ties_use_numeric_equality_and_lowest_token_id() {
        assert_eq!(
            classify_logits(&[4.0, 4.0, 4.0]).unwrap(),
            ExactTieClassification::Tied {
                winner_token_id: 0,
                tied_token_ids: vec![0, 1, 2],
            }
        );
        assert_eq!(
            classify_logits(&[3.0, 1.0, 3.0]).unwrap(),
            ExactTieClassification::Tied {
                winner_token_id: 0,
                tied_token_ids: vec![0, 2],
            }
        );
        assert_eq!(
            classify_logits(&[-1.0, -0.0, 0.0]).unwrap(),
            ExactTieClassification::Tied {
                winner_token_id: 1,
                tied_token_ids: vec![1, 2],
            }
        );
        assert_eq!(
            classify_logits(&[-1.0, 2.0, 1.0]).unwrap(),
            ExactTieClassification::Unique { winner_token_id: 1 }
        );
        for subnormal in [
            f64::from_bits(0x0000_0000_0000_0001),
            f64::from_bits(0x000f_ffff_ffff_ffff),
        ] {
            assert_eq!(
                classify_logits(&[subnormal, subnormal, 0.0]).unwrap(),
                ExactTieClassification::Tied {
                    winner_token_id: 0,
                    tied_token_ids: vec![0, 1],
                }
            );
        }
    }

    #[test]
    fn tie_classifier_fails_closed_on_empty_or_nonfinite_logits() {
        assert_eq!(
            classify_logits(&[]).unwrap_err(),
            TieClassificationError::EmptyFinalLogits
        );
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                classify_logits(&[0.0, value]).unwrap_err(),
                TieClassificationError::NonFiniteLogit { token_id: 1 }
            );
        }
    }

    #[test]
    fn production_preparation_stops_at_tie_then_near_tie_unavailable() {
        let profile = ComparisonProfile::load_committed().unwrap();
        let comparator = Comparator::new(profile);

        let tied_a = TestRun::new(1, vec![1.0, 1.0]);
        let tied_b = TestRun::new(1, vec![1.0, 1.0]);
        let unique_a = TestRun::new(2, vec![2.0, 0.0]);
        let unique_b = TestRun::new(2, vec![2.0, 0.0]);
        let tied_runs = [&tied_a, &tied_b];
        let unique_runs = [&unique_a, &unique_b];
        let tied = stable(&tied_runs);
        let unique = stable(&unique_runs);

        assert!(matches!(
            comparator.prepare_evidence(&tied, &unique).unwrap(),
            ComparisonPreparation::ExcludedExactTie {
                side: ComparisonSide::Reference,
                ..
            }
        ));
        assert_eq!(
            comparator.prepare_evidence(&unique, &unique).unwrap(),
            ComparisonPreparation::PolicyUnavailable {
                policy: ComparisonPolicyKind::NearTie,
            }
        );
    }

    #[test]
    fn final_logits_only_evidence_needs_no_hidden_or_state_hook() {
        let profile = ComparisonProfile::load_committed().unwrap();
        let comparator = Comparator::with_test_policies(profile, Some(0.0), None);
        let first = TestRun::new(1, vec![2.0, 0.0]);
        let second = TestRun::new(1, vec![2.0, 0.0]);
        let runs = [&first, &second];
        let stable = stable(&runs);
        assert_eq!(
            comparator.prepare_evidence(&stable, &stable).unwrap(),
            ComparisonPreparation::PolicyUnavailable {
                policy: ComparisonPolicyKind::NumericComparison,
            }
        );
    }

    #[test]
    fn test_only_near_tie_policy_exercises_adjacent_boundary_values() {
        let profile = ComparisonProfile::load_committed().unwrap();
        let comparator = Comparator::with_test_policies(profile, Some(0.25), Some(0.125));

        // These synthetic values test mechanics only. They are not a normative
        // InferSpec threshold: 0.25's adjacent binary64 values are used so the
        // inclusive boundary is tested without decimal-rounding ambiguity.
        let below_value = f64::from_bits(0x3fcf_ffff_ffff_ffff);
        let at_value = f64::from_bits(0x3fd0_0000_0000_0000);
        let above_value = f64::from_bits(0x3fd0_0000_0000_0001);
        let below_a = TestRun::new(1, vec![below_value, 0.0]);
        let below_b = TestRun::new(1, vec![below_value, 0.0]);
        let at_a = TestRun::new(2, vec![at_value, 0.0]);
        let at_b = TestRun::new(2, vec![at_value, 0.0]);
        let above_a = TestRun::new(3, vec![above_value, 0.0]);
        let above_b = TestRun::new(3, vec![above_value, 0.0]);
        let below_runs = [&below_a, &below_b];
        let at_runs = [&at_a, &at_b];
        let above_runs = [&above_a, &above_b];
        let below = stable(&below_runs);
        let at = stable(&at_runs);
        let above = stable(&above_runs);

        for evidence in [&below, &at] {
            assert!(matches!(
                comparator.prepare_evidence(evidence, evidence).unwrap(),
                ComparisonPreparation::ExcludedNearTie {
                    side: ComparisonSide::Reference,
                    ..
                }
            ));
        }
        assert_eq!(
            comparator.prepare_evidence(&above, &above).unwrap(),
            ComparisonPreparation::TestOnlyCompared(TestComparison::Equivalent)
        );
    }

    #[test]
    fn test_only_numeric_policy_exercises_adjacent_boundary_values() {
        let profile = ComparisonProfile::load_committed().unwrap();
        let comparator = Comparator::with_test_policies(profile, Some(0.25), Some(0.125));

        let reference_a = TestRun::new(2, vec![1.0, 0.0]);
        let reference_b = TestRun::new(2, vec![1.0, 0.0]);
        // These synthetic values test mechanics only. They are not a normative
        // InferSpec tolerance. They are the adjacent binary64 values around
        // 0.125, making the inclusive comparison boundary explicit.
        let below_a = TestRun::new(3, vec![1.0, f64::from_bits(0x3fbf_ffff_ffff_ffff)]);
        let below_b = TestRun::new(3, vec![1.0, f64::from_bits(0x3fbf_ffff_ffff_ffff)]);
        let boundary_a = TestRun::new(3, vec![1.0, 0.125]);
        let boundary_b = TestRun::new(3, vec![1.0, 0.125]);
        let outside_a = TestRun::new(4, vec![1.0, f64::from_bits(0x3fc0_0000_0000_0001)]);
        let outside_b = TestRun::new(4, vec![1.0, f64::from_bits(0x3fc0_0000_0000_0001)]);
        let reference_runs = [&reference_a, &reference_b];
        let below_runs = [&below_a, &below_b];
        let boundary_runs = [&boundary_a, &boundary_b];
        let outside_runs = [&outside_a, &outside_b];
        let reference = stable(&reference_runs);
        let below = stable(&below_runs);
        let boundary = stable(&boundary_runs);
        let outside = stable(&outside_runs);

        assert_eq!(
            comparator.prepare_evidence(&reference, &below).unwrap(),
            ComparisonPreparation::TestOnlyCompared(TestComparison::Equivalent)
        );
        assert_eq!(
            comparator.prepare_evidence(&reference, &boundary).unwrap(),
            ComparisonPreparation::TestOnlyCompared(TestComparison::Equivalent)
        );
        assert_eq!(
            comparator.prepare_evidence(&reference, &outside).unwrap(),
            ComparisonPreparation::TestOnlyCompared(TestComparison::Different { first_logit: 1 })
        );
    }
}
