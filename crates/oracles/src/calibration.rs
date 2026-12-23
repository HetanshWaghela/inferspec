//! Pure, I/O-free calibration evidence derivation.
//!
//! This module is the single place where a caller's normalized observations
//! are turned into the derived fields a v0 calibration entry carries. It is
//! **policy-inert**: it computes descriptive metrics and exact relations, but
//! it never selects a comparison policy, issues a verdict, ratifies a
//! threshold, or constructs a [`crate::ComparisonProfile`], [`crate::Comparator`],
//! or [`crate::StableRepeatability`].
//!
//! Every derived field (run identities, distinct-output count, SQNR, both
//! margins, the exact pair relation, and top-k rank agreement) is computed
//! here from retained evidence. The caller cannot supply any derived value;
//! they can only supply the normalized runs and the workload the runs were
//! collected under. A later [collector] maps these derived values into the
//! closed schema constructors.
//!
//! [`ExecutionContextId`] is used only inside one same-engine probe. It is
//! never treated as a cross-engine comparability identity.
//!
//! [collector]: ../../../cli/index.html

use std::error::Error;
use std::fmt;

use inferspec_normalize::{
    ComparisonWorkload, ComparisonWorkloadId, ExactF64, ExecutionContextId, NormalizedRun,
    PairRelation, RunId,
};

use crate::metrics::{
    MarginToFlip, MarginValue, MetricError, SqnrMeasurement, TopKRankAgreement, margin_to_flip,
    sqnr, top_k_rank_agreement,
};
use crate::{RepeatabilityError, TieClassificationError, extract_final_logits};

/// The fixed v0 top-k depth used for descriptive rank-agreement evidence.
///
/// `k = 5` matches the preregistered v0 roster's descriptive top-k. It is a
/// description depth, never a verdict threshold: the metric is computed only
/// when both retained vectors have at least this many tokens, and a shorter
/// vector is a typed derivation error rather than a silently truncated result.
pub const V0_TOP_K: usize = 5;

/// Failure while deriving calibration evidence from normalized runs.
///
/// Every variant preserves the specific boundary that failed so the
/// orchestration boundary can map it to a closed exclusion reason without
/// losing specificity. This type is never a verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationDerivationError {
    /// Fewer than the required repetitions were supplied.
    InsufficientRuns {
        /// Required minimum repetition count.
        required: usize,
        /// Actual supplied count.
        actual: usize,
    },
    /// Two same-engine repetitions do not share one controlled execution context.
    ContextMismatch,
    /// A workload was the wrong kind for the derivation requested.
    WorkloadKind {
        /// Human-readable description of the expected kind.
        expected: &'static str,
    },
    /// A pair's two sides produced final-logit vectors of different lengths.
    VectorLengthMismatch {
        /// Left vector length.
        left_len: usize,
        /// Right vector length.
        right_len: usize,
    },
    /// A constructed control's observed final logits do not match the
    /// preregistered exact vector bits.
    ConstructedVectorMismatch,
    /// Mandatory final-logit extraction or classification failed.
    TieClassification(TieClassificationError),
    /// A descriptive metric rejected its input.
    Metric(MetricError),
}

impl fmt::Display for CalibrationDerivationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientRuns { required, actual } => write!(
                formatter,
                "calibration derivation requires at least {required} runs, got {actual}"
            ),
            Self::ContextMismatch => formatter
                .write_str("calibration runs do not share one controlled execution context"),
            Self::WorkloadKind { expected } => {
                write!(formatter, "workload must be {expected}")
            }
            Self::VectorLengthMismatch {
                left_len,
                right_len,
            } => write!(
                formatter,
                "pair final-logit vectors have different lengths: left={left_len}, right={right_len}"
            ),
            Self::ConstructedVectorMismatch => formatter.write_str(
                "observed final logits do not match the constructed control's exact bits",
            ),
            Self::TieClassification(source) => {
                write!(formatter, "final-logit classification failed: {source}")
            }
            Self::Metric(source) => write!(formatter, "descriptive metric failed: {source}"),
        }
    }
}

impl Error for CalibrationDerivationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::TieClassification(source) => Some(source),
            Self::Metric(source) => Some(source),
            _ => None,
        }
    }
}

impl From<TieClassificationError> for CalibrationDerivationError {
    fn from(source: TieClassificationError) -> Self {
        Self::TieClassification(source)
    }
}

impl From<MetricError> for CalibrationDerivationError {
    fn from(source: MetricError) -> Self {
        Self::Metric(source)
    }
}

impl From<RepeatabilityError> for CalibrationDerivationError {
    fn from(source: RepeatabilityError) -> Self {
        match source {
            RepeatabilityError::InsufficientRuns { actual } => Self::InsufficientRuns {
                required: 2,
                actual,
            },
            RepeatabilityError::ContextMismatch => Self::ContextMismatch,
        }
    }
}

/// Derived same-engine repeatability evidence for one workload.
///
/// Every field is computed from the supplied normalized runs; none is
/// caller-supplied. The [collector] feeds `run_ids`, `distinct_output_count`,
/// and the metric carriers into the closed schema constructors.
///
/// [`ExecutionContextId`] is carried only because a same-engine probe requires
/// one shared controlled context; it is not a cross-engine identity.
///
/// [collector]: ../../../cli/index.html
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedSameEngineEvidence {
    workload_identity: ComparisonWorkloadId,
    execution_context_id: ExecutionContextId,
    run_ids: Vec<RunId>,
    distinct_output_count: u32,
    /// The first retained run's final-logit vector, exactly as observed.
    reference_vector: Vec<f64>,
    /// The second retained run's final-logit vector, exactly as observed.
    comparison_vector: Vec<f64>,
    sqnr: SqnrMeasurement,
    margin: MarginToFlip,
    top_k: TopKRankAgreement,
}

impl DerivedSameEngineEvidence {
    /// Returns the identity of the workload the runs were collected under.
    #[must_use]
    pub const fn workload_identity(&self) -> ComparisonWorkloadId {
        self.workload_identity
    }

    /// Returns the shared controlled execution identity of the repetitions.
    #[must_use]
    pub const fn execution_context_id(&self) -> ExecutionContextId {
        self.execution_context_id
    }

    /// Returns every retained run identity in observed order.
    #[must_use]
    pub fn run_ids(&self) -> &[RunId] {
        &self.run_ids
    }

    /// Returns the count of distinct exact run identities.
    #[must_use]
    pub const fn distinct_output_count(&self) -> u32 {
        self.distinct_output_count
    }

    /// Returns the first retained run's final-logit vector.
    #[must_use]
    pub fn reference_vector(&self) -> &[f64] {
        &self.reference_vector
    }

    /// Returns the second retained run's final-logit vector.
    #[must_use]
    pub fn comparison_vector(&self) -> &[f64] {
        &self.comparison_vector
    }

    /// Returns the descriptive source-oriented SQNR of first vs second run.
    #[must_use]
    pub const fn sqnr(&self) -> SqnrMeasurement {
        self.sqnr
    }

    /// Returns the descriptive top-logit margin of the first run.
    #[must_use]
    pub const fn margin(&self) -> MarginToFlip {
        self.margin
    }

    /// Returns the descriptive top-k rank agreement of first vs second run.
    #[must_use]
    pub fn top_k(&self) -> &TopKRankAgreement {
        &self.top_k
    }
}

/// Derived pair evidence for one workload across two subjects.
///
/// The relation is derived from the complete ordered `RunId` sequences, never
/// supplied. [`ExecutionContextId`] values across the two sides are expected to
/// differ and are not used as cross-engine comparability evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedPairEvidence {
    workload_identity: ComparisonWorkloadId,
    left_execution_context_id: ExecutionContextId,
    right_execution_context_id: ExecutionContextId,
    left_run_ids: Vec<RunId>,
    right_run_ids: Vec<RunId>,
    left_distinct_output_count: u32,
    right_distinct_output_count: u32,
    relation: PairRelation,
    left_vector: Vec<f64>,
    right_vector: Vec<f64>,
    sqnr: SqnrMeasurement,
    left_margin: MarginToFlip,
    right_margin: MarginToFlip,
    top_k: TopKRankAgreement,
}

impl DerivedPairEvidence {
    /// Returns the identity of the workload both sides were collected under.
    #[must_use]
    pub const fn workload_identity(&self) -> ComparisonWorkloadId {
        self.workload_identity
    }

    /// Returns the left subject's controlled execution identity.
    #[must_use]
    pub const fn left_execution_context_id(&self) -> ExecutionContextId {
        self.left_execution_context_id
    }

    /// Returns the right subject's controlled execution identity.
    #[must_use]
    pub const fn right_execution_context_id(&self) -> ExecutionContextId {
        self.right_execution_context_id
    }

    /// Returns every left run identity in observed order.
    #[must_use]
    pub fn left_run_ids(&self) -> &[RunId] {
        &self.left_run_ids
    }

    /// Returns every right run identity in observed order.
    #[must_use]
    pub fn right_run_ids(&self) -> &[RunId] {
        &self.right_run_ids
    }

    /// Returns the count of distinct left run identities.
    #[must_use]
    pub const fn left_distinct_output_count(&self) -> u32 {
        self.left_distinct_output_count
    }

    /// Returns the count of distinct right run identities.
    #[must_use]
    pub const fn right_distinct_output_count(&self) -> u32 {
        self.right_distinct_output_count
    }

    /// Returns the relation derived from the complete run sequences.
    #[must_use]
    pub const fn relation(&self) -> PairRelation {
        self.relation
    }

    /// Returns the first stable left vector.
    #[must_use]
    pub fn left_vector(&self) -> &[f64] {
        &self.left_vector
    }

    /// Returns the first stable right vector.
    #[must_use]
    pub fn right_vector(&self) -> &[f64] {
        &self.right_vector
    }

    /// Returns the descriptive source-oriented SQNR (left is the source).
    #[must_use]
    pub const fn sqnr(&self) -> SqnrMeasurement {
        self.sqnr
    }

    /// Returns the descriptive left top-logit margin.
    #[must_use]
    pub const fn left_margin(&self) -> MarginToFlip {
        self.left_margin
    }

    /// Returns the descriptive right top-logit margin.
    #[must_use]
    pub const fn right_margin(&self) -> MarginToFlip {
        self.right_margin
    }

    /// Returns the descriptive top-k rank agreement.
    #[must_use]
    pub fn top_k(&self) -> &TopKRankAgreement {
        &self.top_k
    }
}

/// Derived exact-tie mechanics control evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedExactTieControl {
    workload_identity: ComparisonWorkloadId,
    /// The deterministic lowest-ID winner.
    winner_token_id: u32,
    /// Every maximum token ID in ascending order.
    tied_token_ids: Vec<u32>,
}

impl DerivedExactTieControl {
    /// Returns the deterministic lowest-ID winner.
    #[must_use]
    pub const fn winner_token_id(&self) -> u32 {
        self.winner_token_id
    }

    /// Returns every tied maximum token ID in ascending order.
    #[must_use]
    pub fn tied_token_ids(&self) -> &[u32] {
        &self.tied_token_ids
    }

    /// Returns the workload identity the control was derived under.
    #[must_use]
    pub const fn workload_identity(&self) -> ComparisonWorkloadId {
        self.workload_identity
    }
}

/// Derived near-tie mechanics control evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivedNearTieControl {
    workload_identity: ComparisonWorkloadId,
    winner_token_id: u32,
    runner_up_token_id: u32,
    margin: ExactF64,
}

impl DerivedNearTieControl {
    /// Returns the deterministic lowest-ID winner.
    #[must_use]
    pub const fn winner_token_id(&self) -> u32 {
        self.winner_token_id
    }

    /// Returns the deterministic runner-up token ID.
    #[must_use]
    pub const fn runner_up_token_id(&self) -> u32 {
        self.runner_up_token_id
    }

    /// Returns the exact binary64 top-minus-runner-up margin.
    #[must_use]
    pub const fn margin(&self) -> ExactF64 {
        self.margin
    }

    /// Returns the workload identity the control was derived under.
    #[must_use]
    pub const fn workload_identity(&self) -> ComparisonWorkloadId {
        self.workload_identity
    }
}

/// Derives same-engine repeatability evidence from normalized runs.
///
/// The caller supplies the workload the runs were collected under and the
/// runs themselves, in observed order. All derived fields (run identities,
/// distinct-output count, SQNR, margin, top-k) are computed here; none is
/// caller-supplied. The first two retained runs are used exactly as the
/// preregistered v0 same-engine vectors.
///
/// [`ExecutionContextId`] is used only to assert the repetitions share one
/// controlled context; it is not a cross-engine comparability identity.
///
/// # Errors
///
/// Returns [`CalibrationDerivationError`] when fewer than two runs are
/// supplied, the runs do not share one execution context, final logits cannot
/// be extracted, the two retained vectors differ in length, or a descriptive
/// metric rejects its input.
///
/// [`ExecutionContextId`]: inferspec_normalize::ExecutionContextId
pub fn derive_same_engine_evidence(
    workload: &ComparisonWorkload,
    runs: &[NormalizedRun],
) -> Result<DerivedSameEngineEvidence, CalibrationDerivationError> {
    require_runs(runs, 2)?;
    require_shared_context(runs)?;
    let workload_identity = workload
        .identity()
        .map_err(|_| CalibrationDerivationError::Metric(MetricError::EmptyInput))?;
    let reference_vector = finite_final_logits(&runs[0])?;
    let comparison_vector = finite_final_logits(&runs[1])?;
    require_equal_length(&reference_vector, &comparison_vector)?;
    let run_ids = collect_run_ids(runs);
    let distinct_output_count = distinct_output_count(runs);
    let sqnr = sqnr(&reference_vector, &comparison_vector)?;
    let margin = margin_to_flip(&reference_vector)?;
    let top_k = derive_top_k(&reference_vector, &comparison_vector)?;
    Ok(DerivedSameEngineEvidence {
        workload_identity,
        execution_context_id: runs[0].execution_context_id(),
        run_ids,
        distinct_output_count,
        reference_vector,
        comparison_vector,
        sqnr,
        margin,
        top_k,
    })
}

/// Derives pair evidence across two subjects for one workload.
///
/// Each side uses its first stable run exactly as preregistered. The relation
/// is derived from the complete ordered `RunId` sequences of both sides, never
/// supplied. Distinct [`ExecutionContextId`] values across sides are expected
/// and are not used as cross-engine comparability evidence.
///
/// # Errors
///
/// Returns [`CalibrationDerivationError`] when either side has no runs, final
/// logits cannot be extracted, the two vectors differ in length, or a
/// descriptive metric rejects its input.
///
/// [`ExecutionContextId`]: inferspec_normalize::ExecutionContextId
pub fn derive_pair_evidence(
    workload: &ComparisonWorkload,
    left: &[NormalizedRun],
    right: &[NormalizedRun],
) -> Result<DerivedPairEvidence, CalibrationDerivationError> {
    require_runs(left, 1)?;
    require_runs(right, 1)?;
    require_shared_context(left)?;
    require_shared_context(right)?;
    let workload_identity = workload
        .identity()
        .map_err(|_| CalibrationDerivationError::Metric(MetricError::EmptyInput))?;
    let left_vector = finite_final_logits(&left[0])?;
    let right_vector = finite_final_logits(&right[0])?;
    require_equal_length(&left_vector, &right_vector)?;
    let left_run_ids = collect_run_ids(left);
    let right_run_ids = collect_run_ids(right);
    let relation = derive_pair_relation(&left_run_ids, &right_run_ids);
    let left_distinct_output_count = distinct_output_count(left);
    let right_distinct_output_count = distinct_output_count(right);
    let sqnr = sqnr(&left_vector, &right_vector)?;
    let left_margin = margin_to_flip(&left_vector)?;
    let right_margin = margin_to_flip(&right_vector)?;
    let top_k = derive_top_k(&left_vector, &right_vector)?;
    Ok(DerivedPairEvidence {
        workload_identity,
        left_execution_context_id: left[0].execution_context_id(),
        right_execution_context_id: right[0].execution_context_id(),
        left_run_ids,
        right_run_ids,
        left_distinct_output_count,
        right_distinct_output_count,
        relation,
        left_vector,
        right_vector,
        sqnr,
        left_margin,
        right_margin,
        top_k,
    })
}

/// Derives an exact-tie mechanics control from a constructed workload.
///
/// The workload must be constructed; the run's observed final logits must
/// match the preregistered exact vector bits exactly. The winner is the
/// deterministic lowest-ID token among every numerically-equal maximum.
///
/// # Errors
///
/// Returns [`CalibrationDerivationError`] when the workload is not
/// constructed, the run has no valid final logits, the observed logits do not
/// match the constructed vector bits, or there are no tied maxima.
pub fn derive_exact_tie_control(
    workload: &ComparisonWorkload,
    run: &NormalizedRun,
) -> Result<DerivedExactTieControl, CalibrationDerivationError> {
    let constructed = require_constructed(workload)?;
    let observed = finite_final_logits(run)?;
    match_constructed_vector(constructed, &observed)?;
    let workload_identity = workload
        .identity()
        .map_err(|_| CalibrationDerivationError::Metric(MetricError::EmptyInput))?;
    let classification = crate::classify_exact_top_tie(run)?;
    let (winner_token_id, tied_token_ids) = match classification {
        crate::ExactTieClassification::Unique { .. } => {
            return Err(CalibrationDerivationError::TieClassification(
                TieClassificationError::EmptyFinalLogits,
            ));
        }
        crate::ExactTieClassification::Tied {
            winner_token_id,
            tied_token_ids,
        } => (winner_token_id, tied_token_ids),
    };
    Ok(DerivedExactTieControl {
        workload_identity,
        winner_token_id,
        tied_token_ids,
    })
}

/// Derives a near-tie mechanics control from a constructed workload.
///
/// The workload must be constructed; the run's observed final logits must
/// match the preregistered exact vector bits exactly. The winner and
/// runner-up are the deterministic lowest-ID top and second values, and the
/// margin is exact binary64 `top - runner_up`.
///
/// # Errors
///
/// Returns [`CalibrationDerivationError`] when the workload is not
/// constructed, the run has no valid final logits, the observed logits do not
/// match the constructed vector bits, or the vector has no runner-up.
pub fn derive_near_tie_control(
    workload: &ComparisonWorkload,
    run: &NormalizedRun,
) -> Result<DerivedNearTieControl, CalibrationDerivationError> {
    let constructed = require_constructed(workload)?;
    let observed = finite_final_logits(run)?;
    match_constructed_vector(constructed, &observed)?;
    let workload_identity = workload
        .identity()
        .map_err(|_| CalibrationDerivationError::Metric(MetricError::EmptyInput))?;
    let margin = margin_to_flip(&observed)?;
    let winner_token_id = margin.winner_token_id();
    let runner_up_token_id =
        margin
            .runner_up_token_id()
            .ok_or(CalibrationDerivationError::Metric(MetricError::InvalidK {
                k: 2,
                length: observed.len(),
            }))?;
    let finite_margin = match margin.value() {
        MarginValue::Finite(value) => value,
        MarginValue::Overflow | MarginValue::NoCompetitor => {
            // The constructed near-tie vectors are finite and bounded, so an
            // overflow or missing runner-up means the observed vector does not
            // match the preregistered two-token-competitive shape.
            return Err(CalibrationDerivationError::ConstructedVectorMismatch);
        }
    };
    let margin = ExactF64::from_f64(finite_margin)
        .map_err(|_| CalibrationDerivationError::ConstructedVectorMismatch)?;
    Ok(DerivedNearTieControl {
        workload_identity,
        winner_token_id,
        runner_up_token_id,
        margin,
    })
}

fn require_runs(runs: &[NormalizedRun], required: usize) -> Result<(), CalibrationDerivationError> {
    if runs.len() < required {
        return Err(CalibrationDerivationError::InsufficientRuns {
            required,
            actual: runs.len(),
        });
    }
    Ok(())
}

fn require_shared_context(runs: &[NormalizedRun]) -> Result<(), CalibrationDerivationError> {
    let context = runs[0].execution_context_id();
    if runs.iter().any(|run| run.execution_context_id() != context) {
        return Err(CalibrationDerivationError::ContextMismatch);
    }
    Ok(())
}

fn require_constructed(
    workload: &ComparisonWorkload,
) -> Result<&[ExactF64], CalibrationDerivationError> {
    workload
        .values()
        .ok_or(CalibrationDerivationError::WorkloadKind {
            expected: "a constructed control",
        })
}

fn match_constructed_vector(
    expected: &[ExactF64],
    observed: &[f64],
) -> Result<(), CalibrationDerivationError> {
    if observed.len() != expected.len() {
        return Err(CalibrationDerivationError::ConstructedVectorMismatch);
    }
    if observed
        .iter()
        .zip(expected)
        .any(|(observed, expected)| observed.to_bits() != expected.bits())
    {
        return Err(CalibrationDerivationError::ConstructedVectorMismatch);
    }
    Ok(())
}

fn finite_final_logits(run: &NormalizedRun) -> Result<Vec<f64>, CalibrationDerivationError> {
    let logits = extract_final_logits(run)?.to_vec();
    validate_finite_nonempty(&logits)?;
    Ok(logits)
}

fn validate_finite_nonempty(logits: &[f64]) -> Result<(), CalibrationDerivationError> {
    if logits.is_empty() {
        return Err(TieClassificationError::EmptyFinalLogits.into());
    }
    for (index, value) in logits.iter().enumerate() {
        if !value.is_finite() {
            let token_id =
                u32::try_from(index).map_err(|_| TieClassificationError::TokenIdOverflow)?;
            return Err(TieClassificationError::NonFiniteLogit { token_id }.into());
        }
    }
    Ok(())
}

fn require_equal_length(left: &[f64], right: &[f64]) -> Result<(), CalibrationDerivationError> {
    if left.len() != right.len() {
        return Err(CalibrationDerivationError::VectorLengthMismatch {
            left_len: left.len(),
            right_len: right.len(),
        });
    }
    Ok(())
}

fn collect_run_ids(runs: &[NormalizedRun]) -> Vec<RunId> {
    runs.iter().map(NormalizedRun::run_id).collect()
}

fn distinct_output_count(runs: &[NormalizedRun]) -> u32 {
    let mut distinct = std::collections::BTreeSet::new();
    for run in runs {
        distinct.insert(*run.run_id().as_bytes());
    }
    u32::try_from(distinct.len()).unwrap_or(u32::MAX)
}

fn derive_pair_relation(left: &[RunId], right: &[RunId]) -> PairRelation {
    if left == right {
        PairRelation::ExactEqual
    } else {
        PairRelation::Different
    }
}

fn derive_top_k(
    left: &[f64],
    right: &[f64],
) -> Result<TopKRankAgreement, CalibrationDerivationError> {
    let k = V0_TOP_K.min(left.len());
    top_k_rank_agreement(left, right, k).map_err(CalibrationDerivationError::from)
}
