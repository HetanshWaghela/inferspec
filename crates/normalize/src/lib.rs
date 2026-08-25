//! Canonical observation normalization for `InferSpec`.
//!
//! The normalizer is the only crate that translates the adapter transport into
//! the logical v0 observation ABI. It validates transport metadata and exact
//! bytes, then exposes only typed coordinates and canonical scalar values.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::sync::Arc;

use inferspec_fixture::{CONFIG_JSON, FixtureBundle, SCENARIO_CANONICAL_JSON};
use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, BlobRef, CapabilityPredicate, DType, Layout, ObservablePoint,
    PositionCoverage, ServerMessage, StateObservation, StorageKind,
};
use inferspec_runner::{ContainmentMechanism, RunSuccess};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, CaseSpec, FixtureId, ModelSpec, ScenarioKind, ScenarioSpec};
use serde::Serialize;
use thiserror::Error;

pub use inferspec_schema::ProfileId;

/// Re-export of the comparison-calibration workload and its supporting exact
/// value/relation/identity types, so the oracle crate can name the workload
/// it derives evidence for without taking a direct production dependency on
/// the schema crate. The normalized ABI remains the only declared production
/// dependency of the oracle.
pub use inferspec_schema::{
    ComparisonCalibrationError, ComparisonWorkload, ComparisonWorkloadId, ExactF64, PairRelation,
    RunId,
};

/// Frozen observation families in the v0 logical ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationFamily {
    /// Token embedding output.
    EmbeddingOutput,
    /// Per-layer attention input normalization.
    AttentionNormOutput,
    /// Post-RoPE query heads.
    AttentionQuery,
    /// Post-RoPE key heads.
    AttentionKey,
    /// Unrotated value heads.
    AttentionValue,
    /// Causal attention scores.
    AttentionScores,
    /// Causal attention probabilities.
    AttentionProbabilities,
    /// Attention branch output before residual addition.
    AttentionOutput,
    /// Residual after attention.
    PostAttentionResidual,
    /// Feed-forward input normalization.
    FfnNormOutput,
    /// Gated-MLP gate projection.
    MlpGate,
    /// Gated-MLP up projection.
    MlpUp,
    /// Elementwise `SwiGLU` product.
    MlpProduct,
    /// MLP branch output before residual addition.
    MlpOutput,
    /// Residual after the full block.
    ResidualOutput,
    /// Final model normalization.
    FinalNormOutput,
    /// Vocabulary logits.
    FinalLogits,
    /// Profile-filtered vocabulary logits.
    FilteredLogits,
}

impl ObservationFamily {
    /// All v0 families in stable semantic order.
    pub const ALL: [Self; 18] = [
        Self::EmbeddingOutput,
        Self::AttentionNormOutput,
        Self::AttentionQuery,
        Self::AttentionKey,
        Self::AttentionValue,
        Self::AttentionScores,
        Self::AttentionProbabilities,
        Self::AttentionOutput,
        Self::PostAttentionResidual,
        Self::FfnNormOutput,
        Self::MlpGate,
        Self::MlpUp,
        Self::MlpProduct,
        Self::MlpOutput,
        Self::ResidualOutput,
        Self::FinalNormOutput,
        Self::FinalLogits,
        Self::FilteredLogits,
    ];

    const fn is_layer(self) -> bool {
        !matches!(
            self,
            Self::EmbeddingOutput
                | Self::FinalNormOutput
                | Self::FinalLogits
                | Self::FilteredLogits
        )
    }

    const fn rank_in_layer(self) -> Option<u32> {
        match self {
            Self::AttentionNormOutput => Some(0),
            Self::AttentionQuery => Some(1),
            Self::AttentionKey => Some(2),
            Self::AttentionValue => Some(3),
            Self::AttentionScores => Some(4),
            Self::AttentionProbabilities => Some(5),
            Self::AttentionOutput => Some(6),
            Self::PostAttentionResidual => Some(7),
            Self::FfnNormOutput => Some(8),
            Self::MlpGate => Some(9),
            Self::MlpUp => Some(10),
            Self::MlpProduct => Some(11),
            Self::MlpOutput => Some(12),
            Self::ResidualOutput => Some(13),
            Self::EmbeddingOutput
            | Self::FinalNormOutput
            | Self::FinalLogits
            | Self::FilteredLogits => None,
        }
    }
}

fn normalize_family(point: ObservablePoint) -> ObservationFamily {
    match point {
        ObservablePoint::EmbeddingOutput => ObservationFamily::EmbeddingOutput,
        ObservablePoint::AttentionNormOutput => ObservationFamily::AttentionNormOutput,
        ObservablePoint::AttentionQuery => ObservationFamily::AttentionQuery,
        ObservablePoint::AttentionKey => ObservationFamily::AttentionKey,
        ObservablePoint::AttentionValue => ObservationFamily::AttentionValue,
        ObservablePoint::AttentionScores => ObservationFamily::AttentionScores,
        ObservablePoint::AttentionProbabilities => ObservationFamily::AttentionProbabilities,
        ObservablePoint::AttentionOutput => ObservationFamily::AttentionOutput,
        ObservablePoint::PostAttentionResidual => ObservationFamily::PostAttentionResidual,
        ObservablePoint::FfnNormOutput => ObservationFamily::FfnNormOutput,
        ObservablePoint::MlpGate => ObservationFamily::MlpGate,
        ObservablePoint::MlpUp => ObservationFamily::MlpUp,
        ObservablePoint::MlpProduct => ObservationFamily::MlpProduct,
        ObservablePoint::MlpOutput => ObservationFamily::MlpOutput,
        ObservablePoint::ResidualOutput => ObservationFamily::ResidualOutput,
        ObservablePoint::FinalNormOutput => ObservationFamily::FinalNormOutput,
        ObservablePoint::FinalLogits => ObservationFamily::FinalLogits,
        ObservablePoint::FilteredLogits => ObservationFamily::FilteredLogits,
    }
}

/// Canonical position coverage independent of the transport representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationCoverage {
    /// One observation at every evaluated position.
    AllEvaluatedPositions,
    /// One observation at only the final evaluated position.
    FinalEvaluatedPosition,
}

fn normalize_coverage(coverage: PositionCoverage) -> ObservationCoverage {
    match coverage {
        PositionCoverage::AllEvaluatedPositions => ObservationCoverage::AllEvaluatedPositions,
        PositionCoverage::FinalEvaluatedPosition => ObservationCoverage::FinalEvaluatedPosition,
    }
}

/// Actual process-tree containment recorded for a normalized execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionContainment {
    /// Windows Job Object containment.
    JobObject,
    /// Linux cgroup v2 containment.
    CgroupV2,
    /// POSIX process-group containment.
    ProcessGroup,
}

fn normalize_containment(mechanism: ContainmentMechanism) -> ExecutionContainment {
    match mechanism {
        ContainmentMechanism::JobObject => ExecutionContainment::JobObject,
        ContainmentMechanism::CgroupV2 => ExecutionContainment::CgroupV2,
        ContainmentMechanism::ProcessGroup => ExecutionContainment::ProcessGroup,
    }
}

/// One validated logical observation point.
///
/// Fields are private so a layerless block point or layered global point cannot
/// be constructed outside the normalizer.
///
/// ```compile_fail
/// use inferspec_normalize::LogicalPoint;
/// let invalid = LogicalPoint {};
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct LogicalPoint {
    family: ObservationFamily,
    layer: Option<u32>,
}

impl LogicalPoint {
    /// Returns the observation family.
    #[must_use]
    pub const fn family(self) -> ObservationFamily {
        self.family
    }

    /// Returns the zero-based layer for block-local points.
    #[must_use]
    pub const fn layer(self) -> Option<u32> {
        self.layer
    }
}

/// Canonical half-open singleton sequence-position range `[p, p + 1)`.
///
/// ```compile_fail
/// use inferspec_normalize::PositionRange;
/// let invalid = PositionRange { start: 2, end: 2 };
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct PositionRange {
    start: u32,
    end: u32,
}

impl PositionRange {
    fn singleton(position: u32) -> Result<Self, NormalizeError> {
        Ok(Self {
            start: position,
            end: position.checked_add(1).ok_or(NormalizeError::Extent)?,
        })
    }

    /// Returns the inclusive start.
    #[must_use]
    pub const fn start(self) -> u32 {
        self.start
    }

    /// Returns the exclusive end.
    #[must_use]
    pub const fn end(self) -> u32 {
        self.end
    }
}

/// One canonical f64 logical observation.
///
/// The position dimension is represented by [`PositionRange`] and is therefore
/// excluded from `canonical_shape`.
#[derive(Debug, Clone)]
pub struct CanonicalObservation {
    point: LogicalPoint,
    sequence_id: u32,
    position: PositionRange,
    canonical_shape: Vec<u32>,
    values: Arc<[f64]>,
}

impl PartialEq for CanonicalObservation {
    fn eq(&self, other: &Self) -> bool {
        self.point == other.point
            && self.sequence_id == other.sequence_id
            && self.position == other.position
            && self.canonical_shape == other.canonical_shape
            && self.values.len() == other.values.len()
            && self
                .values
                .iter()
                .zip(other.values.iter())
                .all(|(left, right)| left.to_bits() == right.to_bits())
    }
}

impl Eq for CanonicalObservation {}

impl CanonicalObservation {
    /// Returns the typed logical point.
    #[must_use]
    pub const fn logical_point(&self) -> LogicalPoint {
        self.point
    }

    /// Returns the single-sequence v0 sequence identifier, always zero.
    #[must_use]
    pub const fn sequence_id(&self) -> u32 {
        self.sequence_id
    }

    /// Returns the canonical half-open singleton position range.
    #[must_use]
    pub const fn position_range(&self) -> PositionRange {
        self.position
    }

    /// Returns the row-major per-position logical shape.
    #[must_use]
    pub fn canonical_shape(&self) -> &[u32] {
        &self.canonical_shape
    }

    /// Returns canonical binary64 scalar values in row-major logical order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

struct PlannedObservation<'a> {
    point: LogicalPoint,
    position: u32,
    shape: Vec<u32>,
    values: &'a BlobRef,
}

struct Preflight<'a> {
    observations: Vec<PlannedObservation<'a>>,
    token_ref: &'a BlobRef,
    committed_positions: u32,
    state_digest: Option<BlobDigest>,
    referenced_paths: BTreeSet<String>,
}

/// A family-specific view over canonical observations.
#[derive(Debug, Clone)]
pub struct ObservationFamilyView<'a> {
    family: ObservationFamily,
    position_coverage: ObservationCoverage,
    observations: &'a [CanonicalObservation],
}

impl ObservationFamilyView<'_> {
    /// Returns this view's family.
    #[must_use]
    pub const fn family(&self) -> ObservationFamily {
        self.family
    }

    /// Returns the exact capability-declared position coverage.
    #[must_use]
    pub const fn position_coverage(&self) -> ObservationCoverage {
        self.position_coverage
    }

    /// Iterates matching canonical observations in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = &CanonicalObservation> {
        self.observations
            .iter()
            .filter(move |observation| observation.point.family == self.family)
    }
}

/// Whether an adapter declared and supplied a canonical observation family.
#[derive(Debug, Clone)]
pub enum ObservationAvailability<'a> {
    /// The adapter advertised the family and supplied complete coverage.
    Available(ObservationFamilyView<'a>),
    /// The adapter did not advertise this optional family.
    Unavailable,
}

/// Whether a capability-declared semantic KV-state digest was supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDigestAvailability {
    /// The exact v0 semantic state digest.
    Available(BlobDigest),
    /// The adapter did not advertise the semantic-state hook.
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NormalizationContext {
    fixture_id: FixtureId,
    profile_id: ProfileId,
    environment_digest: BlobDigest,
    dispatch_digest: BlobDigest,
}

/// Domain-separated identity of all controlled execution inputs.
///
/// Unlike [`RunId`], this excludes tokens, state results, and observation
/// values so repeatability probes can compare distinct outputs only when their
/// controlled execution context is identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExecutionContextId([u8; 32]);

impl ExecutionContextId {
    /// Returns the raw domain-separated digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for ExecutionContextId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&blake3::Hash::from_bytes(self.0).to_hex())
    }
}

impl NormalizationContext {
    const fn new(
        fixture_id: FixtureId,
        profile_id: ProfileId,
        environment_digest: BlobDigest,
        dispatch_digest: BlobDigest,
    ) -> Self {
        Self {
            fixture_id,
            profile_id,
            environment_digest,
            dispatch_digest,
        }
    }
}

/// A complete normalized run with no public transport representation.
///
/// ```compile_fail
/// use inferspec_normalize::NormalizedRun;
/// let unchecked = NormalizedRun {};
/// ```
#[derive(Clone, PartialEq)]
pub struct NormalizedRun {
    run_id: RunId,
    execution_context_id: ExecutionContextId,
    adapter_id: String,
    evaluator_id: String,
    containment: ExecutionContainment,
    committed_positions: u32,
    token_ids: Vec<u32>,
    state_digest: Option<BlobDigest>,
    observations: Vec<CanonicalObservation>,
    coverage: BTreeMap<ObservationFamily, ObservationCoverage>,
}

impl fmt::Debug for NormalizedRun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NormalizedRun")
            .field("run_id", &self.run_id)
            .field("execution_context_id", &self.execution_context_id)
            .field("adapter_id", &self.adapter_id)
            .field("evaluator_id", &self.evaluator_id)
            .field("containment", &self.containment)
            .field("committed_positions", &self.committed_positions)
            .field("token_count", &self.token_ids.len())
            .field("state_digest", &self.state_digest)
            .field("observation_count", &self.observations.len())
            .field("coverage", &self.coverage)
            .finish()
    }
}

impl NormalizedRun {
    /// Returns the exact semantic run identity.
    #[must_use]
    pub const fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Returns the output-independent controlled execution identity.
    #[must_use]
    pub const fn execution_context_id(&self) -> ExecutionContextId {
        self.execution_context_id
    }

    /// Returns the stable adapter implementation identifier.
    #[must_use]
    pub fn adapter_id(&self) -> &str {
        &self.adapter_id
    }

    /// Returns the evaluator semantics identifier.
    #[must_use]
    pub fn evaluator_id(&self) -> &str {
        &self.evaluator_id
    }

    /// Returns the actual process-tree containment used by the runner.
    #[must_use]
    pub const fn containment(&self) -> ExecutionContainment {
        self.containment
    }

    /// Returns the evaluated semantic position count.
    #[must_use]
    pub const fn committed_positions(&self) -> u32 {
        self.committed_positions
    }

    /// Returns prompt plus any emitted token IDs.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Returns the exact semantic KV-state digest.
    #[must_use]
    pub const fn state_digest(&self) -> StateDigestAvailability {
        match self.state_digest {
            Some(digest) => StateDigestAvailability::Available(digest),
            None => StateDigestAvailability::Unavailable,
        }
    }

    /// Iterates all observations in canonical semantic order.
    #[must_use]
    pub fn observations(&self) -> impl ExactSizeIterator<Item = &CanonicalObservation> {
        self.observations.iter()
    }

    /// Reports a family's declared availability without making hidden hooks mandatory.
    #[must_use]
    pub fn availability(&self, family: ObservationFamily) -> ObservationAvailability<'_> {
        if let Some(&position_coverage) = self.coverage.get(&family) {
            ObservationAvailability::Available(ObservationFamilyView {
                family,
                position_coverage,
                observations: &self.observations,
            })
        } else {
            ObservationAvailability::Unavailable
        }
    }

    /// Builds a `NormalizedRun` from in-memory observations for unit tests of
    /// pure downstream derivation logic, without driving the fixture/runner
    /// I/O pipeline.
    ///
    /// This is available only under the `test-support` feature and must never
    /// be called from production code. The run and execution-context identities
    /// are derived through the exact same canonical builders the real
    /// normalizer uses, so downstream identity-sensitive logic is exercised
    /// faithfully.
    ///
    /// # Errors
    ///
    /// Returns [`NormalizeError::Identity`] if a canonical identity cannot be
    /// derived.
    #[cfg(feature = "testing")]
    #[expect(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    pub fn for_testing(
        fixture_id: inferspec_schema::FixtureId,
        profile_id: inferspec_schema::ProfileId,
        scenario: &inferspec_schema::ScenarioSpec,
        environment_digest: inferspec_schema::BlobDigest,
        dispatch_digest: inferspec_schema::BlobDigest,
        adapter_id: &str,
        evaluator_id: &str,
        containment: ExecutionContainment,
        committed_positions: u32,
        token_ids: Vec<u32>,
        final_logits: Vec<f64>,
    ) -> Result<Self, NormalizeError> {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let context =
            NormalizationContext::new(fixture_id, profile_id, environment_digest, dispatch_digest);
        let mut coverage = BTreeMap::new();
        coverage.insert(
            ObservationFamily::FinalLogits,
            ObservationCoverage::FinalEvaluatedPosition,
        );
        let execution_context_id = identity::build_execution_context_id(
            context,
            scenario,
            adapter_id,
            evaluator_id,
            containment,
            &coverage,
            false,
        )?;
        let observations = vec![CanonicalObservation {
            point: LogicalPoint {
                family: ObservationFamily::FinalLogits,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(
                committed_positions
                    .checked_sub(1)
                    .ok_or(NormalizeError::Extent)?,
            )?,
            canonical_shape: vec![
                u32::try_from(final_logits.len()).map_err(|_| NormalizeError::Extent)?,
            ],
            values: Arc::from(final_logits.as_slice()),
        }];
        let run_id = identity::build_run_id(
            execution_context_id,
            committed_positions,
            &token_ids,
            None,
            &observations,
        )?;
        Ok(Self {
            run_id,
            execution_context_id,
            adapter_id: adapter_id.to_owned(),
            evaluator_id: evaluator_id.to_owned(),
            containment,
            committed_positions,
            token_ids,
            state_digest: None,
            observations,
            coverage,
        })
    }

    /// Builds a `NormalizedRun` for one constructed mechanics control, carrying
    /// the control's preregistered exact vector as the observed final-logit
    /// vector and deriving the run/execution-context identities through the
    /// exact same canonical builders the real normalizer uses.
    ///
    /// This is the narrow production constructor used by the calibration
    /// collector's real executor for the constructed exact-tie and near-tie
    /// slots (roster ordinals 24–32). It is **not** a test double and is always
    /// available. The gate is structural: it accepts only a constructed
    /// [`ComparisonWorkload`] (one whose `.values()` is present); an empirical
    /// workload is rejected with [`NormalizeError::LogicalPoint`].
    ///
    /// Honesty contract: a constructed control is a mechanics control, not an
    /// adapter output. The reference adapter computes logits from a model and
    /// cannot emit an arbitrary preregistered vector, so this constructor does
    /// not spawn a subprocess. It carries the preregistered exact vector as the
    /// observed vector *by construction* — that is precisely what a control is.
    /// The `RunId` and `ExecutionContextId` are real (derived through
    /// `build_execution_context_id`/`build_run_id`), so downstream
    /// identity-sensitive tie-classification mechanics are exercised faithfully.
    ///
    /// The execution context is bound to a documented, stable constructed-
    /// control fixture identity and a single-token prefill scenario, so it is
    /// always distinct from any empirical fixture context and never impersonates
    /// a real adapter run. Two calls with the same workload and context inputs
    /// yield two runs that share one `ExecutionContextId` (the control is
    /// deterministic); their `RunId`s are identical, which the schema explicitly
    /// permits ("repeated `RunId`s represent exact repeated output").
    ///
    /// # Errors
    ///
    /// Returns [`NormalizeError::LogicalPoint`] when the workload is not
    /// constructed, and [`NormalizeError::Identity`] if a canonical identity
    /// cannot be derived.
    pub fn for_constructed_control(
        workload: &ComparisonWorkload,
        profile_id: ProfileId,
        environment_digest: BlobDigest,
        dispatch_digest: BlobDigest,
        adapter_id: &str,
        evaluator_id: &str,
        containment: ExecutionContainment,
    ) -> Result<Self, NormalizeError> {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let Some(values) = workload.values() else {
            // Structural gate: only constructed (non-empirical) workloads reach
            // this constructor. An empirical workload has no preregistered
            // exact vector to carry as the observed control.
            return Err(NormalizeError::LogicalPoint);
        };
        let final_logits: Vec<f64> = values.iter().map(|value| value.value()).collect();
        if final_logits.is_empty() || !final_logits.iter().all(|value| value.is_finite()) {
            return Err(NormalizeError::NonFinite);
        }

        // A constructed control has no real fixture or scenario. Bind its
        // execution context to a documented, stable constructed-control
        // identity so it is always distinct from empirical fixture contexts and
        // never impersonates a real adapter run. These constants are
        // descriptive context inputs, not fabricated adapter evidence.
        let fixture_id = inferspec_schema::FixtureId::from_canonical_bytes(
            br#"{"fixture":"inferspec.calibration.constructed-control.v0"}"#,
        )
        .map_err(|_| NormalizeError::Identity)?;
        let scenario = inferspec_schema::ScenarioSpec::prefill(vec![0])
            .map_err(|_| NormalizeError::Identity)?;
        let committed_positions =
            u32::try_from(scenario.tokens().len()).map_err(|_| NormalizeError::Extent)?;
        let token_ids = scenario.tokens().to_vec();

        let context =
            NormalizationContext::new(fixture_id, profile_id, environment_digest, dispatch_digest);
        let mut coverage = BTreeMap::new();
        coverage.insert(
            ObservationFamily::FinalLogits,
            ObservationCoverage::FinalEvaluatedPosition,
        );
        let execution_context_id = identity::build_execution_context_id(
            context,
            &scenario,
            adapter_id,
            evaluator_id,
            containment,
            &coverage,
            false,
        )?;
        let observations = vec![CanonicalObservation {
            point: LogicalPoint {
                family: ObservationFamily::FinalLogits,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(
                committed_positions
                    .checked_sub(1)
                    .ok_or(NormalizeError::Extent)?,
            )?,
            canonical_shape: vec![
                u32::try_from(final_logits.len()).map_err(|_| NormalizeError::Extent)?,
            ],
            values: Arc::from(final_logits.as_slice()),
        }];
        let run_id = identity::build_run_id(
            execution_context_id,
            committed_positions,
            &token_ids,
            None,
            &observations,
        )?;
        Ok(Self {
            run_id,
            execution_context_id,
            adapter_id: adapter_id.to_owned(),
            evaluator_id: evaluator_id.to_owned(),
            containment,
            committed_positions,
            token_ids,
            state_digest: None,
            observations,
            coverage,
        })
    }
}

/// Stable canonical-normalization failure classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum NormalizeError {
    /// Handshake metadata or the terminal event does not match v0.
    #[error("run metadata does not satisfy the v0 normalization contract")]
    Metadata,
    /// A logical point does not follow the exact canonical grammar.
    #[error("logical observation point is invalid")]
    LogicalPoint,
    /// Position, coverage, or shape extents are invalid.
    #[error("observation extent or coverage is invalid")]
    Extent,
    /// An advertised observation is absent or duplicated, or an extra is present.
    #[error("observation inventory is inconsistent with capabilities")]
    Inventory,
    /// Blob metadata, exact bytes, or digest are inconsistent.
    #[error("observation blob failed exact verification")]
    Blob,
    /// An observation contains NaN or infinity.
    #[error("observation contains a non-finite binary64 value")]
    NonFinite,
    /// Returned token IDs violate the scenario or vocabulary contract.
    #[error("returned tokens violate the scenario contract")]
    Tokens,
    /// Canonical run identity construction failed.
    #[error("canonical run identity could not be constructed")]
    Identity,
    /// The verified bundle, bound case, and runner fixture identity disagree.
    #[error("fixture, case, and run identities are inconsistent")]
    Fixture,
}

/// Binds normalization to one validated model, scenario, and identity context.
#[derive(Debug)]
pub struct Normalizer<'a> {
    case: &'a CaseSpec,
    context: NormalizationContext,
}

impl<'a> Normalizer<'a> {
    /// Creates a v0 normalizer bound to one verified bundle and cross-validated case.
    ///
    /// # Errors
    ///
    /// Rejects a case whose canonical model or scenario differs from the
    /// verified fixture bundle.
    pub fn new(
        bundle: &FixtureBundle,
        case: &'a CaseSpec,
        profile_id: ProfileId,
        environment_digest: BlobDigest,
        dispatch_digest: BlobDigest,
    ) -> Result<Self, NormalizeError> {
        let model =
            fs::read(bundle.path().join(CONFIG_JSON)).map_err(|_| NormalizeError::Fixture)?;
        let scenario = fs::read(bundle.path().join(SCENARIO_CANONICAL_JSON))
            .map_err(|_| NormalizeError::Fixture)?;
        let expected_model =
            canonical_json::to_vec(case.model()).map_err(|_| NormalizeError::Fixture)?;
        let expected_scenario =
            canonical_json::to_vec(case.scenario()).map_err(|_| NormalizeError::Fixture)?;
        if model != expected_model || scenario != expected_scenario {
            return Err(NormalizeError::Fixture);
        }
        Ok(Self {
            case,
            context: NormalizationContext::new(
                bundle.id(),
                profile_id,
                environment_digest,
                dispatch_digest,
            ),
        })
    }

    /// Converts a resource-contained, byte-verified runner result into the
    /// canonical semantic observation ABI.
    ///
    /// # Errors
    ///
    /// Rejects malformed coordinates, incomplete advertised coverage, extra
    /// observations, wrong extents, non-finite values, invalid tokens, and any
    /// inconsistency between blob references and captured bytes.
    pub fn normalize(&self, run: &RunSuccess) -> Result<NormalizedRun, NormalizeError> {
        if run.fixture_id() != self.context.fixture_id {
            return Err(NormalizeError::Fixture);
        }
        let (adapter_id, evaluator_id, capabilities) = parse_handshake(run.handshake())?;
        let coverage = observation_coverage(capabilities)?;
        let preflight = preflight_events(
            run.events(),
            self.case.model(),
            self.case.scenario(),
            &coverage,
        )?;
        let token_bytes = verify_blob(run, preflight.token_ref, DType::U32)?;
        let token_ids = decode_tokens(token_bytes, preflight.token_ref.shape())?;
        validate_tokens(
            self.case.model(),
            self.case.scenario(),
            preflight.committed_positions,
            &token_ids,
        )?;
        let state_capability = state_digest_capability(capabilities);
        validate_state_availability(capabilities, preflight.state_digest)?;

        if run.blobs().keys().cloned().collect::<BTreeSet<_>>() != preflight.referenced_paths {
            return Err(NormalizeError::Blob);
        }

        let mut decoded_by_path = BTreeMap::<&str, Arc<[f64]>>::new();
        let mut observations = Vec::with_capacity(preflight.observations.len());
        for planned in preflight.observations {
            let path = planned.values.path().as_str();
            let decoded = if let Some(existing) = decoded_by_path.get(path) {
                Arc::clone(existing)
            } else {
                let bytes = verify_blob(run, planned.values, DType::F64)?;
                let decoded: Arc<[f64]> = decode_f64(bytes)?.into();
                decoded_by_path.insert(path, Arc::clone(&decoded));
                decoded
            };
            observations.push(CanonicalObservation {
                point: planned.point,
                sequence_id: 0,
                position: PositionRange::singleton(planned.position)?,
                canonical_shape: planned.shape,
                values: decoded,
            });
        }
        observations.sort_by_key(canonical_sort_key);
        validate_inventory(
            self.case.model(),
            preflight.committed_positions,
            &coverage,
            &observations,
        )?;

        let containment = normalize_containment(run.containment());
        let execution_context_id = build_execution_context_id(
            self.context,
            self.case.scenario(),
            adapter_id,
            evaluator_id,
            containment,
            &coverage,
            state_capability,
        )?;
        let run_id = build_run_id(
            execution_context_id,
            preflight.committed_positions,
            &token_ids,
            preflight.state_digest,
            &observations,
        )?;
        Ok(NormalizedRun {
            run_id,
            execution_context_id,
            adapter_id: adapter_id.to_owned(),
            evaluator_id: evaluator_id.to_owned(),
            containment,
            committed_positions: preflight.committed_positions,
            token_ids,
            state_digest: preflight.state_digest,
            observations,
            coverage,
        })
    }
}

fn preflight_events<'a>(
    events: &'a [ServerMessage],
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    coverage: &BTreeMap<ObservationFamily, ObservationCoverage>,
) -> Result<Preflight<'a>, NormalizeError> {
    let committed = expected_committed(scenario)?;
    let expected_count = expected_inventory_count(model, committed, coverage)?;
    let expected_capacity = usize::try_from(expected_count).map_err(|_| NormalizeError::Extent)?;
    let mut observations = Vec::with_capacity(expected_capacity.min(events.len()));
    let mut coordinates = BTreeSet::new();
    let mut terminal = None;
    let mut referenced_paths = BTreeSet::new();

    for event in events {
        match event {
            ServerMessage::Observation {
                logical_point,
                position,
                values,
                ..
            } => {
                if observations.len() >= expected_capacity {
                    return Err(NormalizeError::Inventory);
                }
                let point = parse_logical_point(logical_point, model.layer_count())?;
                let Some(&position_coverage) = coverage.get(&point.family) else {
                    return Err(NormalizeError::Inventory);
                };
                let valid_position = match position_coverage {
                    ObservationCoverage::AllEvaluatedPositions => *position < committed,
                    ObservationCoverage::FinalEvaluatedPosition => committed
                        .checked_sub(1)
                        .is_some_and(|final_position| *position == final_position),
                };
                if !valid_position {
                    return Err(NormalizeError::Extent);
                }
                if !coordinates.insert((*position, point.family, point.layer)) {
                    return Err(NormalizeError::Inventory);
                }
                let shape = expected_shape(model, point.family, *position)?;
                if values.shape() != shape {
                    return Err(NormalizeError::Extent);
                }
                referenced_paths.insert(values.path().as_str().to_owned());
                observations.push(PlannedObservation {
                    point,
                    position: *position,
                    shape,
                    values,
                });
            }
            ServerMessage::Complete {
                token_ids,
                committed_positions,
                state_digest,
                ..
            } => {
                if terminal.is_some() || *committed_positions != committed {
                    return Err(NormalizeError::Metadata);
                }
                referenced_paths.insert(token_ids.path().as_str().to_owned());
                terminal = Some((token_ids, *committed_positions, *state_digest));
            }
            ServerMessage::Handshake { .. } | ServerMessage::Error { .. } => {
                return Err(NormalizeError::Metadata);
            }
        }
    }
    if observations.len() != expected_capacity {
        return Err(NormalizeError::Inventory);
    }
    let (token_ref, committed_positions, state_digest) =
        terminal.ok_or(NormalizeError::Metadata)?;
    Ok(Preflight {
        observations,
        token_ref,
        committed_positions,
        state_digest,
        referenced_paths,
    })
}

fn observation_coverage(
    capabilities: &CapabilityPredicate,
) -> Result<BTreeMap<ObservationFamily, ObservationCoverage>, NormalizeError> {
    let coverage = capabilities
        .observations()
        .iter()
        .copied()
        .map(|claim| {
            (
                normalize_family(claim.point()),
                normalize_coverage(claim.position_coverage()),
            )
        })
        .collect::<BTreeMap<_, _>>();
    if !capabilities.supports_v0_dense_cpu_f32_domain()
        || !coverage.contains_key(&ObservationFamily::FinalLogits)
    {
        return Err(NormalizeError::Metadata);
    }
    Ok(coverage)
}

fn validate_state_availability(
    capabilities: &CapabilityPredicate,
    digest: Option<BlobDigest>,
) -> Result<(), NormalizeError> {
    let advertised = state_digest_capability(capabilities);
    (advertised == digest.is_some())
        .then_some(())
        .ok_or(NormalizeError::Metadata)
}

fn state_digest_capability(capabilities: &CapabilityPredicate) -> bool {
    capabilities
        .state_observations()
        .contains(&StateObservation::SemanticKvDigestV0)
}

fn parse_handshake(
    message: &ServerMessage,
) -> Result<(&str, &str, &CapabilityPredicate), NormalizeError> {
    match message {
        ServerMessage::Handshake {
            protocol_version,
            adapter_id,
            evaluator_id,
            capabilities,
            ..
        } if *protocol_version == ADAPTER_PROTOCOL_VERSION => {
            Ok((adapter_id.as_str(), evaluator_id.as_str(), capabilities))
        }
        _ => Err(NormalizeError::Metadata),
    }
}

fn expected_committed(scenario: &ScenarioSpec) -> Result<u32, NormalizeError> {
    let prompt = u32::try_from(scenario.tokens().len()).map_err(|_| NormalizeError::Extent)?;
    match scenario.kind() {
        ScenarioKind::Prefill => Ok(prompt),
        ScenarioKind::Decode => prompt
            .checked_add(
                scenario
                    .max_new_tokens()
                    .ok_or(NormalizeError::Extent)?
                    .get()
                    - 1,
            )
            .ok_or(NormalizeError::Extent),
    }
}

mod logical_point;

use logical_point::parse_logical_point;

fn expected_shape(
    model: &ModelSpec,
    family: ObservationFamily,
    position: u32,
) -> Result<Vec<u32>, NormalizeError> {
    let hidden = model.hidden_size();
    let shape = match family {
        ObservationFamily::EmbeddingOutput
        | ObservationFamily::AttentionNormOutput
        | ObservationFamily::AttentionOutput
        | ObservationFamily::PostAttentionResidual
        | ObservationFamily::FfnNormOutput
        | ObservationFamily::MlpOutput
        | ObservationFamily::ResidualOutput
        | ObservationFamily::FinalNormOutput => vec![hidden],
        ObservationFamily::AttentionQuery => {
            vec![model.query_head_count(), model.head_dim()]
        }
        ObservationFamily::AttentionKey | ObservationFamily::AttentionValue => {
            vec![model.kv_head_count(), model.head_dim()]
        }
        ObservationFamily::AttentionScores | ObservationFamily::AttentionProbabilities => vec![
            model.query_head_count(),
            position.checked_add(1).ok_or(NormalizeError::Extent)?,
        ],
        ObservationFamily::MlpGate | ObservationFamily::MlpUp | ObservationFamily::MlpProduct => {
            vec![model.intermediate_size()]
        }
        ObservationFamily::FinalLogits | ObservationFamily::FilteredLogits => {
            vec![model.vocab_size()]
        }
    };
    Ok(shape)
}

fn verify_blob<'a>(
    run: &'a RunSuccess,
    reference: &BlobRef,
    dtype: DType,
) -> Result<&'a [u8], NormalizeError> {
    if reference.dtype() != dtype
        || reference.layout() != Layout::RowMajor
        || reference.storage_kind() != StorageKind::File
    {
        return Err(NormalizeError::Blob);
    }
    let bytes = run.blob(reference).ok_or(NormalizeError::Blob)?;
    verify_exact_blob_bytes(reference, bytes)?;
    Ok(bytes)
}

fn verify_exact_blob_bytes(reference: &BlobRef, bytes: &[u8]) -> Result<(), NormalizeError> {
    if u64::try_from(bytes.len()).map_err(|_| NormalizeError::Blob)? != reference.byte_length()
        || BlobDigest::digest(bytes) != reference.digest()
    {
        return Err(NormalizeError::Blob);
    }
    Ok(())
}

fn decode_f64(bytes: &[u8]) -> Result<Vec<f64>, NormalizeError> {
    if !bytes.len().is_multiple_of(8) {
        return Err(NormalizeError::Blob);
    }
    bytes
        .chunks_exact(8)
        .map(|encoded| {
            let value = f64::from_bits(u64::from_le_bytes(
                encoded.try_into().map_err(|_| NormalizeError::Blob)?,
            ));
            value
                .is_finite()
                .then_some(value)
                .ok_or(NormalizeError::NonFinite)
        })
        .collect()
}

fn decode_tokens(bytes: &[u8], shape: &[u32]) -> Result<Vec<u32>, NormalizeError> {
    if shape.len() != 1 || !bytes.len().is_multiple_of(4) {
        return Err(NormalizeError::Tokens);
    }
    let tokens = bytes
        .chunks_exact(4)
        .map(|encoded| {
            Ok(u32::from_le_bytes(
                encoded.try_into().map_err(|_| NormalizeError::Tokens)?,
            ))
        })
        .collect::<Result<Vec<_>, NormalizeError>>()?;
    if usize::try_from(shape[0]).map_err(|_| NormalizeError::Tokens)? != tokens.len() {
        return Err(NormalizeError::Tokens);
    }
    Ok(tokens)
}

fn validate_tokens(
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    committed: u32,
    tokens: &[u32],
) -> Result<(), NormalizeError> {
    let expected_len = match scenario.kind() {
        ScenarioKind::Prefill => committed,
        ScenarioKind::Decode => committed.checked_add(1).ok_or(NormalizeError::Tokens)?,
    };
    if usize::try_from(expected_len).map_err(|_| NormalizeError::Tokens)? != tokens.len()
        || !tokens.starts_with(scenario.tokens())
        || tokens.iter().any(|&token| token >= model.vocab_size())
    {
        return Err(NormalizeError::Tokens);
    }
    Ok(())
}

fn canonical_sort_key(observation: &CanonicalObservation) -> (u32, u64) {
    let position = observation.position.start;
    let point = observation.point;
    let rank = match (point.family, point.layer) {
        (ObservationFamily::EmbeddingOutput, None) => 0,
        (family, Some(layer)) => {
            1 + u64::from(layer) * 14 + u64::from(family.rank_in_layer().unwrap_or(0))
        }
        (ObservationFamily::FinalNormOutput, None) => u64::MAX - 2,
        (ObservationFamily::FinalLogits, None) => u64::MAX - 1,
        (ObservationFamily::FilteredLogits, None) => u64::MAX,
        _ => unreachable!("private logical-point invariants were violated"),
    };
    (position, rank)
}

fn validate_inventory(
    model: &ModelSpec,
    committed: u32,
    coverage: &BTreeMap<ObservationFamily, ObservationCoverage>,
    observations: &[CanonicalObservation],
) -> Result<(), NormalizeError> {
    let expected_count = expected_inventory_count(model, committed, coverage)?;
    if u64::try_from(observations.len()).map_err(|_| NormalizeError::Extent)? != expected_count {
        return Err(NormalizeError::Inventory);
    }

    let mut actual = BTreeSet::new();
    for observation in observations {
        let coordinate = (
            observation.position.start,
            observation.point.family,
            observation.point.layer,
        );
        if !actual.insert(coordinate) {
            return Err(NormalizeError::Inventory);
        }
        let Some(&position_coverage) = coverage.get(&observation.point.family) else {
            return Err(NormalizeError::Inventory);
        };
        let valid_position = match position_coverage {
            ObservationCoverage::AllEvaluatedPositions => observation.position.start < committed,
            ObservationCoverage::FinalEvaluatedPosition => committed
                .checked_sub(1)
                .is_some_and(|final_position| observation.position.start == final_position),
        };
        let valid_layer = if observation.point.family.is_layer() {
            observation
                .point
                .layer
                .is_some_and(|layer| layer < model.layer_count())
        } else {
            observation.point.layer.is_none()
        };
        if !valid_position || !valid_layer {
            return Err(NormalizeError::Inventory);
        }
    }
    Ok(())
}

fn expected_inventory_count(
    model: &ModelSpec,
    committed: u32,
    coverage: &BTreeMap<ObservationFamily, ObservationCoverage>,
) -> Result<u64, NormalizeError> {
    coverage
        .iter()
        .try_fold(0_u64, |total, (&family, &position_coverage)| {
            let positions = match position_coverage {
                ObservationCoverage::AllEvaluatedPositions => u64::from(committed),
                ObservationCoverage::FinalEvaluatedPosition => {
                    committed.checked_sub(1).ok_or(NormalizeError::Extent)?;
                    1
                }
            };
            let layers = if family.is_layer() {
                u64::from(model.layer_count())
            } else {
                1
            };
            total
                .checked_add(
                    positions
                        .checked_mul(layers)
                        .ok_or(NormalizeError::Extent)?,
                )
                .ok_or(NormalizeError::Extent)
        })
}

mod identity;

use identity::{build_execution_context_id, build_run_id};

#[cfg(test)]
mod tests;
