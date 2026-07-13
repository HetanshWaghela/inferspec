//! Canonical observation normalization for `InferSpec`.
//!
//! The normalizer is the only crate that translates the adapter transport into
//! the logical v0 observation ABI. It validates transport metadata and exact
//! bytes, then exposes only typed coordinates and canonical scalar values.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;

use inferspec_fixture::{CONFIG_JSON, FixtureBundle, SCENARIO_CANONICAL_JSON};
use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, BlobRef, CapabilityPredicate, DType, Layout, ObservablePoint,
    PositionCoverage, ServerMessage, StateObservation, StorageKind,
};
use inferspec_runner::{ContainmentMechanism, RunSuccess};
use inferspec_schema::canonical_json;
use inferspec_schema::{
    BlobDigest, CaseSpec, FixtureId, ModelSpec, RunId, ScenarioKind, ScenarioSpec,
};
use serde::Serialize;
use thiserror::Error;

pub use inferspec_schema::ProfileId;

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
    values: Vec<f64>,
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
                .zip(&other.values)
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
    #[expect(
        clippy::too_many_lines,
        reason = "the normalization transaction keeps validation order visible and fail-closed"
    )]
    pub fn normalize(&self, run: &RunSuccess) -> Result<NormalizedRun, NormalizeError> {
        if run.fixture_id() != Some(self.context.fixture_id) {
            return Err(NormalizeError::Fixture);
        }
        let (adapter_id, evaluator_id, capabilities) = parse_handshake(run.handshake())?;
        let coverage = observation_coverage(capabilities)?;

        let mut observations = Vec::new();
        let mut terminal = None;
        let mut referenced_paths = BTreeSet::new();
        for event in run.events() {
            match event {
                ServerMessage::Observation {
                    logical_point,
                    position,
                    values,
                    ..
                } => {
                    let point =
                        parse_logical_point(logical_point, self.case.model().layer_count())?;
                    if !coverage.contains_key(&point.family) {
                        return Err(NormalizeError::Inventory);
                    }
                    if *position >= expected_committed(self.case.scenario())? {
                        return Err(NormalizeError::Extent);
                    }
                    let shape = expected_shape(self.case.model(), point.family, *position)?;
                    if values.shape() != shape {
                        return Err(NormalizeError::Extent);
                    }
                    referenced_paths.insert(values.path().as_str().to_owned());
                    let bytes = verify_blob(run, values, DType::F64)?;
                    let decoded = decode_f64(bytes)?;
                    observations.push(CanonicalObservation {
                        point,
                        sequence_id: 0,
                        position: PositionRange::singleton(*position)?,
                        canonical_shape: shape,
                        values: decoded,
                    });
                }
                ServerMessage::Complete {
                    token_ids,
                    committed_positions,
                    state_digest,
                    ..
                } => {
                    if terminal.is_some() {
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
        let (token_ref, committed_positions, state_digest) =
            terminal.ok_or(NormalizeError::Metadata)?;
        let expected_committed = expected_committed(self.case.scenario())?;
        if committed_positions != expected_committed {
            return Err(NormalizeError::Extent);
        }
        let token_bytes = verify_blob(run, token_ref, DType::U32)?;
        let token_ids = decode_tokens(token_bytes, token_ref.shape())?;
        validate_tokens(
            self.case.model(),
            self.case.scenario(),
            committed_positions,
            &token_ids,
        )?;
        let state_capability = state_digest_capability(capabilities);
        validate_state_availability(capabilities, state_digest)?;

        if run.blobs().keys().cloned().collect::<BTreeSet<_>>() != referenced_paths {
            return Err(NormalizeError::Blob);
        }

        observations.sort_by_key(canonical_sort_key);
        validate_inventory(
            self.case.model(),
            committed_positions,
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
            committed_positions,
            &token_ids,
            state_digest,
            &observations,
        )?;
        Ok(NormalizedRun {
            run_id,
            execution_context_id,
            adapter_id: adapter_id.to_owned(),
            evaluator_id: evaluator_id.to_owned(),
            containment,
            committed_positions,
            token_ids,
            state_digest,
            observations,
            coverage,
        })
    }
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

fn parse_logical_point(point: &str, layer_count: u32) -> Result<LogicalPoint, NormalizeError> {
    let global = match point {
        "embedding_out" => Some(ObservationFamily::EmbeddingOutput),
        "final_norm_out" => Some(ObservationFamily::FinalNormOutput),
        "logits" => Some(ObservationFamily::FinalLogits),
        "filtered_logits" => Some(ObservationFamily::FilteredLogits),
        _ => None,
    };
    if let Some(family) = global {
        return Ok(LogicalPoint {
            family,
            layer: None,
        });
    }
    let rest = point
        .strip_prefix("block[")
        .ok_or(NormalizeError::LogicalPoint)?;
    let (encoded_layer, suffix) = rest.split_once("].").ok_or(NormalizeError::LogicalPoint)?;
    if encoded_layer.is_empty()
        || (encoded_layer.len() > 1 && encoded_layer.starts_with('0'))
        || !encoded_layer.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(NormalizeError::LogicalPoint);
    }
    let layer = encoded_layer
        .parse::<u32>()
        .map_err(|_| NormalizeError::LogicalPoint)?;
    if layer >= layer_count {
        return Err(NormalizeError::LogicalPoint);
    }
    let family = match suffix {
        "attention_norm_out" => ObservationFamily::AttentionNormOutput,
        "q_post_rope" => ObservationFamily::AttentionQuery,
        "k_post_rope" => ObservationFamily::AttentionKey,
        "v" => ObservationFamily::AttentionValue,
        "attention_scores" => ObservationFamily::AttentionScores,
        "attention_probabilities" => ObservationFamily::AttentionProbabilities,
        "attn_out" => ObservationFamily::AttentionOutput,
        "post_attention_residual" => ObservationFamily::PostAttentionResidual,
        "ffn_norm_out" => ObservationFamily::FfnNormOutput,
        "mlp_gate" => ObservationFamily::MlpGate,
        "mlp_up" => ObservationFamily::MlpUp,
        "mlp_product" => ObservationFamily::MlpProduct,
        "mlp_out" => ObservationFamily::MlpOutput,
        "resid_out" => ObservationFamily::ResidualOutput,
        _ => return Err(NormalizeError::LogicalPoint),
    };
    Ok(LogicalPoint {
        family,
        layer: Some(layer),
    })
}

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
    let expected_count =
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
            })?;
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

#[derive(Serialize)]
struct IdentityObservation<'a> {
    sequence_id: u32,
    position_start: u32,
    position_end: u32,
    point: LogicalPoint,
    shape: &'a [u32],
    value_bits: Vec<String>,
}

#[derive(Serialize)]
struct ExecutionContextRecord<'a> {
    schema: &'static str,
    version: u32,
    fixture_id: String,
    scenario_digest: String,
    profile_id: String,
    profile_version: u32,
    adapter_protocol_version: u32,
    adapter_id: &'a str,
    evaluator_id: &'a str,
    containment: ExecutionContainment,
    environment_digest: String,
    dispatch_digest: String,
    advertised: Vec<IdentityCapability>,
    state_capabilities: Vec<IdentityStateCapability>,
}

#[derive(Serialize)]
struct RunIdentityRecord<'a> {
    schema: &'static str,
    version: u32,
    execution_context_id: String,
    committed_positions: u32,
    token_ids: &'a [u32],
    state_digest: Option<String>,
    observations: Vec<IdentityObservation<'a>>,
}

#[derive(Serialize)]
struct IdentityCapability {
    family: ObservationFamily,
    position_coverage: ObservationCoverage,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum IdentityStateCapability {
    SemanticKvDigestV0,
}

fn build_execution_context_id(
    context: NormalizationContext,
    scenario: &ScenarioSpec,
    adapter_id: &str,
    evaluator_id: &str,
    containment: ExecutionContainment,
    coverage: &BTreeMap<ObservationFamily, ObservationCoverage>,
    state_capability: bool,
) -> Result<ExecutionContextId, NormalizeError> {
    let scenario_bytes = canonical_json::to_vec(scenario).map_err(|_| NormalizeError::Identity)?;
    let record = ExecutionContextRecord {
        schema: "inferspec.execution-context",
        version: 0,
        fixture_id: context.fixture_id.to_string(),
        scenario_digest: BlobDigest::digest(&scenario_bytes).to_string(),
        profile_id: context.profile_id.to_string(),
        profile_version: 0,
        adapter_protocol_version: ADAPTER_PROTOCOL_VERSION,
        adapter_id,
        evaluator_id,
        containment,
        environment_digest: context.environment_digest.to_string(),
        dispatch_digest: context.dispatch_digest.to_string(),
        advertised: coverage
            .iter()
            .map(|(&family, &position_coverage)| IdentityCapability {
                family,
                position_coverage,
            })
            .collect(),
        state_capabilities: if state_capability {
            vec![IdentityStateCapability::SemanticKvDigestV0]
        } else {
            Vec::new()
        },
    };
    let bytes = canonical_json::to_vec(&record).map_err(|_| NormalizeError::Identity)?;
    let mut hasher = blake3::Hasher::new_derive_key("inferspec execution context identity v1");
    hasher.update(&bytes);
    Ok(ExecutionContextId(*hasher.finalize().as_bytes()))
}

fn build_run_id(
    execution_context_id: ExecutionContextId,
    committed_positions: u32,
    token_ids: &[u32],
    state_digest: Option<BlobDigest>,
    observations: &[CanonicalObservation],
) -> Result<RunId, NormalizeError> {
    let observations = observations
        .iter()
        .map(|observation| IdentityObservation {
            sequence_id: observation.sequence_id,
            position_start: observation.position.start,
            position_end: observation.position.end,
            point: observation.point,
            shape: &observation.canonical_shape,
            value_bits: observation
                .values
                .iter()
                .map(|value| format!("{:016x}", value.to_bits()))
                .collect(),
        })
        .collect();
    let record = RunIdentityRecord {
        schema: "inferspec.normalized-run",
        version: 0,
        execution_context_id: execution_context_id.to_string(),
        committed_positions,
        token_ids,
        state_digest: state_digest.map(|digest| digest.to_string()),
        observations,
    };
    let bytes = canonical_json::to_vec(&record).map_err(|_| NormalizeError::Identity)?;
    RunId::from_canonical_bytes(&bytes).map_err(|_| NormalizeError::Identity)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_point_grammar_is_canonical_and_layer_bounded() {
        assert_eq!(
            parse_logical_point("block[0].q_post_rope", 2).unwrap(),
            LogicalPoint {
                family: ObservationFamily::AttentionQuery,
                layer: Some(0)
            }
        );
        for invalid in [
            "block[00].q_post_rope",
            "block[+0].q_post_rope",
            "block[-0].q_post_rope",
            "block[ 0].q_post_rope",
            "block[\u{660}].q_post_rope",
            "block[4294967296].q_post_rope",
            "block[2].q_post_rope",
            "block[0].unknown",
            " block[0].q_post_rope",
        ] {
            assert_eq!(
                parse_logical_point(invalid, 2),
                Err(NormalizeError::LogicalPoint),
                "{invalid}"
            );
        }
    }

    #[test]
    fn exact_shapes_cover_every_frozen_family() {
        let model = test_model();
        let expected = [
            (ObservationFamily::EmbeddingOutput, vec![4]),
            (ObservationFamily::AttentionNormOutput, vec![4]),
            (ObservationFamily::AttentionQuery, vec![2, 2]),
            (ObservationFamily::AttentionKey, vec![1, 2]),
            (ObservationFamily::AttentionValue, vec![1, 2]),
            (ObservationFamily::AttentionScores, vec![2, 3]),
            (ObservationFamily::AttentionProbabilities, vec![2, 3]),
            (ObservationFamily::AttentionOutput, vec![4]),
            (ObservationFamily::PostAttentionResidual, vec![4]),
            (ObservationFamily::FfnNormOutput, vec![4]),
            (ObservationFamily::MlpGate, vec![6]),
            (ObservationFamily::MlpUp, vec![6]),
            (ObservationFamily::MlpProduct, vec![6]),
            (ObservationFamily::MlpOutput, vec![4]),
            (ObservationFamily::ResidualOutput, vec![4]),
            (ObservationFamily::FinalNormOutput, vec![4]),
            (ObservationFamily::FinalLogits, vec![3]),
            (ObservationFamily::FilteredLogits, vec![3]),
        ];
        for (family, shape) in expected {
            assert_eq!(expected_shape(&model, family, 2).unwrap(), shape);
        }
    }

    #[test]
    fn decoder_preserves_signed_zero_and_subnormal_bits_and_rejects_nonfinite() {
        let negative_zero = f64::from_bits(1_u64 << 63);
        let values = [negative_zero, f64::from_bits(1)];
        let bytes = values
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let decoded = decode_f64(&bytes).unwrap();
        assert_eq!(decoded[0].to_bits(), negative_zero.to_bits());
        assert_eq!(decoded[1].to_bits(), 1);
        let observation = |value| CanonicalObservation {
            point: LogicalPoint {
                family: ObservationFamily::EmbeddingOutput,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(0).unwrap(),
            canonical_shape: vec![1],
            values: vec![value],
        };
        assert_ne!(observation(-0.0), observation(0.0));
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                decode_f64(&value.to_bits().to_le_bytes()),
                Err(NormalizeError::NonFinite)
            );
        }
    }

    #[test]
    fn inventory_rejects_duplicate_missing_and_extra_coordinates() {
        let model = test_model();
        let advertised = BTreeMap::from([(
            ObservationFamily::EmbeddingOutput,
            ObservationCoverage::AllEvaluatedPositions,
        )]);
        let observation = CanonicalObservation {
            point: LogicalPoint {
                family: ObservationFamily::EmbeddingOutput,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(0).unwrap(),
            canonical_shape: vec![4],
            values: vec![0.0; 4],
        };
        assert!(
            validate_inventory(&model, 1, &advertised, std::slice::from_ref(&observation)).is_ok()
        );
        assert_eq!(
            validate_inventory(&model, 1, &advertised, &[observation.clone(), observation]),
            Err(NormalizeError::Inventory)
        );
        assert_eq!(
            validate_inventory(&model, 1, &advertised, &[]),
            Err(NormalizeError::Inventory)
        );
    }

    #[test]
    fn inventory_rejects_huge_declared_layer_space_without_materializing_it() {
        let model = ModelSpec::dense_llama_gqa_v0(inferspec_schema::DenseLlamaGqaV0Input {
            vocab_size: 2,
            context_length: 1,
            layer_count: u32::MAX,
            hidden_size: 2,
            query_head_count: 1,
            kv_head_count: 1,
            intermediate_size: 2,
            rms_norm_epsilon: 0.5,
            rope_theta: 10_000.0,
            tied_embeddings: true,
        })
        .unwrap();
        let coverage = BTreeMap::from([(
            ObservationFamily::MlpOutput,
            ObservationCoverage::AllEvaluatedPositions,
        )]);
        assert_eq!(
            validate_inventory(&model, 1, &coverage, &[]),
            Err(NormalizeError::Inventory)
        );
    }

    #[test]
    fn token_contract_distinguishes_prefill_and_pending_decode_emission() {
        let model = test_model();
        let prefill = ScenarioSpec::prefill(vec![0, 1]).unwrap();
        assert!(validate_tokens(&model, &prefill, 2, &[0, 1]).is_ok());
        assert_eq!(
            validate_tokens(&model, &prefill, 2, &[0, 1, 2]),
            Err(NormalizeError::Tokens)
        );
        let decode = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
        assert!(validate_tokens(&model, &decode, 2, &[0, 1, 2]).is_ok());
        assert_eq!(
            validate_tokens(&model, &decode, 2, &[0, 1]),
            Err(NormalizeError::Tokens)
        );
        assert_eq!(
            validate_tokens(&model, &decode, 2, &[0, 1, 3]),
            Err(NormalizeError::Tokens)
        );
    }

    #[test]
    fn canonical_order_ignores_arrival_order_and_unadvertised_hooks_are_unavailable() {
        let make = |family, position| CanonicalObservation {
            point: LogicalPoint {
                family,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(position).unwrap(),
            canonical_shape: vec![4],
            values: vec![0.0; 4],
        };
        let mut observations = [
            make(ObservationFamily::FinalLogits, 1),
            make(ObservationFamily::EmbeddingOutput, 1),
            make(ObservationFamily::EmbeddingOutput, 0),
        ];
        observations.sort_by_key(canonical_sort_key);
        assert_eq!(observations[0].position.start(), 0);
        assert_eq!(
            observations[1].point.family(),
            ObservationFamily::EmbeddingOutput
        );
        assert_eq!(
            observations[2].point.family(),
            ObservationFamily::FinalLogits
        );

        let run = NormalizedRun {
            run_id: RunId::from_canonical_bytes(br#"{"run":"test"}"#).unwrap(),
            execution_context_id: ExecutionContextId([0; 32]),
            adapter_id: "test".into(),
            evaluator_id: "test".into(),
            containment: ExecutionContainment::ProcessGroup,
            committed_positions: 0,
            token_ids: Vec::new(),
            state_digest: Some(BlobDigest::digest(b"state")),
            observations: Vec::new(),
            coverage: BTreeMap::from([(
                ObservationFamily::FinalLogits,
                ObservationCoverage::FinalEvaluatedPosition,
            )]),
        };
        assert!(matches!(
            run.availability(ObservationFamily::FinalLogits),
            ObservationAvailability::Available(_)
        ));
        assert!(matches!(
            run.availability(ObservationFamily::MlpOutput),
            ObservationAvailability::Unavailable
        ));
    }

    #[test]
    fn v0_normalization_requires_a_typed_final_logits_claim() {
        use inferspec_protocol::{
            Architecture, ContextConstraint, Device, NumericType, ObservablePoint,
            ObservationCapability, PositionCoverage,
        };

        let predicate = |observations| {
            CapabilityPredicate::new(
                vec![0],
                vec![Architecture::DenseLlamaGqaV0],
                vec![Device::Cpu],
                vec![NumericType::F32],
                vec![NumericType::F64],
                ContextConstraint::ValidatedModelContext,
                observations,
                Vec::new(),
            )
        };
        assert!(predicate(Vec::new()).is_err());
        for coverage in [
            PositionCoverage::AllEvaluatedPositions,
            PositionCoverage::FinalEvaluatedPosition,
        ] {
            assert!(
                observation_coverage(
                    &predicate(vec![ObservationCapability::new(
                        ObservablePoint::FinalLogits,
                        coverage,
                    )])
                    .unwrap(),
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn semantic_state_presence_must_match_the_typed_capability() {
        use inferspec_protocol::{
            Architecture, ContextConstraint, Device, NumericType, ObservablePoint,
            ObservationCapability, PositionCoverage,
        };

        let predicate = |state_observations| {
            CapabilityPredicate::new(
                vec![0],
                vec![Architecture::DenseLlamaGqaV0],
                vec![Device::Cpu],
                vec![NumericType::F32],
                vec![NumericType::F64],
                ContextConstraint::ValidatedModelContext,
                vec![ObservationCapability::new(
                    ObservablePoint::FinalLogits,
                    PositionCoverage::FinalEvaluatedPosition,
                )],
                state_observations,
            )
            .unwrap()
        };
        let digest = BlobDigest::digest(b"state");
        assert!(validate_state_availability(&predicate(Vec::new()), None).is_ok());
        assert_eq!(
            validate_state_availability(&predicate(Vec::new()), Some(digest)),
            Err(NormalizeError::Metadata)
        );
        let state = vec![StateObservation::SemanticKvDigestV0];
        assert!(validate_state_availability(&predicate(state.clone()), Some(digest)).is_ok());
        assert_eq!(
            validate_state_availability(&predicate(state), None),
            Err(NormalizeError::Metadata)
        );
    }

    #[test]
    fn exact_blob_recheck_rejects_length_and_digest_mismatch() {
        use inferspec_protocol::{DType, Layout, PortablePath, StorageKind};

        let expected = 1.0_f64.to_bits().to_le_bytes();
        let reference = BlobRef::new(
            BlobDigest::digest(&expected),
            8,
            DType::F64,
            vec![1],
            Layout::RowMajor,
            StorageKind::File,
            PortablePath::new("blobs/value").unwrap(),
        )
        .unwrap();
        assert!(verify_exact_blob_bytes(&reference, &expected).is_ok());
        assert_eq!(
            verify_exact_blob_bytes(&reference, &expected[..4]),
            Err(NormalizeError::Blob)
        );
        assert_eq!(
            verify_exact_blob_bytes(&reference, &2.0_f64.to_bits().to_le_bytes()),
            Err(NormalizeError::Blob)
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one table-like proof pins every controlled context dimension"
    )]
    fn execution_context_identity_separates_controls_from_outputs() {
        let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
        let fixture_id = FixtureId::from_canonical_bytes(br#"{"fixture":"test"}"#).unwrap();
        let profile_id = ProfileId::from_canonical_bytes(br#"{"profile":"v0"}"#).unwrap();
        let make_context = |environment, dispatch| {
            NormalizationContext::new(
                fixture_id,
                profile_id,
                BlobDigest::digest(environment),
                BlobDigest::digest(dispatch),
            )
        };
        let final_only = BTreeMap::from([(
            ObservationFamily::FinalLogits,
            ObservationCoverage::FinalEvaluatedPosition,
        )]);
        let all_positions = BTreeMap::from([(
            ObservationFamily::FinalLogits,
            ObservationCoverage::AllEvaluatedPositions,
        )]);
        let base = build_execution_context_id(
            make_context(b"env-a", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &final_only,
            false,
        )
        .unwrap();
        assert_eq!(
            base,
            build_execution_context_id(
                make_context(b"env-a", b"dispatch-a"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::ProcessGroup,
                &final_only,
                false,
            )
            .unwrap()
        );
        for changed in [
            build_execution_context_id(
                make_context(b"env-b", b"dispatch-a"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::ProcessGroup,
                &final_only,
                false,
            )
            .unwrap(),
            build_execution_context_id(
                make_context(b"env-a", b"dispatch-b"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::ProcessGroup,
                &final_only,
                false,
            )
            .unwrap(),
            build_execution_context_id(
                make_context(b"env-a", b"dispatch-a"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::CgroupV2,
                &final_only,
                false,
            )
            .unwrap(),
            build_execution_context_id(
                make_context(b"env-a", b"dispatch-a"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::ProcessGroup,
                &all_positions,
                false,
            )
            .unwrap(),
            build_execution_context_id(
                make_context(b"env-a", b"dispatch-a"),
                &scenario,
                "adapter.v1",
                "evaluator.v1",
                ExecutionContainment::ProcessGroup,
                &final_only,
                true,
            )
            .unwrap(),
        ] {
            assert_ne!(base, changed);
        }

        let observation = |value| CanonicalObservation {
            point: LogicalPoint {
                family: ObservationFamily::FinalLogits,
                layer: None,
            },
            sequence_id: 0,
            position: PositionRange::singleton(0).unwrap(),
            canonical_shape: vec![1],
            values: vec![value],
        };
        let first_run = build_run_id(base, 1, &[0], None, &[observation(0.0)]).unwrap();
        let second_run = build_run_id(base, 1, &[0], None, &[observation(1.0)]).unwrap();
        assert_ne!(first_run, second_run);
    }

    fn test_model() -> ModelSpec {
        ModelSpec::dense_llama_gqa_v0(inferspec_schema::DenseLlamaGqaV0Input {
            vocab_size: 3,
            context_length: 8,
            layer_count: 2,
            hidden_size: 4,
            query_head_count: 2,
            kv_head_count: 1,
            intermediate_size: 6,
            rms_norm_epsilon: 0.5,
            rope_theta: 10_000.0,
            tied_embeddings: false,
        })
        .unwrap()
    }
}
