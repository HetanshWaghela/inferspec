//! Inspectable scalar mathematical reference for the `InferSpec` v0 profile.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;

use inferspec_fixture::{CONFIG_JSON, FixtureBundle, MODEL_SAFETENSORS, SOURCE_WEIGHTS_BIN};
use inferspec_schema::{CaseSpec, ModelSpec, ScenarioKind, ScenarioSpec};
use safetensors::{Dtype, SafeTensors};
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
use thiserror::Error;

const STATE_DOMAIN: &[u8] = b"inferspec.semantic-kv-state.v0\0";

/// Stable identity of the frozen v0 scalar evaluator used by golden fixture provenance.
pub const EVALUATOR_ID: &str =
    "inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats";

/// A deterministic reference-evaluation failure.
#[derive(Debug, Error)]
pub enum ReferenceError {
    /// Source weights do not match the model tensor contract.
    #[error("invalid source weights: {0}")]
    InvalidWeights(String),
    /// Safetensors do not encode the exact canonical source bits.
    #[error("invalid safetensors: {0}")]
    InvalidSafetensors(String),
    /// Evaluation produced a non-finite value or invalid state.
    #[error("invalid reference evaluation: {0}")]
    InvalidEvaluation(String),
    /// An opt-in mathematical reference fault plan is invalid for the model and scenario.
    #[error("invalid reference fault: {0}")]
    InvalidFault(#[from] ReferenceFaultError),
}

/// A typed failure while validating an opt-in mathematical reference fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ReferenceFaultError {
    /// The requested decoder layer does not exist for a `RoPE` fault.
    #[error("RoPE fault layer {layer} is outside model layer count {layer_count}")]
    LayerOutOfBounds {
        /// Requested zero-based decoder layer.
        layer: u32,
        /// Number of decoder layers in the bound model.
        layer_count: u32,
    },
    /// The requested position is not actually evaluated by the scenario.
    #[error(
        "RoPE fault position {position} is not among {evaluated_positions} evaluated positions"
    )]
    PositionNotEvaluated {
        /// Requested zero-based execution position.
        position: u32,
        /// Number of positions the scenario actually evaluates.
        evaluated_positions: u32,
    },
    /// A zero offset would leave the mathematical execution unchanged.
    #[error("RoPE fault offset must be nonzero")]
    ZeroOffset,
    /// Computing the signed offset position overflowed.
    #[error("RoPE fault position arithmetic overflowed")]
    PositionArithmeticOverflow,
    /// The offset position is outside the model context window.
    #[error(
        "RoPE fault offset position {shifted_position} is outside model context length {context_length}"
    )]
    ContextOutOfBounds {
        /// Signed position after applying the requested offset.
        shifted_position: i64,
        /// Maximum number of positions supported by the bound model.
        context_length: u32,
    },
    /// The requested decoder layer does not exist for a weight-transposition fault.
    #[error("weight-transposition fault layer {layer} is outside model layer count {layer_count}")]
    WeightLayerOutOfBounds {
        /// Requested zero-based decoder layer.
        layer: u32,
        /// Number of decoder layers in the bound model.
        layer_count: u32,
    },
    /// The requested position is not actually evaluated for a weight-transposition fault.
    #[error(
        "weight-transposition fault position {position} is not among {evaluated_positions} evaluated positions"
    )]
    WeightPositionNotEvaluated {
        /// Requested zero-based execution position.
        position: u32,
        /// Number of positions the scenario actually evaluates.
        evaluated_positions: u32,
    },
    /// The target query projection does not have two dimensions.
    #[error("weight-transposition q_proj at layer {layer} must be rank-2, got rank {rank}")]
    WeightProjectionRank {
        /// Target zero-based decoder layer.
        layer: u32,
        /// Number of dimensions in the target projection.
        rank: u32,
    },
    /// The target query projection is not square and therefore has no row-major transpose
    /// under the v0 fault definition.
    #[error("weight-transposition q_proj at layer {layer} must be square, got {rows}x{columns}")]
    WeightProjectionNotSquare {
        /// Target zero-based decoder layer.
        layer: u32,
        /// Number of rows in the target projection.
        rows: u32,
        /// Number of columns in the target projection.
        columns: u32,
    },
    /// Computing the evaluated-position count overflowed before a fault was applied.
    #[error("fault evaluated-position arithmetic overflowed")]
    EvaluatedPositionsArithmeticOverflow,
    /// The requested decoder layer does not exist for a KV-key position-advance fault.
    #[error(
        "KV-key position-advance fault layer {layer} is outside model layer count {layer_count}"
    )]
    KvKeyPositionAdvanceLayerOutOfBounds {
        /// Requested zero-based decoder layer.
        layer: u32,
        /// Number of decoder layers in the bound model.
        layer_count: u32,
    },
    /// The requested position is not actually evaluated for a KV-key position-advance fault.
    #[error(
        "KV-key position-advance fault position {position} is not among {evaluated_positions} evaluated positions"
    )]
    KvKeyPositionAdvancePositionNotEvaluated {
        /// Requested zero-based execution position.
        position: u32,
        /// Number of positions the scenario actually evaluates.
        evaluated_positions: u32,
    },
    /// A zero offset would leave the KV-key position unchanged.
    #[error("KV-key position-advance fault offset must be nonzero")]
    KvKeyPositionAdvanceZeroOffset,
    /// Computing the signed KV-key position overflowed.
    #[error("KV-key position-advance fault position arithmetic overflowed")]
    KvKeyPositionAdvanceArithmeticOverflow,
    /// The KV-key position after applying the offset is outside the model context window.
    #[error(
        "KV-key position-advance fault offset position {shifted_position} is outside model context length {context_length}"
    )]
    KvKeyPositionAdvanceContextOutOfBounds {
        /// Signed key position after applying the requested offset.
        shifted_position: i64,
        /// Maximum number of positions supported by the bound model.
        context_length: u32,
    },
    /// The requested decoder layer does not exist for an MLP-output contribution omission.
    #[error(
        "MLP-output contribution omission fault layer {layer} is outside model layer count {layer_count}"
    )]
    MlpOutputContributionOmissionLayerOutOfBounds {
        /// Requested zero-based decoder layer.
        layer: u32,
        /// Number of decoder layers in the bound model.
        layer_count: u32,
    },
    /// The requested position is not actually evaluated for an MLP-output contribution omission.
    #[error(
        "MLP-output contribution omission fault position {position} is not among {evaluated_positions} evaluated positions"
    )]
    MlpOutputContributionOmissionPositionNotEvaluated {
        /// Requested zero-based execution position.
        position: u32,
        /// Number of positions the scenario actually evaluates.
        evaluated_positions: u32,
    },
    /// The requested decoder layer does not exist for a self-only attention-mask fault.
    #[error(
        "attention self-only mask fault layer {layer} is outside model layer count {layer_count}"
    )]
    AttentionSelfOnlyMaskLayerOutOfBounds {
        /// Requested zero-based decoder layer.
        layer: u32,
        /// Number of decoder layers in the bound model.
        layer_count: u32,
    },
    /// The requested position is not actually evaluated for a self-only attention-mask fault.
    #[error(
        "attention self-only mask fault position {position} is not among {evaluated_positions} evaluated positions"
    )]
    AttentionSelfOnlyMaskPositionNotEvaluated {
        /// Requested zero-based execution position.
        position: u32,
        /// Number of positions the scenario actually evaluates.
        evaluated_positions: u32,
    },
}

/// One opt-in, execution-level `RoPE` position perturbation.
///
/// This is mathematical reference ground truth only. It is intentionally not candidate
/// detection/localization evidence and does not establish Gate A item 5 or 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RopePositionFault {
    layer: u32,
    position: u32,
    offset: i64,
}

impl RopePositionFault {
    /// Creates a fault targeting one zero-based decoder layer and evaluated position.
    #[must_use]
    pub const fn new(layer: u32, position: u32, offset: i64) -> Self {
        Self {
            layer,
            position,
            offset,
        }
    }

    /// Returns the zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }

    /// Returns the signed position offset.
    #[must_use]
    pub const fn offset(self) -> i64 {
        self.offset
    }
}

/// An extensible plan for opt-in mathematical reference faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceFaultPlan {
    /// Pass an offset position to both query and key `RoPE` at one execution point.
    RopePosition(RopePositionFault),
    /// Evaluate one canonical query projection as its row-major transpose at one execution point.
    WeightTransposition(WeightTranspositionFault),
    /// Pass an offset position to only the key `RoPE` at one execution point.
    KvKeyPositionAdvance(KvKeyPositionAdvanceFault),
    /// Omit the MLP output contribution from the residual at one execution point.
    MlpOutputContributionOmission(MlpOutputContributionOmissionFault),
    /// Exclude prior cache keys from attention at one execution point.
    AttentionSelfOnlyMask(AttentionSelfOnlyMaskFault),
}

impl ReferenceFaultPlan {
    /// Wraps a [`RopePositionFault`] as a reference fault plan.
    #[must_use]
    pub const fn rope_position(fault: RopePositionFault) -> Self {
        Self::RopePosition(fault)
    }
}

impl From<RopePositionFault> for ReferenceFaultPlan {
    fn from(fault: RopePositionFault) -> Self {
        Self::rope_position(fault)
    }
}

impl From<inferspec_schema::RopePositionFault> for RopePositionFault {
    fn from(fault: inferspec_schema::RopePositionFault) -> Self {
        Self::new(fault.layer(), fault.position(), fault.offset())
    }
}

/// One opt-in, execution-level query-weight transposition.
///
/// At the selected `(layer, position)`, the scalar reference evaluates the canonical square
/// query projection as its true row-major transpose. This changes only the query projection;
/// key/value weights, `RoPE` position, cache coordinates, and every other query projection stay
/// clean. The earliest possible affected observation is the original-coordinate
/// `block[layer].q_post_rope`. This is mathematical ground truth only: an asymmetric matrix can
/// still be observationally equivalent for an input in the transpose-difference nullspace, and
/// a symmetric matrix is fully equivalent. It does not establish Gate A item 5 or 6, candidate
/// visibility, or localization evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightTranspositionFault {
    layer: u32,
    position: u32,
}

impl WeightTranspositionFault {
    /// Creates a fault targeting one zero-based decoder layer and evaluated position.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

impl ReferenceFaultPlan {
    /// Wraps a [`WeightTranspositionFault`] as a reference fault plan.
    #[must_use]
    pub const fn weight_transposition(fault: WeightTranspositionFault) -> Self {
        Self::WeightTransposition(fault)
    }
}

impl From<WeightTranspositionFault> for ReferenceFaultPlan {
    fn from(fault: WeightTranspositionFault) -> Self {
        Self::weight_transposition(fault)
    }
}

/// One opt-in, execution-level key-only `RoPE` position perturbation.
///
/// At the selected `(layer, position)`, the query uses the canonical position while the key
/// uses the checked offset position. The value projection, cache append index, observation
/// coordinates, and every other scalar operation remain clean. The earliest possible affected
/// observation is the original-coordinate `block[layer].k_post_rope`. This is mathematical
/// ground truth only; it does not establish candidate visibility or Gate A item 5 or 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvKeyPositionAdvanceFault {
    layer: u32,
    position: u32,
    offset: i64,
}

impl KvKeyPositionAdvanceFault {
    /// Creates a key-only position-advance fault at one evaluated point.
    #[must_use]
    pub const fn new(layer: u32, position: u32, offset: i64) -> Self {
        Self {
            layer,
            position,
            offset,
        }
    }

    /// Returns the zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }

    /// Returns the signed key position offset.
    #[must_use]
    pub const fn offset(self) -> i64 {
        self.offset
    }
}

impl ReferenceFaultPlan {
    /// Wraps a [`KvKeyPositionAdvanceFault`] as a reference fault plan.
    #[must_use]
    pub const fn kv_key_position_advance(fault: KvKeyPositionAdvanceFault) -> Self {
        Self::KvKeyPositionAdvance(fault)
    }
}

impl From<KvKeyPositionAdvanceFault> for ReferenceFaultPlan {
    fn from(fault: KvKeyPositionAdvanceFault) -> Self {
        Self::kv_key_position_advance(fault)
    }
}

/// One opt-in, execution-level MLP output contribution omission.
///
/// At the selected `(layer, position)`, the reference still computes and observes `mlp_out`, but
/// omits adding it to `post_attention_residual` before recording `resid_out`. The source tensor
/// inventory, MLP arithmetic, cache coordinates, and every other scalar operation remain clean.
/// The earliest possible affected observation is the original-coordinate
/// `block[layer].resid_out`. This is mathematical ground truth only; a zero MLP output can make
/// the run observationally equivalent, and the fault does not establish candidate visibility or
/// Gate A item 5 or 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlpOutputContributionOmissionFault {
    layer: u32,
    position: u32,
}

impl MlpOutputContributionOmissionFault {
    /// Creates an MLP output contribution omission at one evaluated point.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

impl ReferenceFaultPlan {
    /// Wraps a [`MlpOutputContributionOmissionFault`] as a reference fault plan.
    #[must_use]
    pub const fn mlp_output_contribution_omission(
        fault: MlpOutputContributionOmissionFault,
    ) -> Self {
        Self::MlpOutputContributionOmission(fault)
    }
}

impl From<MlpOutputContributionOmissionFault> for ReferenceFaultPlan {
    fn from(fault: MlpOutputContributionOmissionFault) -> Self {
        Self::mlp_output_contribution_omission(fault)
    }
}

/// One opt-in, execution-level self-only attention mask.
///
/// At the selected `(layer, position)`, the reference computes and observes the same finite raw
/// attention scores as the clean run, then includes only the current cache key in the softmax and
/// value aggregation. Prior-key probabilities are exactly zero and the self probability is
/// exactly one. Position zero has an empty prior-key set and is therefore observationally
/// equivalent. The earliest possible affected observation is the original-coordinate
/// `block[layer].attention_probabilities`. This is mathematical ground truth only; it does not
/// establish candidate visibility or Gate A item 5 or 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionSelfOnlyMaskFault {
    layer: u32,
    position: u32,
}

impl AttentionSelfOnlyMaskFault {
    /// Creates a self-only attention-mask fault at one evaluated point.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

impl ReferenceFaultPlan {
    /// Wraps an [`AttentionSelfOnlyMaskFault`] as a reference fault plan.
    #[must_use]
    pub const fn attention_self_only_mask(fault: AttentionSelfOnlyMaskFault) -> Self {
        Self::AttentionSelfOnlyMask(fault)
    }
}

impl From<AttentionSelfOnlyMaskFault> for ReferenceFaultPlan {
    fn from(fault: AttentionSelfOnlyMaskFault) -> Self {
        Self::attention_self_only_mask(fault)
    }
}

impl From<inferspec_schema::WeightTranspositionFault> for WeightTranspositionFault {
    fn from(fault: inferspec_schema::WeightTranspositionFault) -> Self {
        Self::new(fault.layer(), fault.position())
    }
}

impl From<inferspec_schema::KvKeyPositionAdvanceFault> for KvKeyPositionAdvanceFault {
    fn from(fault: inferspec_schema::KvKeyPositionAdvanceFault) -> Self {
        Self::new(fault.layer(), fault.position(), fault.offset())
    }
}

impl From<inferspec_schema::MlpOutputContributionOmissionFault>
    for MlpOutputContributionOmissionFault
{
    fn from(fault: inferspec_schema::MlpOutputContributionOmissionFault) -> Self {
        Self::new(fault.layer(), fault.position())
    }
}

impl From<inferspec_schema::AttentionSelfOnlyMaskFault> for AttentionSelfOnlyMaskFault {
    fn from(fault: inferspec_schema::AttentionSelfOnlyMaskFault) -> Self {
        Self::new(fault.layer(), fault.position())
    }
}

impl From<inferspec_schema::SemanticFault> for ReferenceFaultPlan {
    fn from(fault: inferspec_schema::SemanticFault) -> Self {
        match fault {
            inferspec_schema::SemanticFault::RopePosition(fault) => {
                Self::rope_position(fault.into())
            }
            inferspec_schema::SemanticFault::WeightTransposition(fault) => {
                Self::weight_transposition(fault.into())
            }
            inferspec_schema::SemanticFault::KvKeyPositionAdvance(fault) => {
                Self::kv_key_position_advance(fault.into())
            }
            inferspec_schema::SemanticFault::MlpOutputContributionOmission(fault) => {
                Self::mlp_output_contribution_omission(fault.into())
            }
            inferspec_schema::SemanticFault::AttentionSelfOnlyMask(fault) => {
                Self::attention_self_only_mask(fault.into())
            }
        }
    }
}

/// One canonical source tensor, stored as both f32 bits and promoted f64 values.
#[derive(Debug, Clone)]
struct SourceTensor {
    shape: Vec<u32>,
    bits: Vec<u32>,
    values: Vec<f64>,
}

/// Validated canonical source weights in exact schema order.
#[derive(Debug, Clone)]
pub struct SourceWeights {
    tensors: BTreeMap<String, SourceTensor>,
}

impl SourceWeights {
    /// Parses the exact little-endian f32 stream defined by the v0 profile.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::InvalidWeights`] for a wrong byte length, non-finite source
    /// value, or shape arithmetic that cannot be represented on this target.
    pub fn from_bytes(model: &ModelSpec, bytes: &[u8]) -> Result<Self, ReferenceError> {
        let expected_bytes = model
            .parameter_count()
            .checked_mul(4)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| ReferenceError::InvalidWeights("byte length overflows usize".into()))?;
        if bytes.len() != expected_bytes {
            return Err(ReferenceError::InvalidWeights(format!(
                "expected {expected_bytes} bytes, got {}",
                bytes.len()
            )));
        }

        let mut offset = 0_usize;
        let mut tensors = BTreeMap::new();
        for spec in model.expected_tensors() {
            let element_count = checked_elements(spec.shape())?;
            let mut bits = Vec::with_capacity(element_count);
            let mut values = Vec::with_capacity(element_count);
            for _ in 0..element_count {
                let encoded: [u8; 4] = bytes
                    .get(offset..offset + 4)
                    .and_then(|encoded| encoded.try_into().ok())
                    .ok_or_else(|| {
                        ReferenceError::InvalidWeights("source stream ended inside a value".into())
                    })?;
                offset += 4;
                let bit_pattern = u32::from_le_bytes(encoded);
                let value = f32::from_bits(bit_pattern);
                if !value.is_finite() {
                    return Err(ReferenceError::InvalidWeights(format!(
                        "{} contains a non-finite value",
                        spec.name()
                    )));
                }
                bits.push(bit_pattern);
                values.push(f64::from(value));
            }
            tensors.insert(
                spec.name().to_owned(),
                SourceTensor {
                    shape: spec.shape().to_vec(),
                    bits,
                    values,
                },
            );
        }
        Ok(Self { tensors })
    }

    /// Verifies that safetensors contain exactly the same names, shapes, dtype, and f32 bits.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::InvalidSafetensors`] when parsing fails or any tensor metadata
    /// or payload differs from the canonical source stream.
    pub fn verify_safetensors(&self, bytes: &[u8]) -> Result<(), ReferenceError> {
        reject_duplicate_header_names(bytes)?;
        let safe = SafeTensors::deserialize(bytes)
            .map_err(|error| ReferenceError::InvalidSafetensors(error.to_string()))?;
        let actual_names = safe.names().into_iter().collect::<BTreeSet<_>>();
        let expected_names = self
            .tensors
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        if actual_names != expected_names {
            return Err(ReferenceError::InvalidSafetensors(
                "tensor inventory does not match the model".into(),
            ));
        }
        for (name, expected) in &self.tensors {
            let actual = safe
                .tensor(name)
                .map_err(|error| ReferenceError::InvalidSafetensors(error.to_string()))?;
            if actual.dtype() != Dtype::F32 {
                return Err(ReferenceError::InvalidSafetensors(format!(
                    "{name} is not F32"
                )));
            }
            let shape = actual
                .shape()
                .iter()
                .map(|&dimension| u32::try_from(dimension))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    ReferenceError::InvalidSafetensors(format!("{name} shape overflows"))
                })?;
            if shape != expected.shape {
                return Err(ReferenceError::InvalidSafetensors(format!(
                    "{name} has the wrong shape"
                )));
            }
            let expected_bytes = expected
                .bits
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect::<Vec<_>>();
            if actual.data() != expected_bytes {
                return Err(ReferenceError::InvalidSafetensors(format!(
                    "{name} bits differ from source weights"
                )));
            }
        }
        Ok(())
    }

    fn tensor(&self, name: &str) -> Result<&SourceTensor, ReferenceError> {
        self.tensors.get(name).ok_or_else(|| {
            ReferenceError::InvalidWeights(format!("missing required tensor {name}"))
        })
    }
}

fn reject_duplicate_header_names(bytes: &[u8]) -> Result<(), ReferenceError> {
    let encoded_length: [u8; 8] = bytes
        .get(..8)
        .and_then(|encoded| encoded.try_into().ok())
        .ok_or_else(|| ReferenceError::InvalidSafetensors("missing header length".into()))?;
    let header_length = usize::try_from(u64::from_le_bytes(encoded_length))
        .map_err(|_| ReferenceError::InvalidSafetensors("header length overflows usize".into()))?;
    let header_end = 8_usize
        .checked_add(header_length)
        .ok_or_else(|| ReferenceError::InvalidSafetensors("header length overflows".into()))?;
    let header = bytes
        .get(8..header_end)
        .ok_or_else(|| ReferenceError::InvalidSafetensors("truncated header".into()))?;

    let mut deserializer = serde_json::Deserializer::from_slice(header);
    deserializer
        .deserialize_map(UniqueHeaderVisitor)
        .map_err(|error| ReferenceError::InvalidSafetensors(error.to_string()))?;
    deserializer
        .end()
        .map_err(|error| ReferenceError::InvalidSafetensors(error.to_string()))
}

struct UniqueHeaderVisitor;

impl<'de> Visitor<'de> for UniqueHeaderVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a safetensors header with unique top-level names")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut names = BTreeSet::new();
        while let Some(name) = map.next_key::<String>()? {
            if !names.insert(name.clone()) {
                return Err(de::Error::custom(format!(
                    "duplicate safetensors header name {name}"
                )));
            }
            map.next_value::<IgnoredAny>()?;
        }
        Ok(())
    }
}

/// One scalar reference observation in canonical logical coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    logical_point: String,
    position: u32,
    shape: Vec<u32>,
    values: Vec<f64>,
}

/// Backward-compatible explicit name for a reference observation.
pub type ReferenceObservation = Observation;

impl Observation {
    /// Returns the stable logical point.
    #[must_use]
    pub fn logical_point(&self) -> &str {
        &self.logical_point
    }

    /// Returns the zero-based evaluated position.
    #[must_use]
    pub const fn position(&self) -> u32 {
        self.position
    }

    /// Returns the canonical logical shape.
    #[must_use]
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }

    /// Returns row-major f64 values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Complete result of one reference scenario.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceRun {
    token_ids: Vec<u32>,
    committed_positions: u32,
    observations: Vec<Observation>,
    state_digest: String,
}

impl ReferenceRun {
    /// Returns prompt plus emitted token IDs.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Returns the number of evaluated positions represented by the cache.
    #[must_use]
    pub const fn committed_positions(&self) -> u32 {
        self.committed_positions
    }

    /// Returns every canonical observation.
    #[must_use]
    pub fn observations(&self) -> &[Observation] {
        &self.observations
    }

    /// Returns the lowercase BLAKE3 semantic-state digest.
    #[must_use]
    pub fn state_digest(&self) -> &str {
        &self.state_digest
    }

    /// Returns the most recent values for a logical point.
    #[must_use]
    pub fn last_values(&self, logical_point: &str) -> Option<&[f64]> {
        self.observations
            .iter()
            .rev()
            .find(|observation| observation.logical_point == logical_point)
            .map(|observation| observation.values.as_slice())
    }
}

#[derive(Debug, Clone, Default)]
struct LayerCache {
    keys: Vec<Vec<Vec<f64>>>,
    values: Vec<Vec<Vec<f64>>>,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedRopePositionFault {
    layer: u32,
    position: u32,
    shifted_position: u32,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedWeightTranspositionFault {
    layer: u32,
    position: u32,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedKvKeyPositionAdvanceFault {
    layer: u32,
    position: u32,
    shifted_position: u32,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedMlpOutputContributionOmissionFault {
    layer: u32,
    position: u32,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedAttentionSelfOnlyMaskFault {
    layer: u32,
    position: u32,
}

#[derive(Debug, Clone, Copy)]
enum ValidatedFault {
    RopePosition(ValidatedRopePositionFault),
    WeightTransposition(ValidatedWeightTranspositionFault),
    KvKeyPositionAdvance(ValidatedKvKeyPositionAdvanceFault),
    MlpOutputContributionOmission(ValidatedMlpOutputContributionOmissionFault),
    AttentionSelfOnlyMask(ValidatedAttentionSelfOnlyMaskFault),
}

/// Bound scalar reference model.
#[derive(Debug, Clone)]
pub struct ReferenceModel {
    model: ModelSpec,
    weights: SourceWeights,
}

impl ReferenceModel {
    /// Loads and cross-validates both canonical weight artifacts from a verified bundle.
    ///
    /// # Errors
    ///
    /// Returns a typed reference error when the model, source stream, or safetensors artifact is
    /// unreadable or violates the v0 profile.
    pub fn load(bundle: &FixtureBundle) -> Result<Self, ReferenceError> {
        let config = fs::read(bundle.path().join(CONFIG_JSON))
            .map_err(|error| ReferenceError::InvalidWeights(error.to_string()))?;
        let model: ModelSpec = inferspec_schema::canonical_json::from_slice(&config)
            .map_err(|error| ReferenceError::InvalidWeights(error.to_string()))?;
        let source = fs::read(bundle.path().join(SOURCE_WEIGHTS_BIN))
            .map_err(|error| ReferenceError::InvalidWeights(error.to_string()))?;
        let weights = SourceWeights::from_bytes(&model, &source)?;
        let safe = fs::read(bundle.path().join(MODEL_SAFETENSORS))
            .map_err(|error| ReferenceError::InvalidSafetensors(error.to_string()))?;
        weights.verify_safetensors(&safe)?;
        Self::new(model, weights)
    }

    /// Binds validated weights to a validated v0 model.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::InvalidWeights`] when the weight inventory differs from the
    /// model's exact tensor contract.
    pub fn new(model: ModelSpec, weights: SourceWeights) -> Result<Self, ReferenceError> {
        let expected_names = model
            .expected_tensors()
            .map(|tensor| tensor.name().to_owned())
            .collect::<BTreeSet<_>>();
        let actual_names = weights.tensors.keys().cloned().collect::<BTreeSet<_>>();
        if expected_names != actual_names {
            return Err(ReferenceError::InvalidWeights(
                "tensor inventory does not match model".into(),
            ));
        }
        for expected in model.expected_tensors() {
            let actual = weights.tensor(expected.name())?;
            if actual.shape != expected.shape() {
                return Err(ReferenceError::InvalidWeights(format!(
                    "{} shape does not match model",
                    expected.name()
                )));
            }
        }
        Ok(Self { model, weights })
    }

    /// Evaluates prefill or exact-count greedy decode using only scalar f64 operations.
    ///
    /// # Errors
    ///
    /// Returns a typed reference error when the scenario is invalid for this model or evaluation
    /// produces a non-finite or structurally invalid intermediate.
    pub fn evaluate(&self, scenario: &ScenarioSpec) -> Result<ReferenceRun, ReferenceError> {
        self.evaluate_internal(scenario, None)
    }

    /// Evaluates with one opt-in mathematical reference fault.
    ///
    /// A [`RopePositionFault`] passes the checked offset position to both query and key `RoPE` at
    /// exactly the selected `(layer, position)`. A [`WeightTranspositionFault`] evaluates only
    /// the selected query projection as its true row-major transpose. A
    /// [`KvKeyPositionAdvanceFault`] keeps query `RoPE` canonical while passing its checked
    /// offset position only to key `RoPE`. An [`MlpOutputContributionOmissionFault`] still
    /// computes and observes `mlp_out` but omits its residual addition at the selected point.
    /// An [`AttentionSelfOnlyMaskFault`] keeps raw attention scores unchanged while including
    /// only the current key in softmax and value aggregation at the selected point.
    /// All other operations and observation coordinates remain unchanged. The result is
    /// mathematical ground truth only; it is not candidate detection/localization evidence and
    /// does not establish Gate A item 5 or 6.
    ///
    /// # Errors
    ///
    /// Returns [`ReferenceError::InvalidFault`] when the plan is not valid for this model and
    /// scenario, or the same typed reference failures as [`Self::evaluate`].
    pub fn evaluate_with_fault(
        &self,
        scenario: &ScenarioSpec,
        plan: &ReferenceFaultPlan,
    ) -> Result<ReferenceRun, ReferenceError> {
        self.evaluate_internal(scenario, Some(plan))
    }

    fn evaluate_internal(
        &self,
        scenario: &ScenarioSpec,
        fault_plan: Option<&ReferenceFaultPlan>,
    ) -> Result<ReferenceRun, ReferenceError> {
        CaseSpec::new(self.model.clone(), scenario.clone())
            .map_err(|error| ReferenceError::InvalidEvaluation(error.to_string()))?;
        let fault = fault_plan
            .map(|plan| self.validate_fault(scenario, plan))
            .transpose()?;
        let mut visible_tokens = scenario.tokens().to_vec();
        let mut caches = vec![LayerCache::default(); self.model.layer_count() as usize];
        let mut observations = Vec::new();
        let mut last_logits = Vec::new();

        for &token in scenario.tokens() {
            last_logits = self.evaluate_token(
                token,
                committed_len(&caches)?,
                &mut caches,
                &mut observations,
                fault,
            )?;
        }

        if scenario.kind() == ScenarioKind::Decode {
            let steps = scenario
                .max_new_tokens()
                .ok_or_else(|| {
                    ReferenceError::InvalidEvaluation("decode step count is absent".into())
                })?
                .get();
            for emission in 0..steps {
                let selected = greedy_token(&last_logits)?;
                visible_tokens.push(selected);
                if emission + 1 < steps {
                    last_logits = self.evaluate_token(
                        selected,
                        committed_len(&caches)?,
                        &mut caches,
                        &mut observations,
                        fault,
                    )?;
                }
            }
        }

        let committed_positions = committed_len(&caches)?;
        let state_digest = digest_state(&self.model, committed_positions, &caches)?;
        Ok(ReferenceRun {
            token_ids: visible_tokens,
            committed_positions,
            observations,
            state_digest,
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeping the closed fault validation matrix contiguous makes it auditable"
    )]
    fn validate_fault(
        &self,
        scenario: &ScenarioSpec,
        plan: &ReferenceFaultPlan,
    ) -> Result<ValidatedFault, ReferenceError> {
        match *plan {
            ReferenceFaultPlan::RopePosition(fault) => {
                if fault.layer >= self.model.layer_count() {
                    return Err(ReferenceFaultError::LayerOutOfBounds {
                        layer: fault.layer,
                        layer_count: self.model.layer_count(),
                    }
                    .into());
                }

                let evaluated_positions = evaluated_positions(scenario)?;
                if fault.position >= evaluated_positions {
                    return Err(ReferenceFaultError::PositionNotEvaluated {
                        position: fault.position,
                        evaluated_positions,
                    }
                    .into());
                }
                if fault.offset == 0 {
                    return Err(ReferenceFaultError::ZeroOffset.into());
                }

                let shifted_position = i64::from(fault.position)
                    .checked_add(fault.offset)
                    .ok_or(ReferenceFaultError::PositionArithmeticOverflow)?;
                if shifted_position < 0
                    || shifted_position >= i64::from(self.model.context_length())
                {
                    return Err(ReferenceFaultError::ContextOutOfBounds {
                        shifted_position,
                        context_length: self.model.context_length(),
                    }
                    .into());
                }
                let shifted_position = u32::try_from(shifted_position)
                    .map_err(|_| ReferenceFaultError::PositionArithmeticOverflow)?;
                Ok(ValidatedFault::RopePosition(ValidatedRopePositionFault {
                    layer: fault.layer,
                    position: fault.position,
                    shifted_position,
                }))
            }
            ReferenceFaultPlan::WeightTransposition(fault) => {
                if fault.layer >= self.model.layer_count() {
                    return Err(ReferenceFaultError::WeightLayerOutOfBounds {
                        layer: fault.layer,
                        layer_count: self.model.layer_count(),
                    }
                    .into());
                }

                let evaluated_positions = evaluated_positions(scenario)?;
                if fault.position >= evaluated_positions {
                    return Err(ReferenceFaultError::WeightPositionNotEvaluated {
                        position: fault.position,
                        evaluated_positions,
                    }
                    .into());
                }

                let tensor = self.weights.tensor(&format!(
                    "model.layers.{}.self_attn.q_proj.weight",
                    fault.layer
                ))?;
                let rank = u32::try_from(tensor.shape.len()).map_err(|_| {
                    ReferenceFaultError::WeightProjectionRank {
                        layer: fault.layer,
                        rank: u32::MAX,
                    }
                })?;
                let [rows, columns] = tensor.shape.as_slice() else {
                    return Err(ReferenceFaultError::WeightProjectionRank {
                        layer: fault.layer,
                        rank,
                    }
                    .into());
                };
                if rows != columns {
                    return Err(ReferenceFaultError::WeightProjectionNotSquare {
                        layer: fault.layer,
                        rows: *rows,
                        columns: *columns,
                    }
                    .into());
                }

                Ok(ValidatedFault::WeightTransposition(
                    ValidatedWeightTranspositionFault {
                        layer: fault.layer,
                        position: fault.position,
                    },
                ))
            }
            ReferenceFaultPlan::KvKeyPositionAdvance(fault) => {
                if fault.layer >= self.model.layer_count() {
                    return Err(ReferenceFaultError::KvKeyPositionAdvanceLayerOutOfBounds {
                        layer: fault.layer,
                        layer_count: self.model.layer_count(),
                    }
                    .into());
                }

                let evaluated_positions = evaluated_positions(scenario)?;
                if fault.position >= evaluated_positions {
                    return Err(
                        ReferenceFaultError::KvKeyPositionAdvancePositionNotEvaluated {
                            position: fault.position,
                            evaluated_positions,
                        }
                        .into(),
                    );
                }
                if fault.offset == 0 {
                    return Err(ReferenceFaultError::KvKeyPositionAdvanceZeroOffset.into());
                }

                let shifted_position = i64::from(fault.position)
                    .checked_add(fault.offset)
                    .ok_or(ReferenceFaultError::KvKeyPositionAdvanceArithmeticOverflow)?;
                if shifted_position < 0
                    || shifted_position >= i64::from(self.model.context_length())
                {
                    return Err(
                        ReferenceFaultError::KvKeyPositionAdvanceContextOutOfBounds {
                            shifted_position,
                            context_length: self.model.context_length(),
                        }
                        .into(),
                    );
                }
                let shifted_position = u32::try_from(shifted_position)
                    .map_err(|_| ReferenceFaultError::KvKeyPositionAdvanceArithmeticOverflow)?;
                Ok(ValidatedFault::KvKeyPositionAdvance(
                    ValidatedKvKeyPositionAdvanceFault {
                        layer: fault.layer,
                        position: fault.position,
                        shifted_position,
                    },
                ))
            }
            ReferenceFaultPlan::MlpOutputContributionOmission(fault) => {
                if fault.layer >= self.model.layer_count() {
                    return Err(
                        ReferenceFaultError::MlpOutputContributionOmissionLayerOutOfBounds {
                            layer: fault.layer,
                            layer_count: self.model.layer_count(),
                        }
                        .into(),
                    );
                }

                let evaluated_positions = evaluated_positions(scenario)?;
                if fault.position >= evaluated_positions {
                    return Err(
                        ReferenceFaultError::MlpOutputContributionOmissionPositionNotEvaluated {
                            position: fault.position,
                            evaluated_positions,
                        }
                        .into(),
                    );
                }

                Ok(ValidatedFault::MlpOutputContributionOmission(
                    ValidatedMlpOutputContributionOmissionFault {
                        layer: fault.layer,
                        position: fault.position,
                    },
                ))
            }
            ReferenceFaultPlan::AttentionSelfOnlyMask(fault) => {
                if fault.layer >= self.model.layer_count() {
                    return Err(ReferenceFaultError::AttentionSelfOnlyMaskLayerOutOfBounds {
                        layer: fault.layer,
                        layer_count: self.model.layer_count(),
                    }
                    .into());
                }

                let evaluated_positions = evaluated_positions(scenario)?;
                if fault.position >= evaluated_positions {
                    return Err(
                        ReferenceFaultError::AttentionSelfOnlyMaskPositionNotEvaluated {
                            position: fault.position,
                            evaluated_positions,
                        }
                        .into(),
                    );
                }

                Ok(ValidatedFault::AttentionSelfOnlyMask(
                    ValidatedAttentionSelfOnlyMaskFault {
                        layer: fault.layer,
                        position: fault.position,
                    },
                ))
            }
        }
    }

    /// Alias for [`Self::evaluate`] used by subprocess-facing callers.
    ///
    /// # Errors
    ///
    /// Returns the same typed failures as [`Self::evaluate`].
    pub fn execute(&self, scenario: &ScenarioSpec) -> Result<ReferenceRun, ReferenceError> {
        self.evaluate(scenario)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeping the scalar block order contiguous makes R2 auditable"
    )]
    fn evaluate_token(
        &self,
        token: u32,
        position: u32,
        caches: &mut [LayerCache],
        observations: &mut Vec<Observation>,
        fault: Option<ValidatedFault>,
    ) -> Result<Vec<f64>, ReferenceError> {
        let hidden = self.model.hidden_size() as usize;
        let embedding = self.weights.tensor("model.embed_tokens.weight")?;
        let start = token as usize * hidden;
        let mut residual = embedding.values[start..start + hidden].to_vec();
        observe(
            observations,
            "embedding_out",
            position,
            &[self.model.hidden_size()],
            &residual,
        )?;

        for (layer, cache) in caches.iter_mut().enumerate() {
            let prefix = format!("model.layers.{layer}");
            let attention_norm = rms_norm(
                &residual,
                &self
                    .weights
                    .tensor(&format!("{prefix}.input_layernorm.weight"))?
                    .values,
                self.model.rms_norm_epsilon(),
            )?;
            observe(
                observations,
                &format!("block[{layer}].attention_norm_out"),
                position,
                &[self.model.hidden_size()],
                &attention_norm,
            )?;

            let query_projection = self
                .weights
                .tensor(&format!("{prefix}.self_attn.q_proj.weight"))?;
            let query = match fault {
                Some(ValidatedFault::WeightTransposition(fault))
                    if u32::try_from(layer).is_ok_and(|layer| layer == fault.layer)
                        && fault.position == position =>
                {
                    matvec_transposed(query_projection, &attention_norm)?
                }
                _ => matvec(query_projection, &attention_norm)?,
            };
            let key = matvec(
                self.weights
                    .tensor(&format!("{prefix}.self_attn.k_proj.weight"))?,
                &attention_norm,
            )?;
            let value = matvec(
                self.weights
                    .tensor(&format!("{prefix}.self_attn.v_proj.weight"))?,
                &attention_norm,
            )?;
            let (query_rope_position, key_rope_position) = match fault {
                Some(ValidatedFault::RopePosition(fault))
                    if u32::try_from(layer).is_ok_and(|layer| layer == fault.layer)
                        && fault.position == position =>
                {
                    (fault.shifted_position, fault.shifted_position)
                }
                Some(ValidatedFault::KvKeyPositionAdvance(fault))
                    if u32::try_from(layer).is_ok_and(|layer| layer == fault.layer)
                        && fault.position == position =>
                {
                    (position, fault.shifted_position)
                }
                _ => (position, position),
            };
            let query = rotate_heads(
                &query,
                self.model.query_head_count(),
                query_rope_position,
                self.model.rope_theta(),
            )?;
            let key = rotate_heads(
                &key,
                self.model.kv_head_count(),
                key_rope_position,
                self.model.rope_theta(),
            )?;
            observe(
                observations,
                &format!("block[{layer}].q_post_rope"),
                position,
                &[self.model.query_head_count(), self.model.head_dim()],
                &query,
            )?;
            observe(
                observations,
                &format!("block[{layer}].k_post_rope"),
                position,
                &[self.model.kv_head_count(), self.model.head_dim()],
                &key,
            )?;
            observe(
                observations,
                &format!("block[{layer}].v"),
                position,
                &[self.model.kv_head_count(), self.model.head_dim()],
                &value,
            )?;

            cache
                .keys
                .push(split_heads(&key, self.model.kv_head_count()));
            cache
                .values
                .push(split_heads(&value, self.model.kv_head_count()));
            let self_only_mask = matches!(
                fault,
                Some(ValidatedFault::AttentionSelfOnlyMask(fault))
                    if u32::try_from(layer).is_ok_and(|layer| layer == fault.layer)
                        && fault.position == position
            );
            let (attention_values, scores, probabilities) = attention(
                &query,
                self.model.query_head_count(),
                self.model.kv_head_count(),
                cache,
                self_only_mask,
            )?;
            let cache_len = u32::try_from(cache.keys.len()).map_err(|_| {
                ReferenceError::InvalidEvaluation("cache length exceeds u32".into())
            })?;
            observe(
                observations,
                &format!("block[{layer}].attention_scores"),
                position,
                &[self.model.query_head_count(), cache_len],
                &scores,
            )?;
            observe(
                observations,
                &format!("block[{layer}].attention_probabilities"),
                position,
                &[self.model.query_head_count(), cache_len],
                &probabilities,
            )?;
            let attention_out = matvec(
                self.weights
                    .tensor(&format!("{prefix}.self_attn.o_proj.weight"))?,
                &attention_values,
            )?;
            observe(
                observations,
                &format!("block[{layer}].attn_out"),
                position,
                &[self.model.hidden_size()],
                &attention_out,
            )?;
            for index in 0..hidden {
                residual[index] += attention_out[index];
            }
            ensure_finite(&residual, "attention residual")?;
            observe(
                observations,
                &format!("block[{layer}].post_attention_residual"),
                position,
                &[self.model.hidden_size()],
                &residual,
            )?;

            let ffn_norm = rms_norm(
                &residual,
                &self
                    .weights
                    .tensor(&format!("{prefix}.post_attention_layernorm.weight"))?
                    .values,
                self.model.rms_norm_epsilon(),
            )?;
            observe(
                observations,
                &format!("block[{layer}].ffn_norm_out"),
                position,
                &[self.model.hidden_size()],
                &ffn_norm,
            )?;
            let gate = matvec(
                self.weights
                    .tensor(&format!("{prefix}.mlp.gate_proj.weight"))?,
                &ffn_norm,
            )?;
            let up = matvec(
                self.weights
                    .tensor(&format!("{prefix}.mlp.up_proj.weight"))?,
                &ffn_norm,
            )?;
            let mut product = Vec::with_capacity(gate.len());
            for (&gate, &up) in gate.iter().zip(&up) {
                product.push(silu(gate)? * up);
            }
            ensure_finite(&product, "SwiGLU product")?;
            observe(
                observations,
                &format!("block[{layer}].mlp_gate"),
                position,
                &[self.model.intermediate_size()],
                &gate,
            )?;
            observe(
                observations,
                &format!("block[{layer}].mlp_up"),
                position,
                &[self.model.intermediate_size()],
                &up,
            )?;
            observe(
                observations,
                &format!("block[{layer}].mlp_product"),
                position,
                &[self.model.intermediate_size()],
                &product,
            )?;
            let mlp_out = matvec(
                self.weights
                    .tensor(&format!("{prefix}.mlp.down_proj.weight"))?,
                &product,
            )?;
            observe(
                observations,
                &format!("block[{layer}].mlp_out"),
                position,
                &[self.model.hidden_size()],
                &mlp_out,
            )?;
            let omit_mlp_output = matches!(
                fault,
                Some(ValidatedFault::MlpOutputContributionOmission(fault))
                    if u32::try_from(layer).is_ok_and(|layer| layer == fault.layer)
                        && fault.position == position
            );
            if !omit_mlp_output {
                for index in 0..hidden {
                    residual[index] += mlp_out[index];
                }
            }
            ensure_finite(&residual, "MLP residual")?;
            observe(
                observations,
                &format!("block[{layer}].resid_out"),
                position,
                &[self.model.hidden_size()],
                &residual,
            )?;
        }

        let final_norm = rms_norm(
            &residual,
            &self.weights.tensor("model.norm.weight")?.values,
            self.model.rms_norm_epsilon(),
        )?;
        observe(
            observations,
            "final_norm_out",
            position,
            &[self.model.hidden_size()],
            &final_norm,
        )?;
        let lm_head = if self.model.tied_embeddings() {
            self.weights.tensor("model.embed_tokens.weight")?
        } else {
            self.weights.tensor("lm_head.weight")?
        };
        let logits = matvec(lm_head, &final_norm)?;
        observe(
            observations,
            "logits",
            position,
            &[self.model.vocab_size()],
            &logits,
        )?;
        observe(
            observations,
            "filtered_logits",
            position,
            &[self.model.vocab_size()],
            &logits,
        )?;
        Ok(logits)
    }
}

fn evaluated_positions(scenario: &ScenarioSpec) -> Result<u32, ReferenceFaultError> {
    let prompt_positions = u32::try_from(scenario.tokens().len())
        .map_err(|_| ReferenceFaultError::EvaluatedPositionsArithmeticOverflow)?;
    let continuation_positions = match scenario.max_new_tokens() {
        Some(steps) => steps
            .get()
            .checked_sub(1)
            .ok_or(ReferenceFaultError::EvaluatedPositionsArithmeticOverflow)?,
        None => 0,
    };
    prompt_positions
        .checked_add(continuation_positions)
        .ok_or(ReferenceFaultError::EvaluatedPositionsArithmeticOverflow)
}

fn checked_elements(shape: &[u32]) -> Result<usize, ReferenceError> {
    shape.iter().try_fold(1_usize, |elements, &dimension| {
        elements.checked_mul(dimension as usize).ok_or_else(|| {
            ReferenceError::InvalidWeights("tensor element count overflows usize".into())
        })
    })
}

fn committed_len(caches: &[LayerCache]) -> Result<u32, ReferenceError> {
    let cache = caches.first().ok_or_else(|| {
        ReferenceError::InvalidEvaluation("model has no reference cache layer".into())
    })?;
    u32::try_from(cache.keys.len())
        .map_err(|_| ReferenceError::InvalidEvaluation("cache length exceeds u32".into()))
}

fn matvec(tensor: &SourceTensor, input: &[f64]) -> Result<Vec<f64>, ReferenceError> {
    if tensor.shape.len() != 2 || tensor.shape[1] as usize != input.len() {
        return Err(ReferenceError::InvalidEvaluation(
            "invalid matvec shape".into(),
        ));
    }
    let rows = tensor.shape[0] as usize;
    let columns = input.len();
    let mut output = vec![0.0; rows];
    for (row, output_value) in output.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (column, &input_value) in input.iter().enumerate() {
            let product = tensor.values[row * columns + column] * input_value;
            sum += product;
        }
        *output_value = sum;
    }
    ensure_finite(&output, "matrix product")?;
    Ok(output)
}

fn matvec_transposed(tensor: &SourceTensor, input: &[f64]) -> Result<Vec<f64>, ReferenceError> {
    if tensor.shape.len() != 2
        || tensor.shape[0] != tensor.shape[1]
        || tensor.shape[1] as usize != input.len()
    {
        return Err(ReferenceError::InvalidEvaluation(
            "invalid transposed matvec shape".into(),
        ));
    }
    let width = input.len();
    let mut output = vec![0.0; width];
    for (row, output_value) in output.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (column, &input_value) in input.iter().enumerate() {
            let product = tensor.values[column * width + row] * input_value;
            sum += product;
        }
        *output_value = sum;
    }
    ensure_finite(&output, "transposed matrix product")?;
    Ok(output)
}

fn rms_norm(input: &[f64], weight: &[f64], epsilon: f64) -> Result<Vec<f64>, ReferenceError> {
    let mut squares = 0.0;
    for &value in input {
        let square = finite_scalar(value * value, "RMSNorm square")?;
        squares = finite_scalar(squares + square, "RMSNorm square sum")?;
    }
    let width = u32::try_from(input.len())
        .map_err(|_| ReferenceError::InvalidEvaluation("RMSNorm width exceeds u32".into()))?;
    let mean_square = finite_scalar(squares / f64::from(width), "RMSNorm mean square")?;
    let radicand = finite_scalar(mean_square + epsilon, "RMSNorm radicand")?;
    let denominator = finite_scalar(libm::sqrt(radicand), "RMSNorm denominator")?;
    let output = input
        .iter()
        .zip(weight)
        .map(|(&value, &weight)| (weight * value) / denominator)
        .collect::<Vec<_>>();
    ensure_finite(&output, "RMSNorm")?;
    Ok(output)
}

fn rotate_heads(
    values: &[f64],
    head_count: u32,
    position: u32,
    theta: f64,
) -> Result<Vec<f64>, ReferenceError> {
    let head_dim = values.len() / head_count as usize;
    let head_dim_u32 = u32::try_from(head_dim)
        .map_err(|_| ReferenceError::InvalidEvaluation("head dimension exceeds u32".into()))?;
    let mut output = values.to_vec();
    for head in 0..head_count as usize {
        let start = head * head_dim;
        let half = head_dim / 2;
        for coordinate in 0..half {
            let coordinate = u32::try_from(coordinate).map_err(|_| {
                ReferenceError::InvalidEvaluation("RoPE coordinate exceeds u32".into())
            })?;
            let twice_coordinate = coordinate.checked_mul(2).ok_or_else(|| {
                ReferenceError::InvalidEvaluation("RoPE coordinate overflow".into())
            })?;
            let exponent = -f64::from(twice_coordinate) / f64::from(head_dim_u32);
            let frequency = libm::pow(theta, exponent);
            let angle = f64::from(position) * frequency;
            let cosine = libm::cos(angle);
            let sine = libm::sin(angle);
            let coordinate = coordinate as usize;
            let first = values[start + coordinate];
            let second = values[start + coordinate + half];
            output[start + coordinate] = first * cosine - second * sine;
            output[start + coordinate + half] = first * sine + second * cosine;
        }
    }
    ensure_finite(&output, "RoPE")?;
    Ok(output)
}

fn split_heads(values: &[f64], head_count: u32) -> Vec<Vec<f64>> {
    let head_dim = values.len() / head_count as usize;
    values.chunks_exact(head_dim).map(<[f64]>::to_vec).collect()
}

type AttentionResult = (Vec<f64>, Vec<f64>, Vec<f64>);

fn attention(
    query: &[f64],
    query_heads: u32,
    kv_heads: u32,
    cache: &LayerCache,
    self_only_mask: bool,
) -> Result<AttentionResult, ReferenceError> {
    let query_vectors = split_heads(query, query_heads);
    let head_dim = query_vectors[0].len();
    let head_dim_u32 = u32::try_from(head_dim)
        .map_err(|_| ReferenceError::InvalidEvaluation("head dimension exceeds u32".into()))?;
    let group_size = query_heads / kv_heads;
    let mut output = Vec::with_capacity(query.len());
    let mut all_scores = Vec::with_capacity(query_heads as usize * cache.keys.len());
    let mut all_probabilities = Vec::with_capacity(all_scores.capacity());
    for (query_head, query_vector) in query_vectors.iter().enumerate() {
        let kv_head = query_head / group_size as usize;
        let mut scores = Vec::with_capacity(cache.keys.len());
        for keys_at_position in &cache.keys {
            let mut dot = 0.0;
            for component in 0..head_dim {
                dot += query_vector[component] * keys_at_position[kv_head][component];
            }
            scores.push(dot / libm::sqrt(f64::from(head_dim_u32)));
        }
        let first_eligible = if self_only_mask {
            scores.len().checked_sub(1).ok_or_else(|| {
                ReferenceError::InvalidEvaluation(
                    "self-only attention mask has no current cache key".into(),
                )
            })?
        } else {
            0
        };
        let maximum = scores[first_eligible..]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut denominator = 0.0;
        let mut probabilities = Vec::with_capacity(scores.len());
        for (index, &score) in scores.iter().enumerate() {
            if index < first_eligible {
                probabilities.push(0.0);
                continue;
            }
            let numerator = libm::exp(score - maximum);
            probabilities.push(numerator);
            denominator += numerator;
        }
        for probability in &mut probabilities {
            *probability /= denominator;
        }
        let mut head_output = vec![0.0; head_dim];
        for (position, &probability) in probabilities.iter().enumerate() {
            if position < first_eligible {
                continue;
            }
            for (component, output_value) in head_output.iter_mut().enumerate() {
                *output_value += probability * cache.values[position][kv_head][component];
            }
        }
        all_scores.extend_from_slice(&scores);
        all_probabilities.extend_from_slice(&probabilities);
        output.extend_from_slice(&head_output);
    }
    ensure_finite(&output, "attention")?;
    ensure_finite(&all_scores, "attention scores")?;
    ensure_finite(&all_probabilities, "attention probabilities")?;
    Ok((output, all_scores, all_probabilities))
}

fn silu(value: f64) -> Result<f64, ReferenceError> {
    let exponential = finite_scalar(libm::exp(-value), "SiLU exponential")?;
    let denominator = finite_scalar(1.0 + exponential, "SiLU denominator")?;
    finite_scalar(value / denominator, "SiLU result")
}

fn greedy_token(logits: &[f64]) -> Result<u32, ReferenceError> {
    ensure_finite(logits, "logits")?;
    let mut selected = 0_usize;
    for index in 1..logits.len() {
        if logits[index] > logits[selected] {
            selected = index;
        }
    }
    u32::try_from(selected)
        .map_err(|_| ReferenceError::InvalidEvaluation("token index overflows u32".into()))
}

fn observe(
    observations: &mut Vec<Observation>,
    logical_point: &str,
    position: u32,
    shape: &[u32],
    values: &[f64],
) -> Result<(), ReferenceError> {
    ensure_finite(values, logical_point)?;
    observations.push(Observation {
        logical_point: logical_point.to_owned(),
        position,
        shape: shape.to_vec(),
        values: values.to_vec(),
    });
    Ok(())
}

fn ensure_finite(values: &[f64], point: &str) -> Result<(), ReferenceError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(ReferenceError::InvalidEvaluation(format!(
            "{point} contains a non-finite value"
        )))
    }
}

fn finite_scalar(value: f64, point: &str) -> Result<f64, ReferenceError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ReferenceError::InvalidEvaluation(format!(
            "{point} is non-finite"
        )))
    }
}

fn digest_state(
    model: &ModelSpec,
    committed_positions: u32,
    caches: &[LayerCache],
) -> Result<String, ReferenceError> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(STATE_DOMAIN);
    for dimension in [
        model.layer_count(),
        committed_positions,
        model.kv_head_count(),
        model.head_dim(),
    ] {
        hasher.update(&dimension.to_le_bytes());
    }
    for layer in caches {
        for position in 0..committed_positions as usize {
            for head in 0..model.kv_head_count() as usize {
                for values in [&layer.keys[position][head], &layer.values[position][head]] {
                    ensure_finite(values, "semantic cache")?;
                    for &value in values {
                        hasher.update(&value.to_bits().to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Public operator seams used only by hand-authored F-05 goldens.
pub mod golden_operators {
    use super::{ReferenceError, rms_norm, rotate_heads, silu};

    /// Applies canonical `RMSNorm` in its normative scalar operation order.
    ///
    /// # Errors
    ///
    /// Returns a typed reference error if evaluation produces a non-finite value or the input
    /// width cannot be represented by the v0 scalar evaluator.
    pub fn ordered_rms_norm(
        values: &[f64],
        weights: &[f64],
        epsilon: f64,
    ) -> Result<Vec<f64>, ReferenceError> {
        rms_norm(values, weights, epsilon)
    }

    /// Applies canonical `SiLU` while exposing non-finite primitive failures.
    ///
    /// # Errors
    ///
    /// Returns a typed reference error if any primitive result is non-finite.
    pub fn ordered_silu(value: f64) -> Result<f64, ReferenceError> {
        silu(value)
    }

    /// Applies canonical half-split `RoPE` to one head.
    ///
    /// # Errors
    ///
    /// Returns a typed reference error if evaluation produces a non-finite value or a dimension
    /// cannot be represented by the v0 scalar evaluator.
    pub fn half_split_rope(
        values: &[f64],
        position: u32,
        theta: f64,
    ) -> Result<Vec<f64>, ReferenceError> {
        rotate_heads(values, 1, position, theta)
    }

    /// Returns the contiguous KV head used by a query head.
    #[must_use]
    pub const fn kv_head_for_query(query_head: u32, query_heads: u32, kv_heads: u32) -> u32 {
        query_head / (query_heads / kv_heads)
    }
}

#[cfg(test)]
mod tests {
    use inferspec_schema::{DenseLlamaGqaV0Input, ScenarioSpec};

    use super::{
        LayerCache, ModelSpec, ReferenceError, ReferenceFaultError, ReferenceFaultPlan,
        ReferenceModel, SourceWeights, WeightTranspositionFault, digest_state,
    };

    #[test]
    fn state_digest_pins_layer_position_head_component_kv_order_and_signed_zero() {
        let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            vocab_size: 2,
            context_length: 2,
            layer_count: 1,
            hidden_size: 8,
            query_head_count: 4,
            kv_head_count: 2,
            intermediate_size: 8,
            rms_norm_epsilon: 1.0,
            rope_theta: 10_000.0,
            tied_embeddings: true,
        })
        .unwrap();
        let cache = LayerCache {
            keys: vec![
                vec![vec![0.0, -0.0], vec![1.0, 2.0]],
                vec![vec![7.0, 8.0], vec![9.0, 10.0]],
            ],
            values: vec![
                vec![vec![3.0, 4.0], vec![5.0, 6.0]],
                vec![vec![11.0, 12.0], vec![13.0, 14.0]],
            ],
        };

        assert_eq!(
            digest_state(&model, 2, &[cache]).unwrap(),
            "d0a710f8f184412cbe2d1bd27cb584402e8c947e92df623815e08f513ee17672"
        );
    }

    #[test]
    fn weight_transposition_defensive_shape_validation_is_typed() {
        let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            vocab_size: 2,
            context_length: 2,
            layer_count: 1,
            hidden_size: 4,
            query_head_count: 2,
            kv_head_count: 1,
            intermediate_size: 4,
            rms_norm_epsilon: 1.0,
            rope_theta: 2.0,
            tied_embeddings: true,
        })
        .unwrap();
        let bytes = vec![0_u8; usize::try_from(model.parameter_count()).unwrap() * 4];
        for malformed_shape in [vec![4, 3], vec![16]] {
            let mut weights = SourceWeights::from_bytes(&model, &bytes).unwrap();
            weights
                .tensors
                .get_mut("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .shape = malformed_shape.clone();
            let reference = ReferenceModel {
                model: model.clone(),
                weights,
            };
            let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
            let error = reference
                .evaluate_with_fault(
                    &scenario,
                    &ReferenceFaultPlan::from(WeightTranspositionFault::new(0, 0)),
                )
                .unwrap_err();
            match malformed_shape.as_slice() {
                [rows, columns] => assert!(matches!(
                    error,
                    ReferenceError::InvalidFault(ReferenceFaultError::WeightProjectionNotSquare {
                        layer: 0,
                        rows: actual_rows,
                        columns: actual_columns,
                    }) if actual_rows == *rows && actual_columns == *columns
                )),
                _ => assert!(matches!(
                    error,
                    ReferenceError::InvalidFault(ReferenceFaultError::WeightProjectionRank {
                        layer: 0,
                        rank: 1,
                    })
                )),
            }
        }
    }
}
