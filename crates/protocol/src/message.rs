use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use inferspec_schema::BlobDigest;

use crate::{BlobRef, PortablePath};

/// Current adapter wire protocol version.
pub const ADAPTER_PROTOCOL_VERSION: u32 = 0;

/// A request identifier failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("request ID must contain 1 to 128 portable ASCII identifier characters")]
pub struct RequestIdError;

/// Client-selected identifier used to correlate a request and its events.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct RequestId(String);

impl RequestId {
    /// Validates a request identifier.
    ///
    /// # Errors
    ///
    /// Rejects empty, oversized, or nonportable identifiers.
    pub fn new(value: impl Into<String>) -> Result<Self, RequestIdError> {
        let value = value.into();
        let valid = (1..=128).contains(&value.len())
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
        valid.then_some(Self(value)).ok_or(RequestIdError)
    }

    /// Returns the wire representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for RequestId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Supported architecture constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Architecture {
    /// Frozen dense Llama-like grouped-query profile v0.
    DenseLlamaGqaV0,
}

/// Supported execution-device constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    /// Host scalar CPU execution.
    Cpu,
}

/// Supported logical numeric-type constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumericType {
    /// IEEE 754 binary32 source weights.
    F32,
    /// IEEE 754 binary64 semantic cache and observations.
    F64,
}

/// Constraint on a fixture's validated context length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextConstraint {
    /// The reference accepts the fixture schema's own validated context bound.
    ValidatedModelContext,
}

/// A logical observation family exposed by an adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservablePoint {
    /// Token embedding output.
    EmbeddingOutput,
    /// Per-layer input RMS normalization output.
    AttentionNormOutput,
    /// Per-layer attention key after `RoPE`.
    AttentionKey,
    /// Per-layer attention block output.
    AttentionOutput,
    /// Per-layer attention query after `RoPE`.
    AttentionQuery,
    /// Per-layer attention value.
    AttentionValue,
    /// Per-layer causal attention scores.
    AttentionScores,
    /// Per-layer causal attention probabilities.
    AttentionProbabilities,
    /// Residual after the attention branch.
    PostAttentionResidual,
    /// Per-layer feed-forward RMS normalization output.
    FfnNormOutput,
    /// Per-layer `SwiGLU` gate projection.
    MlpGate,
    /// Per-layer `SwiGLU` up projection.
    MlpUp,
    /// Per-layer elementwise `SwiGLU` product.
    MlpProduct,
    /// Per-layer gated MLP output.
    MlpOutput,
    /// Residual after the MLP branch.
    ResidualOutput,
    /// Final RMS normalization output.
    FinalNormOutput,
    /// Final vocabulary logits.
    FinalLogits,
    /// Logits after the frozen v0 filtering step.
    FilteredLogits,
}

impl ObservablePoint {
    /// Classifies one frozen reference logical-point name.
    #[must_use]
    pub fn from_logical_point(point: &str) -> Option<Self> {
        let block_suffix = point
            .strip_prefix("block[")
            .and_then(|rest| rest.split_once("]."))
            .and_then(|(layer, suffix)| {
                (!layer.is_empty() && layer.bytes().all(|byte| byte.is_ascii_digit()))
                    .then_some(suffix)
            });
        match (point, block_suffix) {
            ("embedding_out", _) => Some(Self::EmbeddingOutput),
            (_, Some("attention_norm_out")) => Some(Self::AttentionNormOutput),
            (_, Some("q_post_rope")) => Some(Self::AttentionQuery),
            (_, Some("k_post_rope")) => Some(Self::AttentionKey),
            (_, Some("v")) => Some(Self::AttentionValue),
            (_, Some("attention_scores")) => Some(Self::AttentionScores),
            (_, Some("attention_probabilities")) => Some(Self::AttentionProbabilities),
            (_, Some("attn_out")) => Some(Self::AttentionOutput),
            (_, Some("post_attention_residual")) => Some(Self::PostAttentionResidual),
            (_, Some("ffn_norm_out")) => Some(Self::FfnNormOutput),
            (_, Some("mlp_gate")) => Some(Self::MlpGate),
            (_, Some("mlp_up")) => Some(Self::MlpUp),
            (_, Some("mlp_product")) => Some(Self::MlpProduct),
            (_, Some("mlp_out")) => Some(Self::MlpOutput),
            (_, Some("resid_out")) => Some(Self::ResidualOutput),
            ("final_norm_out", _) => Some(Self::FinalNormOutput),
            ("logits", _) => Some(Self::FinalLogits),
            ("filtered_logits", _) => Some(Self::FilteredLogits),
            _ => None,
        }
    }
}

/// Exact constraints advertised by an adapter handshake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CapabilityPredicate {
    profile_versions: Vec<u32>,
    architectures: Vec<Architecture>,
    devices: Vec<Device>,
    weight_dtypes: Vec<NumericType>,
    kv_dtypes: Vec<NumericType>,
    context_constraint: ContextConstraint,
    observable_points: Vec<ObservablePoint>,
}

impl CapabilityPredicate {
    /// Returns the exact frozen-profile constraints of the scalar reference.
    #[must_use]
    pub fn reference_v0() -> Self {
        Self {
            profile_versions: vec![0],
            architectures: vec![Architecture::DenseLlamaGqaV0],
            devices: vec![Device::Cpu],
            weight_dtypes: vec![NumericType::F32],
            kv_dtypes: vec![NumericType::F64],
            context_constraint: ContextConstraint::ValidatedModelContext,
            observable_points: vec![
                ObservablePoint::EmbeddingOutput,
                ObservablePoint::AttentionNormOutput,
                ObservablePoint::AttentionKey,
                ObservablePoint::AttentionOutput,
                ObservablePoint::AttentionQuery,
                ObservablePoint::AttentionValue,
                ObservablePoint::AttentionScores,
                ObservablePoint::AttentionProbabilities,
                ObservablePoint::PostAttentionResidual,
                ObservablePoint::FfnNormOutput,
                ObservablePoint::MlpGate,
                ObservablePoint::MlpUp,
                ObservablePoint::MlpProduct,
                ObservablePoint::MlpOutput,
                ObservablePoint::ResidualOutput,
                ObservablePoint::FinalNormOutput,
                ObservablePoint::FinalLogits,
                ObservablePoint::FilteredLogits,
            ],
        }
    }

    /// Returns supported immutable profile versions.
    #[must_use]
    pub fn profile_versions(&self) -> &[u32] {
        &self.profile_versions
    }

    /// Returns exact observable logical-point patterns.
    #[must_use]
    pub fn observable_points(&self) -> &[ObservablePoint] {
        &self.observable_points
    }

    /// Reports whether this is exactly the scalar reference v0 CPU/f32 predicate.
    #[must_use]
    pub fn supports_reference_v0_cpu_f32(&self) -> bool {
        self == &Self::reference_v0()
    }

    /// Reports whether a profile version satisfies this predicate.
    #[must_use]
    pub fn supports_profile_version(&self, version: u32) -> bool {
        self.profile_versions.contains(&version)
    }
}

impl<'de> Deserialize<'de> for CapabilityPredicate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            profile_versions: Vec<u32>,
            architectures: Vec<Architecture>,
            devices: Vec<Device>,
            weight_dtypes: Vec<NumericType>,
            kv_dtypes: Vec<NumericType>,
            context_constraint: ContextConstraint,
            observable_points: Vec<ObservablePoint>,
        }

        let wire = Wire::deserialize(deserializer)?;
        if !strict_set(&wire.profile_versions)
            || !strict_set(&wire.architectures)
            || !strict_set(&wire.devices)
            || !strict_set(&wire.weight_dtypes)
            || !strict_set(&wire.kv_dtypes)
            || !strict_set(&wire.observable_points)
        {
            return Err(serde::de::Error::custom(
                "capability constraint sets must be nonempty, sorted, and unique",
            ));
        }
        Ok(Self {
            profile_versions: wire.profile_versions,
            architectures: wire.architectures,
            devices: wire.devices,
            weight_dtypes: wire.weight_dtypes,
            kv_dtypes: wire.kv_dtypes,
            context_constraint: wire.context_constraint,
            observable_points: wire.observable_points,
        })
    }
}

fn strict_set<T: Ord>(values: &[T]) -> bool {
    !values.is_empty() && values.windows(2).all(|pair| pair[0] < pair[1])
}

/// Client-to-adapter control message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClientMessage {
    /// Negotiates protocol and capabilities before execution.
    Handshake {
        /// Wire protocol version requested by the client.
        protocol_version: u32,
        /// Correlation identifier.
        request_id: RequestId,
    },
    /// Executes one verified fixture and emits blob-backed events.
    Execute {
        /// Wire protocol version requested by the client.
        protocol_version: u32,
        /// Correlation identifier.
        request_id: RequestId,
        /// Working-directory-relative canonical fixture path.
        fixture_path: PortablePath,
        /// Working-directory-relative runner-owned output blob directory.
        blob_directory: PortablePath,
    },
}

impl ClientMessage {
    /// Constructs a handshake for the current protocol.
    #[must_use]
    pub fn handshake(request_id: RequestId) -> Self {
        Self::handshake_with_version(request_id, ADAPTER_PROTOCOL_VERSION)
    }

    /// Constructs a handshake with an explicit version for negotiation tests.
    #[must_use]
    pub fn handshake_with_version(request_id: RequestId, protocol_version: u32) -> Self {
        Self::Handshake {
            protocol_version,
            request_id,
        }
    }

    /// Constructs an execution request for the current protocol.
    #[must_use]
    pub fn execute(
        request_id: RequestId,
        fixture_path: PortablePath,
        blob_directory: PortablePath,
    ) -> Self {
        Self::Execute {
            protocol_version: ADAPTER_PROTOCOL_VERSION,
            request_id,
            fixture_path,
            blob_directory,
        }
    }

    /// Returns the request identifier.
    #[must_use]
    pub const fn request_id(&self) -> &RequestId {
        match self {
            Self::Handshake { request_id, .. } | Self::Execute { request_id, .. } => request_id,
        }
    }

    /// Returns the claimed wire protocol version.
    #[must_use]
    pub const fn protocol_version(&self) -> u32 {
        match self {
            Self::Handshake {
                protocol_version, ..
            }
            | Self::Execute {
                protocol_version, ..
            } => *protocol_version,
        }
    }

    /// Returns execution paths when this is an execute message.
    #[must_use]
    pub const fn execution_paths(&self) -> Option<(&PortablePath, &PortablePath)> {
        match self {
            Self::Execute {
                fixture_path,
                blob_directory,
                ..
            } => Some((fixture_path, blob_directory)),
            Self::Handshake { .. } => None,
        }
    }
}

/// Stable adapter failure classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterErrorCode {
    /// Requested profile or constraints are not supported.
    UnsupportedCapability,
    /// Request order or values are invalid.
    InvalidRequest,
    /// Fixture verification or loading failed.
    InvalidFixture,
    /// Normative reference evaluation failed.
    ReferenceFailure,
    /// Adapter-local failure that does not expose host details.
    Internal,
}

/// Adapter-to-client control message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ServerMessage {
    /// Successful protocol negotiation.
    Handshake {
        /// Current wire protocol version.
        protocol_version: u32,
        /// Correlation identifier from the request.
        request_id: RequestId,
        /// Stable adapter implementation identifier.
        adapter_id: String,
        /// Stable evaluator semantics identifier.
        evaluator_id: String,
        /// Exact supported constraint predicate.
        capabilities: CapabilityPredicate,
    },
    /// One canonical logical observation backed by a binary blob.
    Observation {
        /// Correlation identifier.
        request_id: RequestId,
        /// Zero-based monotonic per-request event sequence.
        sequence: u32,
        /// Frozen logical observation point.
        logical_point: String,
        /// Zero-based evaluated position.
        position: u32,
        /// Immutable f64 little-endian values.
        values: BlobRef,
    },
    /// Successful terminal execution event.
    Complete {
        /// Correlation identifier.
        request_id: RequestId,
        /// Zero-based monotonic per-request event sequence.
        sequence: u32,
        /// Prompt plus emitted u32 token IDs.
        token_ids: BlobRef,
        /// Evaluated cache positions.
        committed_positions: u32,
        /// Lowercase BLAKE3 semantic-state digest.
        state_digest: BlobDigest,
    },
    /// Typed terminal execution failure.
    Error {
        /// Correlation identifier.
        request_id: RequestId,
        /// Zero-based monotonic per-request event sequence.
        sequence: u32,
        /// Stable error classification.
        code: AdapterErrorCode,
        /// Path-free deterministic diagnostic.
        message: String,
    },
}

impl ServerMessage {
    /// Constructs the reference adapter handshake.
    #[must_use]
    pub fn reference_handshake(request_id: RequestId, evaluator_id: &str) -> Self {
        Self::Handshake {
            protocol_version: ADAPTER_PROTOCOL_VERSION,
            request_id,
            adapter_id: "inferspec.reference-subprocess.v0".to_owned(),
            evaluator_id: evaluator_id.to_owned(),
            capabilities: CapabilityPredicate::reference_v0(),
        }
    }

    /// Constructs an observation event.
    #[must_use]
    pub fn observation(
        request_id: RequestId,
        sequence: u32,
        logical_point: &str,
        position: u32,
        values: BlobRef,
    ) -> Self {
        Self::Observation {
            request_id,
            sequence,
            logical_point: logical_point.to_owned(),
            position,
            values,
        }
    }

    /// Constructs a successful terminal event.
    #[must_use]
    pub fn complete(
        request_id: RequestId,
        sequence: u32,
        token_ids: BlobRef,
        committed_positions: u32,
        state_digest: BlobDigest,
    ) -> Self {
        Self::Complete {
            request_id,
            sequence,
            token_ids,
            committed_positions,
            state_digest,
        }
    }

    /// Constructs a typed terminal failure event.
    #[must_use]
    pub fn error(
        request_id: RequestId,
        sequence: u32,
        code: AdapterErrorCode,
        message: &str,
    ) -> Self {
        Self::Error {
            request_id,
            sequence,
            code,
            message: message.to_owned(),
        }
    }

    /// Returns the request identifier.
    #[must_use]
    pub const fn request_id(&self) -> &RequestId {
        match self {
            Self::Handshake { request_id, .. }
            | Self::Observation { request_id, .. }
            | Self::Complete { request_id, .. }
            | Self::Error { request_id, .. } => request_id,
        }
    }

    /// Returns an event sequence, excluding handshake responses.
    #[must_use]
    pub const fn sequence(&self) -> Option<u32> {
        match self {
            Self::Handshake { .. } => None,
            Self::Observation { sequence, .. }
            | Self::Complete { sequence, .. }
            | Self::Error { sequence, .. } => Some(*sequence),
        }
    }

    /// Reports whether this is a terminal request event.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Complete { .. } | Self::Error { .. })
    }
}
