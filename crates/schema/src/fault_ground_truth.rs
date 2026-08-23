//! Canonical v0 ground truth for one mathematical reference fault instance.
//!
//! This artifact is deliberately narrower than a campaign result.  It binds
//! one generated fixture, one semantic reference-level fault, and the first
//! observation that can expose that fault.  Candidate visibility is recorded
//! explicitly, but this type does not infer a candidate result or issue a
//! verdict or policy decision.
//!
//! Observational invariance is possible: an injected operation can yield an
//! `equivalent` instance. A target whose injection path is not reached is
//! `non_triggered`. Both are recorded explicitly instead of silently entering
//! a future detection denominator.

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::canonical_json::{self, CanonicalJsonError};
use crate::{BlobDigest, FixtureId, GenerationIdentity, GeneratorKind};

const GROUND_TRUTH_SCHEMA: &str = "inferspec.fault-ground-truth";
const GROUND_TRUTH_VERSION: u32 = 0;
const GENERATOR_VERSION: u32 = 0;
const CHOICE_SEQUENCE_DOMAIN: &str = "inferspec.fault-ground-truth.choice-sequence.v0";
const MAX_REASON_BYTES: usize = 256;

/// Failure while parsing, producing, or validating a ground-truth artifact.
#[derive(Debug, Error)]
pub enum GroundTruthError {
    /// The supplied bytes are not strict canonical JSON or do not match the
    /// closed document representation.
    #[error("invalid fault ground-truth JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// The document is canonical JSON but violates a v0 semantic invariant.
    #[error("invalid fault ground-truth: {0}")]
    Invalid(String),
}

/// The documented domain prefix used by [`choice_sequence_digest`].
pub const CHOICE_SEQUENCE_DIGEST_DOMAIN: &str = CHOICE_SEQUENCE_DOMAIN;

/// The one exact RNG identity accepted by ground-truth v0.
///
/// This is an enum rather than a free-form algorithm string: a parsed or
/// constructed artifact can only bind `rand_chacha::ChaCha8Rng` from crate
/// version `0.9.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RngIdentity {
    /// `rand_chacha::ChaCha8Rng`, crate version `0.9.0`.
    RandChachaChaCha8RngV0_9_0,
}

impl RngIdentity {
    /// The exact v0 RNG identity.
    pub const CHA_CHA8_RNG_0_9_0: Self = Self::RandChachaChaCha8RngV0_9_0;

    /// Returns the exact algorithm name.
    #[must_use]
    pub const fn algorithm(self) -> &'static str {
        "rand_chacha::ChaCha8Rng"
    }

    /// Returns the exact crate name.
    #[must_use]
    pub const fn crate_name(self) -> &'static str {
        "rand_chacha"
    }

    /// Returns the exact crate version.
    #[must_use]
    pub const fn crate_version(self) -> &'static str {
        "0.9.0"
    }
}

/// Computes the deterministic digest of a complete fixed-width choice
/// sequence.
///
/// The digest input is the UTF-8 bytes of
/// [`CHOICE_SEQUENCE_DIGEST_DOMAIN`], followed by the sequence length as one
/// little-endian `u64`, followed by each choice as one little-endian `u64` in
/// order.  The length is part of the input so a sequence cannot be confused
/// with a prefix of another sequence.  This is only sequence-content
/// identity: the containing ground-truth artifact binds the generator family,
/// exact RNG identity, seed, and fixture context.  It is not a generator or a
/// random-number source.
///
/// # Errors
///
/// Returns [`GroundTruthError::Invalid`] if the sequence length cannot be
/// represented by the documented `u64` length encoding.
pub fn choice_sequence_digest(choices: &[u64]) -> Result<BlobDigest, GroundTruthError> {
    let mut input = Vec::new();
    input.extend_from_slice(CHOICE_SEQUENCE_DOMAIN.as_bytes());
    let length =
        u64::try_from(choices.len()).map_err(|_| invalid("choice sequence length exceeds u64"))?;
    input.extend_from_slice(&length.to_le_bytes());
    for choice in choices {
        input.extend_from_slice(&choice.to_le_bytes());
    }
    Ok(BlobDigest::digest(&input))
}

/// One semantic fault represented by ground-truth v0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RopePositionFault {
    layer: u32,
    position: u32,
    offset: i64,
}

impl RopePositionFault {
    /// Creates a `RoPE` position fault.
    ///
    /// The position is the original evaluated position.  `offset` must be
    /// nonzero when the fault is used to construct a specification.
    #[must_use]
    pub const fn new(layer: u32, position: u32, offset: i64) -> Self {
        Self {
            layer,
            position,
            offset,
        }
    }

    /// Returns the zero-based decoder layer targeted by the fault.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the original evaluated position targeted by the fault.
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

/// One semantic weight-transposition fault represented by ground-truth v0.
///
/// The location identifies the layer and original evaluated position at which
/// the semantic operation is injected.  This variant deliberately has no
/// `RoPE` offset field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeightTranspositionFault {
    layer: u32,
    position: u32,
}

/// A semantic key-position advance at one cache insertion point.
///
/// Only the selected key is rotated with the checked offset position. The
/// query uses its canonical position, the value is unchanged, and the K/V pair
/// remains at its original append index. This is not a cache-slot move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KvKeyPositionAdvanceFault {
    layer: u32,
    position: u32,
    offset: i64,
}

impl KvKeyPositionAdvanceFault {
    /// Creates a key-position advance fault.
    #[must_use]
    pub const fn new(layer: u32, position: u32, offset: i64) -> Self {
        Self {
            layer,
            position,
            offset,
        }
    }

    /// Returns the zero-based decoder layer targeted by the fault.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the original evaluated position targeted by the fault.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }

    /// Returns the signed key-rotation position offset.
    #[must_use]
    pub const fn offset(self) -> i64 {
        self.offset
    }
}

/// A semantic omission of one MLP output residual contribution.
///
/// The selected MLP output is still computed and observed. Only its addition
/// to the post-attention residual is omitted. This is not a missing tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MlpOutputContributionOmissionFault {
    layer: u32,
    position: u32,
}

/// A semantic self-only attention-eligibility fault.
///
/// Raw finite attention scores remain observable, while every prior key is
/// excluded from the selected query's softmax. Position zero is a valid
/// bit-equivalent control because it has no prior key to exclude.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttentionSelfOnlyMaskFault {
    layer: u32,
    position: u32,
}

impl AttentionSelfOnlyMaskFault {
    /// Creates a self-only attention-mask fault.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer targeted by the fault.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the original evaluated position targeted by the fault.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

impl MlpOutputContributionOmissionFault {
    /// Creates an MLP output-contribution omission fault.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer targeted by the fault.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the original evaluated position targeted by the fault.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

impl WeightTranspositionFault {
    /// Creates a weight-transposition fault at one evaluated point.
    #[must_use]
    pub const fn new(layer: u32, position: u32) -> Self {
        Self { layer, position }
    }

    /// Returns the zero-based decoder layer targeted by the fault.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the original evaluated position targeted by the fault.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

/// The closed semantic fault set represented by ground-truth v0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SemanticFault {
    /// An execution-level `RoPE` position offset.
    RopePosition(RopePositionFault),
    /// An execution-level weight transposition.
    WeightTransposition(WeightTranspositionFault),
    /// A key-only position advance at one original cache insertion point.
    KvKeyPositionAdvance(KvKeyPositionAdvanceFault),
    /// An omitted MLP output contribution at one residual addition.
    MlpOutputContributionOmission(MlpOutputContributionOmissionFault),
    /// A self-only attention eligibility mask at one query.
    AttentionSelfOnlyMask(AttentionSelfOnlyMaskFault),
}

impl SemanticFault {
    /// Wraps one `RoPE` position fault.
    #[must_use]
    pub const fn rope_position(fault: RopePositionFault) -> Self {
        Self::RopePosition(fault)
    }

    /// Wraps one weight-transposition fault.
    #[must_use]
    pub const fn weight_transposition(fault: WeightTranspositionFault) -> Self {
        Self::WeightTransposition(fault)
    }

    /// Wraps one key-position advance fault.
    #[must_use]
    pub const fn kv_key_position_advance(fault: KvKeyPositionAdvanceFault) -> Self {
        Self::KvKeyPositionAdvance(fault)
    }

    /// Wraps one MLP output-contribution omission fault.
    #[must_use]
    pub const fn mlp_output_contribution_omission(
        fault: MlpOutputContributionOmissionFault,
    ) -> Self {
        Self::MlpOutputContributionOmission(fault)
    }

    /// Wraps one self-only attention-mask fault.
    #[must_use]
    pub const fn attention_self_only_mask(fault: AttentionSelfOnlyMaskFault) -> Self {
        Self::AttentionSelfOnlyMask(fault)
    }

    /// Returns the stable canonical fault kind.
    #[must_use]
    pub const fn kind(self) -> SemanticFaultKind {
        match self {
            Self::RopePosition(_) => SemanticFaultKind::RopePosition,
            Self::WeightTransposition(_) => SemanticFaultKind::WeightTransposition,
            Self::KvKeyPositionAdvance(_) => SemanticFaultKind::KvKeyPositionAdvance,
            Self::MlpOutputContributionOmission(_) => {
                SemanticFaultKind::MlpOutputContributionOmission
            }
            Self::AttentionSelfOnlyMask(_) => SemanticFaultKind::AttentionSelfOnlyMask,
        }
    }

    /// Returns the targeted zero-based decoder layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        match self {
            Self::RopePosition(fault) => fault.layer(),
            Self::WeightTransposition(fault) => fault.layer(),
            Self::KvKeyPositionAdvance(fault) => fault.layer(),
            Self::MlpOutputContributionOmission(fault) => fault.layer(),
            Self::AttentionSelfOnlyMask(fault) => fault.layer(),
        }
    }

    /// Returns the original evaluated position targeted by the fault.
    #[must_use]
    pub const fn position(self) -> u32 {
        match self {
            Self::RopePosition(fault) => fault.position(),
            Self::WeightTransposition(fault) => fault.position(),
            Self::KvKeyPositionAdvance(fault) => fault.position(),
            Self::MlpOutputContributionOmission(fault) => fault.position(),
            Self::AttentionSelfOnlyMask(fault) => fault.position(),
        }
    }

    /// Returns the earliest observation boundary this fault can affect.
    #[must_use]
    pub const fn earliest_observable(self) -> EarliestObservable {
        match self {
            Self::RopePosition(fault) => {
                EarliestObservable::attention_query_post_rope(fault.layer(), fault.position())
            }
            Self::WeightTransposition(fault) => {
                EarliestObservable::attention_query_post_rope(fault.layer(), fault.position())
            }
            Self::KvKeyPositionAdvance(fault) => {
                EarliestObservable::attention_key_post_rope(fault.layer(), fault.position())
            }
            Self::MlpOutputContributionOmission(fault) => {
                EarliestObservable::block_resid_out(fault.layer(), fault.position())
            }
            Self::AttentionSelfOnlyMask(fault) => {
                EarliestObservable::attention_probabilities(fault.layer(), fault.position())
            }
        }
    }
}

impl From<RopePositionFault> for SemanticFault {
    fn from(fault: RopePositionFault) -> Self {
        Self::rope_position(fault)
    }
}

impl From<WeightTranspositionFault> for SemanticFault {
    fn from(fault: WeightTranspositionFault) -> Self {
        Self::weight_transposition(fault)
    }
}

impl From<KvKeyPositionAdvanceFault> for SemanticFault {
    fn from(fault: KvKeyPositionAdvanceFault) -> Self {
        Self::kv_key_position_advance(fault)
    }
}

impl From<MlpOutputContributionOmissionFault> for SemanticFault {
    fn from(fault: MlpOutputContributionOmissionFault) -> Self {
        Self::mlp_output_contribution_omission(fault)
    }
}

impl From<AttentionSelfOnlyMaskFault> for SemanticFault {
    fn from(fault: AttentionSelfOnlyMaskFault) -> Self {
        Self::attention_self_only_mask(fault)
    }
}

/// The closed canonical kind names for [`SemanticFault`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SemanticFaultKind {
    /// `RoPE` position fault.
    RopePosition,
    /// Weight-transposition fault.
    WeightTransposition,
    /// Key-only position-advance fault.
    KvKeyPositionAdvance,
    /// MLP output-contribution omission fault.
    MlpOutputContributionOmission,
    /// Self-only attention eligibility-mask fault.
    AttentionSelfOnlyMask,
}

impl SemanticFaultKind {
    /// Returns the stable canonical string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RopePosition => "rope_position",
            Self::WeightTransposition => "weight_transposition",
            Self::KvKeyPositionAdvance => "kv_key_position_advance",
            Self::MlpOutputContributionOmission => "mlp_output_contribution_omission",
            Self::AttentionSelfOnlyMask => "attention_self_only_mask",
        }
    }
}

/// The closed clean control bound by a v0 ground-truth instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CleanControl {
    /// Reuse the exact fixture without applying a fault.
    SameFixtureWithoutFault,
}

impl CleanControl {
    /// Returns the stable canonical value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        "same_fixture_without_fault"
    }
}

/// The closed kind of earliest observable affected point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EarliestObservableKind {
    /// The query tensor immediately after `RoPE` at the selected layer.
    AttentionQueryPostRope,
    /// The key tensor immediately after `RoPE` at the selected layer.
    AttentionKeyPostRope,
    /// The selected query's attention probabilities after eligibility.
    AttentionProbabilities,
    /// The complete block residual after the MLP contribution boundary.
    BlockResidOut,
}

impl EarliestObservableKind {
    /// Returns the stable canonical value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AttentionQueryPostRope => "attention_query_post_rope",
            Self::AttentionKeyPostRope => "attention_key_post_rope",
            Self::AttentionProbabilities => "attention_probabilities",
            Self::BlockResidOut => "block_resid_out",
        }
    }
}

/// The earliest possible observation for a v0 fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EarliestObservable {
    kind: EarliestObservableKind,
    layer: u32,
    position: u32,
}

impl EarliestObservable {
    /// Creates a query-post-`RoPE` observation coordinate.
    #[must_use]
    pub const fn attention_query_post_rope(layer: u32, position: u32) -> Self {
        Self {
            kind: EarliestObservableKind::AttentionQueryPostRope,
            layer,
            position,
        }
    }

    /// Creates a key-post-`RoPE` observation coordinate.
    #[must_use]
    pub const fn attention_key_post_rope(layer: u32, position: u32) -> Self {
        Self {
            kind: EarliestObservableKind::AttentionKeyPostRope,
            layer,
            position,
        }
    }

    /// Creates an attention-probability observation coordinate.
    #[must_use]
    pub const fn attention_probabilities(layer: u32, position: u32) -> Self {
        Self {
            kind: EarliestObservableKind::AttentionProbabilities,
            layer,
            position,
        }
    }

    /// Creates a complete block-residual observation coordinate.
    #[must_use]
    pub const fn block_resid_out(layer: u32, position: u32) -> Self {
        Self {
            kind: EarliestObservableKind::BlockResidOut,
            layer,
            position,
        }
    }

    /// Returns the closed observation kind.
    #[must_use]
    pub const fn kind(self) -> EarliestObservableKind {
        self.kind
    }

    /// Returns the observation's zero-based layer.
    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    /// Returns the observation's original evaluated position.
    #[must_use]
    pub const fn position(self) -> u32 {
        self.position
    }
}

/// One closed visibility expectation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VisibilityExpectation {
    /// The mathematical reference exposes the declared observation boundary.
    ///
    /// This does not assert that clean and faulted bits differ.
    ObservationAvailable,
    /// No candidate visibility claim has been established.
    NotEstablished,
}

impl VisibilityExpectation {
    /// Returns the stable canonical value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ObservationAvailable => "observation_available",
            Self::NotEstablished => "not_established",
        }
    }
}

/// Explicit visibility expectations for the three v0 execution surfaces.
///
/// The accepted v0 combination is fixed: mathematical reference
/// `observation_available`,
/// stock candidate `not_established`, and instrumented candidate
/// `not_established`.  Candidate visibility is never inferred from a
/// mathematical reference result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VisibilityExpectations {
    mathematical_reference: VisibilityExpectation,
    stock_candidate: VisibilityExpectation,
    instrumented_candidate: VisibilityExpectation,
}

impl VisibilityExpectations {
    /// Returns the only visibility combination accepted by ground-truth v0.
    #[must_use]
    pub const fn v0() -> Self {
        Self {
            mathematical_reference: VisibilityExpectation::ObservationAvailable,
            stock_candidate: VisibilityExpectation::NotEstablished,
            instrumented_candidate: VisibilityExpectation::NotEstablished,
        }
    }

    /// Returns the mathematical-reference expectation.
    #[must_use]
    pub const fn mathematical_reference(self) -> VisibilityExpectation {
        self.mathematical_reference
    }

    /// Returns the stock-candidate expectation.
    #[must_use]
    pub const fn stock_candidate(self) -> VisibilityExpectation {
        self.stock_candidate
    }

    /// Returns the instrumented-candidate expectation.
    #[must_use]
    pub const fn instrumented_candidate(self) -> VisibilityExpectation {
        self.instrumented_candidate
    }
}

/// A bounded descriptive denominator classification for one fault instance.
///
/// These values describe whether an instance is eligible for a future
/// denominator. They are not a detection verdict, comparison policy, or
/// candidate conformance result. An eligible instance records its actual first
/// bit-differing reference observation; an equivalent instance has none, and a
/// non-triggered target never reached its injection path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InstanceClassification {
    /// The fault was injected and the clean/faulted reference runs differ.
    Eligible {
        /// The actual first observation whose structure or value bits differ.
        first_difference: EarliestObservable,
    },
    /// The injection executed, but clean and faulted reference runs were
    /// bit-equivalent.
    Equivalent {
        /// Bounded descriptive reason for excluding the instance.
        reason: ClassificationReason,
    },
    /// The injection condition or path was not reached.
    NonTriggered {
        /// Bounded descriptive reason for excluding the instance.
        reason: ClassificationReason,
    },
}

/// A validated printable-ASCII reason for excluding one instance from a
/// future denominator.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClassificationReason(String);

impl ClassificationReason {
    /// Parses one bounded printable-ASCII reason.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::Invalid`] when `reason` is empty, longer
    /// than 256 bytes, non-ASCII, or contains a non-printable character.
    pub fn parse(reason: impl Into<String>) -> Result<Self, GroundTruthError> {
        Ok(Self(validate_reason(reason.into())?))
    }

    /// Returns the validated reason text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl InstanceClassification {
    /// Creates the descriptive eligible classification for an injected fault
    /// whose reference boundary differs from its clean control.
    #[must_use]
    pub const fn eligible(first_difference: EarliestObservable) -> Self {
        Self::Eligible { first_difference }
    }

    /// Creates an equivalent classification with a bounded reason.
    ///
    /// Use this only when the injection executed but clean and faulted
    /// reference runs were bit-equivalent.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::Invalid`] when `reason` is empty, longer
    /// than 256 bytes, non-ASCII, or contains a non-printable character.
    pub fn equivalent(reason: impl Into<String>) -> Result<Self, GroundTruthError> {
        Ok(Self::Equivalent {
            reason: ClassificationReason::parse(reason)?,
        })
    }

    /// Creates a non-triggered classification with a bounded reason.
    ///
    /// Use this only when the injection condition or path was not reached.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::Invalid`] when `reason` is empty, longer
    /// than 256 bytes, non-ASCII, or contains a non-printable character.
    pub fn non_triggered(reason: impl Into<String>) -> Result<Self, GroundTruthError> {
        Ok(Self::NonTriggered {
            reason: ClassificationReason::parse(reason)?,
        })
    }

    /// Returns the classification's stable kind name.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Eligible { .. } => "eligible",
            Self::Equivalent { .. } => "equivalent",
            Self::NonTriggered { .. } => "non_triggered",
        }
    }

    /// Returns the bounded reason, if this is an excluded classification.
    #[must_use]
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Eligible { .. } => None,
            Self::Equivalent { reason } | Self::NonTriggered { reason } => Some(reason.as_str()),
        }
    }

    /// Reports whether this instance is classified as injected with a changed
    /// reference boundary.
    ///
    /// This is descriptive metadata only.  It does not issue a verdict or
    /// select a comparison policy.
    #[must_use]
    pub const fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }

    /// Returns the actual first differing reference observation, if eligible.
    #[must_use]
    pub const fn first_difference(&self) -> Option<EarliestObservable> {
        match self {
            Self::Eligible { first_difference } => Some(*first_difference),
            Self::Equivalent { .. } | Self::NonTriggered { .. } => None,
        }
    }
}

/// One canonical mathematical reference fault-ground-truth artifact.
///
/// The fields are private and every constructor/parser validates the closed
/// v0 contract. Campaign and corpus identity are modeled by the separate
/// aggregate manifest; candidate results, thresholds, verdicts, and policies
/// remain intentionally absent. A parsed identity is still a claim: a higher
/// layer must cross-check it against base-fixture provenance/profile data and
/// replay the seed and RNG to reproduce the retained choice-sequence digest
/// before treating the binding as established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundTruthSpec {
    generation: GenerationIdentity,
    rng: RngIdentity,
    seed: u64,
    choice_sequence_digest: BlobDigest,
    base_fixture_id: FixtureId,
    clean_control: CleanControl,
    fault: SemanticFault,
    earliest_observable: EarliestObservable,
    visibility: VisibilityExpectations,
    classification: InstanceClassification,
}

impl GroundTruthSpec {
    /// Creates a v0 ground-truth artifact from the exact retained choice
    /// sequence.  The sequence is digested immediately and is not retained.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::Invalid`] for a non-seeded generation
    /// identity, a nonzero generator version, a zero `RoPE`/key-position
    /// offset, an impossible eligible first-difference coordinate, or an
    /// invalid classification reason.
    pub fn new<F>(
        generation: GenerationIdentity,
        seed: u64,
        choices: &[u64],
        base_fixture_id: FixtureId,
        fault: F,
        classification: InstanceClassification,
    ) -> Result<Self, GroundTruthError>
    where
        F: Into<SemanticFault>,
    {
        Self::new_with_digest(
            generation,
            seed,
            choice_sequence_digest(choices)?,
            base_fixture_id,
            fault.into(),
            classification,
        )
    }

    fn new_with_digest(
        generation: GenerationIdentity,
        seed: u64,
        choice_sequence_digest: BlobDigest,
        base_fixture_id: FixtureId,
        fault: SemanticFault,
        classification: InstanceClassification,
    ) -> Result<Self, GroundTruthError> {
        let value = Self {
            generation,
            rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
            seed,
            choice_sequence_digest,
            base_fixture_id,
            clean_control: CleanControl::SameFixtureWithoutFault,
            earliest_observable: fault.earliest_observable(),
            fault,
            visibility: VisibilityExpectations::v0(),
            classification,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the fixed schema name.
    #[must_use]
    pub const fn schema() -> &'static str {
        GROUND_TRUTH_SCHEMA
    }

    /// Returns the fixed schema version.
    #[must_use]
    pub const fn version() -> u32 {
        GROUND_TRUTH_VERSION
    }

    /// Parses one exact canonical v0 ground-truth document.
    ///
    /// Unknown, missing, null, duplicate, reordered, or noncanonical fields
    /// are rejected.  Semantic failures are also rejected after parsing.
    /// Parsing does not itself replay the fixture; higher layers must
    /// cross-check the claimed fixture provenance/profile and replay the
    /// retained seed, RNG, and exact choices.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::CanonicalJson`] for malformed or
    /// noncanonical bytes and [`GroundTruthError::Invalid`] for semantic
    /// violations.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, GroundTruthError> {
        canonical_json::verify(bytes)?;
        let raw: RawGroundTruthSpec = canonical_json::from_slice(bytes)?;
        Self::from_raw(raw)
    }

    /// Serializes this validated artifact as strict RFC 8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`GroundTruthError::Invalid`] if the artifact's invariants do
    /// not hold or [`GroundTruthError::CanonicalJson`] if canonicalization
    /// fails.
    pub fn canonical_json(&self) -> Result<Vec<u8>, GroundTruthError> {
        self.validate()?;
        canonical_json::to_vec(&self.to_raw()).map_err(GroundTruthError::from)
    }

    /// Returns the ordinary BLAKE3 digest of this exact canonical artifact.
    ///
    /// This is an artifact identity only; it is not a verdict, threshold, or
    /// comparison-policy identity.
    ///
    /// # Errors
    ///
    /// Returns an error if canonical serialization fails.
    pub fn canonical_digest(&self) -> Result<BlobDigest, GroundTruthError> {
        Ok(BlobDigest::digest(&self.canonical_json()?))
    }

    /// Returns the immutable generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }

    /// Returns the exact closed RNG identity.
    #[must_use]
    pub const fn rng(&self) -> RngIdentity {
        self.rng
    }

    /// Returns the full `u64` generation seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the choice-sequence digest.
    #[must_use]
    pub const fn choice_sequence_digest(&self) -> BlobDigest {
        self.choice_sequence_digest
    }

    /// Returns the bound base fixture identity.
    #[must_use]
    pub const fn base_fixture_id(&self) -> FixtureId {
        self.base_fixture_id
    }

    /// Returns the fixed clean-control identity.
    #[must_use]
    pub const fn clean_control(&self) -> CleanControl {
        self.clean_control
    }

    /// Returns the closed semantic fault.
    #[must_use]
    pub const fn fault(&self) -> SemanticFault {
        self.fault
    }

    /// Returns the earliest possible affected observation.
    #[must_use]
    pub const fn earliest_observable(&self) -> EarliestObservable {
        self.earliest_observable
    }

    /// Returns explicit mathematical/reference and candidate visibility.
    #[must_use]
    pub const fn visibility(&self) -> VisibilityExpectations {
        self.visibility
    }

    /// Returns the descriptive denominator classification.
    #[must_use]
    pub fn classification(&self) -> &InstanceClassification {
        &self.classification
    }

    fn from_raw(raw: RawGroundTruthSpec) -> Result<Self, GroundTruthError> {
        if raw.schema != GROUND_TRUTH_SCHEMA {
            return Err(invalid("schema must be inferspec.fault-ground-truth"));
        }
        if raw.version != GROUND_TRUTH_VERSION {
            return Err(invalid("version must be 0"));
        }
        let seed = parse_u64_decimal(&raw.seed, "seed")?;
        let value = Self {
            generation: raw.generation,
            rng: raw.rng.into_identity()?,
            seed,
            choice_sequence_digest: raw.choice_sequence_digest,
            base_fixture_id: raw.base_fixture_id,
            clean_control: raw.clean_control.into(),
            fault: raw.fault.into_semantic()?,
            earliest_observable: EarliestObservable {
                kind: raw.earliest_observable.kind.into(),
                layer: raw.earliest_observable.layer,
                position: raw.earliest_observable.position,
            },
            visibility: VisibilityExpectations {
                mathematical_reference: raw.visibility.mathematical_reference.into(),
                stock_candidate: raw.visibility.stock_candidate.into(),
                instrumented_candidate: raw.visibility.instrumented_candidate.into(),
            },
            classification: raw.classification.into_classification()?,
        };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawGroundTruthSpec {
        RawGroundTruthSpec {
            schema: GROUND_TRUTH_SCHEMA.to_owned(),
            version: GROUND_TRUTH_VERSION,
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            seed: self.seed.to_string(),
            choice_sequence_digest: self.choice_sequence_digest,
            base_fixture_id: self.base_fixture_id,
            clean_control: self.clean_control.into(),
            fault: RawSemanticFault::from_semantic(self.fault),
            earliest_observable: RawEarliestObservable {
                kind: self.earliest_observable.kind.into(),
                layer: self.earliest_observable.layer,
                position: self.earliest_observable.position,
            },
            visibility: RawVisibilityExpectations {
                mathematical_reference: self.visibility.mathematical_reference.into(),
                stock_candidate: self.visibility.stock_candidate.into(),
                instrumented_candidate: self.visibility.instrumented_candidate.into(),
            },
            classification: RawInstanceClassification::from_classification(&self.classification),
        }
    }

    fn validate(&self) -> Result<(), GroundTruthError> {
        if self.generation.kind != GeneratorKind::SeededChoiceSequence {
            return Err(invalid("generation.kind must be seeded_choice_sequence"));
        }
        if self.generation.version != GENERATOR_VERSION {
            return Err(invalid("generation.version must be 0"));
        }
        if self.rng != RngIdentity::CHA_CHA8_RNG_0_9_0 {
            return Err(invalid("rng must be rand_chacha::ChaCha8Rng crate 0.9.0"));
        }
        if self.clean_control != CleanControl::SameFixtureWithoutFault {
            return Err(invalid("clean_control must be same_fixture_without_fault"));
        }
        match self.fault {
            SemanticFault::RopePosition(fault) if fault.offset() == 0 => {
                return Err(invalid("fault.offset must be nonzero"));
            }
            SemanticFault::KvKeyPositionAdvance(fault) if fault.offset() == 0 => {
                return Err(invalid("fault.offset must be nonzero"));
            }
            _ => {}
        }
        if self.earliest_observable != self.fault.earliest_observable() {
            return Err(invalid(
                "earliest_observable must equal the fault's earliest possible boundary",
            ));
        }
        if self.visibility != VisibilityExpectations::v0() {
            return Err(invalid(
                "visibility must be mathematical_reference observation_available and both candidates not_established",
            ));
        }
        validate_classification(self.fault, &self.classification)
    }
}

/// Raw strict representation used only at the canonical JSON boundary.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroundTruthSpec {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    seed: String,
    choice_sequence_digest: BlobDigest,
    base_fixture_id: FixtureId,
    clean_control: RawCleanControl,
    fault: RawSemanticFault,
    earliest_observable: RawEarliestObservable,
    visibility: RawVisibilityExpectations,
    classification: RawInstanceClassification,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRngIdentity {
    algorithm: String,
    crate_version: String,
}

impl RawRngIdentity {
    fn from_identity(identity: RngIdentity) -> Self {
        Self {
            algorithm: identity.algorithm().to_owned(),
            crate_version: identity.crate_version().to_owned(),
        }
    }

    fn into_identity(self) -> Result<RngIdentity, GroundTruthError> {
        if self.algorithm == RngIdentity::CHA_CHA8_RNG_0_9_0.algorithm()
            && self.crate_version == RngIdentity::CHA_CHA8_RNG_0_9_0.crate_version()
        {
            Ok(RngIdentity::CHA_CHA8_RNG_0_9_0)
        } else {
            Err(invalid(
                "rng must identify rand_chacha::ChaCha8Rng crate 0.9.0",
            ))
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RawSemanticFault {
    RopePosition {
        layer: u32,
        position: u32,
        offset: String,
    },
    WeightTransposition {
        layer: u32,
        position: u32,
    },
    KvKeyPositionAdvance {
        layer: u32,
        position: u32,
        offset: String,
    },
    MlpOutputContributionOmission {
        layer: u32,
        position: u32,
    },
    AttentionSelfOnlyMask {
        layer: u32,
        position: u32,
    },
}

impl RawSemanticFault {
    fn into_semantic(self) -> Result<SemanticFault, GroundTruthError> {
        match self {
            Self::RopePosition {
                layer,
                position,
                offset,
            } => Ok(SemanticFault::RopePosition(RopePositionFault::new(
                layer,
                position,
                parse_i64_decimal(&offset, "fault.offset")?,
            ))),
            Self::WeightTransposition { layer, position } => Ok(
                SemanticFault::WeightTransposition(WeightTranspositionFault::new(layer, position)),
            ),
            Self::KvKeyPositionAdvance {
                layer,
                position,
                offset,
            } => Ok(SemanticFault::KvKeyPositionAdvance(
                KvKeyPositionAdvanceFault::new(
                    layer,
                    position,
                    parse_i64_decimal(&offset, "fault.offset")?,
                ),
            )),
            Self::MlpOutputContributionOmission { layer, position } => {
                Ok(SemanticFault::MlpOutputContributionOmission(
                    MlpOutputContributionOmissionFault::new(layer, position),
                ))
            }
            Self::AttentionSelfOnlyMask { layer, position } => {
                Ok(SemanticFault::AttentionSelfOnlyMask(
                    AttentionSelfOnlyMaskFault::new(layer, position),
                ))
            }
        }
    }

    fn from_semantic(value: SemanticFault) -> Self {
        match value {
            SemanticFault::RopePosition(fault) => Self::RopePosition {
                layer: fault.layer(),
                position: fault.position(),
                offset: fault.offset().to_string(),
            },
            SemanticFault::WeightTransposition(fault) => Self::WeightTransposition {
                layer: fault.layer(),
                position: fault.position(),
            },
            SemanticFault::KvKeyPositionAdvance(fault) => Self::KvKeyPositionAdvance {
                layer: fault.layer(),
                position: fault.position(),
                offset: fault.offset().to_string(),
            },
            SemanticFault::MlpOutputContributionOmission(fault) => {
                Self::MlpOutputContributionOmission {
                    layer: fault.layer(),
                    position: fault.position(),
                }
            }
            SemanticFault::AttentionSelfOnlyMask(fault) => Self::AttentionSelfOnlyMask {
                layer: fault.layer(),
                position: fault.position(),
            },
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawEarliestObservableKind {
    AttentionQueryPostRope,
    AttentionKeyPostRope,
    AttentionProbabilities,
    BlockResidOut,
}

impl From<RawEarliestObservableKind> for EarliestObservableKind {
    fn from(value: RawEarliestObservableKind) -> Self {
        match value {
            RawEarliestObservableKind::AttentionQueryPostRope => Self::AttentionQueryPostRope,
            RawEarliestObservableKind::AttentionKeyPostRope => Self::AttentionKeyPostRope,
            RawEarliestObservableKind::AttentionProbabilities => Self::AttentionProbabilities,
            RawEarliestObservableKind::BlockResidOut => Self::BlockResidOut,
        }
    }
}

impl From<EarliestObservableKind> for RawEarliestObservableKind {
    fn from(value: EarliestObservableKind) -> Self {
        match value {
            EarliestObservableKind::AttentionQueryPostRope => Self::AttentionQueryPostRope,
            EarliestObservableKind::AttentionKeyPostRope => Self::AttentionKeyPostRope,
            EarliestObservableKind::AttentionProbabilities => Self::AttentionProbabilities,
            EarliestObservableKind::BlockResidOut => Self::BlockResidOut,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEarliestObservable {
    kind: RawEarliestObservableKind,
    layer: u32,
    position: u32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawVisibilityExpectation {
    ObservationAvailable,
    NotEstablished,
}

impl From<RawVisibilityExpectation> for VisibilityExpectation {
    fn from(value: RawVisibilityExpectation) -> Self {
        match value {
            RawVisibilityExpectation::ObservationAvailable => Self::ObservationAvailable,
            RawVisibilityExpectation::NotEstablished => Self::NotEstablished,
        }
    }
}

impl From<VisibilityExpectation> for RawVisibilityExpectation {
    fn from(value: VisibilityExpectation) -> Self {
        match value {
            VisibilityExpectation::ObservationAvailable => Self::ObservationAvailable,
            VisibilityExpectation::NotEstablished => Self::NotEstablished,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawVisibilityExpectations {
    mathematical_reference: RawVisibilityExpectation,
    stock_candidate: RawVisibilityExpectation,
    instrumented_candidate: RawVisibilityExpectation,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum RawInstanceClassification {
    Eligible {
        first_difference: RawEarliestObservable,
    },
    Equivalent {
        reason: String,
    },
    NonTriggered {
        reason: String,
    },
}

impl RawInstanceClassification {
    fn into_classification(self) -> Result<InstanceClassification, GroundTruthError> {
        match self {
            Self::Eligible { first_difference } => {
                Ok(InstanceClassification::eligible(EarliestObservable {
                    kind: first_difference.kind.into(),
                    layer: first_difference.layer,
                    position: first_difference.position,
                }))
            }
            Self::Equivalent { reason } => InstanceClassification::equivalent(reason),
            Self::NonTriggered { reason } => InstanceClassification::non_triggered(reason),
        }
    }

    fn from_classification(value: &InstanceClassification) -> Self {
        match value {
            InstanceClassification::Eligible { first_difference } => Self::Eligible {
                first_difference: RawEarliestObservable {
                    kind: first_difference.kind().into(),
                    layer: first_difference.layer(),
                    position: first_difference.position(),
                },
            },
            InstanceClassification::Equivalent { reason } => Self::Equivalent {
                reason: reason.as_str().to_owned(),
            },
            InstanceClassification::NonTriggered { reason } => Self::NonTriggered {
                reason: reason.as_str().to_owned(),
            },
        }
    }
}

impl From<CleanControl> for RawCleanControl {
    fn from(value: CleanControl) -> Self {
        match value {
            CleanControl::SameFixtureWithoutFault => Self::SameFixtureWithoutFault,
        }
    }
}

/// Parse-only raw clean-control helper to keep the public type private-fielded.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RawCleanControl {
    SameFixtureWithoutFault,
}

impl From<RawCleanControl> for CleanControl {
    fn from(value: RawCleanControl) -> Self {
        match value {
            RawCleanControl::SameFixtureWithoutFault => Self::SameFixtureWithoutFault,
        }
    }
}

fn validate_classification(
    fault: SemanticFault,
    value: &InstanceClassification,
) -> Result<(), GroundTruthError> {
    match value {
        InstanceClassification::Eligible { first_difference } => {
            if first_difference.layer() != fault.layer()
                || first_difference.position() != fault.position()
            {
                return Err(invalid(
                    "classification first_difference coordinates must equal fault coordinates",
                ));
            }
            let kind_is_valid = match fault {
                SemanticFault::RopePosition(_) => matches!(
                    first_difference.kind(),
                    EarliestObservableKind::AttentionQueryPostRope
                        | EarliestObservableKind::AttentionKeyPostRope
                ),
                SemanticFault::WeightTransposition(_) => {
                    first_difference.kind() == EarliestObservableKind::AttentionQueryPostRope
                }
                SemanticFault::KvKeyPositionAdvance(_) => {
                    first_difference.kind() == EarliestObservableKind::AttentionKeyPostRope
                }
                SemanticFault::MlpOutputContributionOmission(_) => {
                    first_difference.kind() == EarliestObservableKind::BlockResidOut
                }
                SemanticFault::AttentionSelfOnlyMask(_) => {
                    first_difference.kind() == EarliestObservableKind::AttentionProbabilities
                }
            };
            if !kind_is_valid {
                return Err(invalid(
                    "classification first_difference kind is invalid for fault",
                ));
            }
            Ok(())
        }
        InstanceClassification::Equivalent { reason }
        | InstanceClassification::NonTriggered { reason } => {
            validate_reason(reason.as_str().to_owned()).map(|_| ())
        }
    }
}

fn validate_reason(reason: String) -> Result<String, GroundTruthError> {
    if reason.is_empty() {
        return Err(invalid("classification reason must not be empty"));
    }
    if reason.len() > MAX_REASON_BYTES {
        return Err(invalid("classification reason must be at most 256 bytes"));
    }
    if !reason.bytes().all(|byte| (0x20..=0x7e).contains(&byte)) {
        return Err(invalid(
            "classification reason must contain printable ASCII only",
        ));
    }
    Ok(reason)
}

fn parse_u64_decimal(value: &str, field: &str) -> Result<u64, GroundTruthError> {
    if value.is_empty()
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(invalid(format!(
            "{field} must be a canonical unsigned decimal string"
        )));
    }
    value
        .parse::<u64>()
        .map_err(|_| invalid(format!("{field} is outside the u64 range")))
}

fn parse_i64_decimal(value: &str, field: &str) -> Result<i64, GroundTruthError> {
    let (negative, digits) = value
        .strip_prefix('-')
        .map_or((false, value), |digits| (true, digits));
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || (!negative && value.starts_with('+'))
    {
        return Err(invalid(format!(
            "{field} must be a canonical signed decimal string"
        )));
    }
    if !negative {
        return digits
            .parse::<i64>()
            .map_err(|_| invalid(format!("{field} is outside the i64 range")));
    }

    let magnitude = digits
        .parse::<u64>()
        .map_err(|_| invalid(format!("{field} is outside the i64 range")))?;
    if magnitude > (i64::MAX as u64) + 1 {
        return Err(invalid(format!("{field} is outside the i64 range")));
    }
    if magnitude == (i64::MAX as u64) + 1 {
        Ok(i64::MIN)
    } else {
        let magnitude = i64::try_from(magnitude)
            .map_err(|_| invalid(format!("{field} is outside the i64 range")))?;
        Ok(-magnitude)
    }
}

fn invalid(reason: impl Into<String>) -> GroundTruthError {
    GroundTruthError::Invalid(reason.into())
}

impl fmt::Display for CleanControl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
