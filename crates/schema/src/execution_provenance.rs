//! Strict v0 execution-requirement provenance for fixture bundles.
//!
//! This module models only the immutable, portable requirement plane.  It is
//! intentionally unable to describe a local executable, loader result, path,
//! command, URL, credential, or ambient environment.  Those facts belong to a
//! fresh local attestation outside a fixture bundle.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::BlobDigest;
use crate::canonical_json::{self, CanonicalJsonError};

const EXECUTION_PROVENANCE_SCHEMA: &str = "inferspec.execution-provenance";
const EXECUTION_PROVENANCE_VERSION: u32 = 0;
const MAX_IDENTIFIER_BYTES: usize = 64;

/// Failure while parsing or producing execution provenance.
#[derive(Debug, Error)]
pub enum ExecutionProvenanceError {
    /// The supplied JSON was not strict canonical JSON or did not match the
    /// closed v0 representation.
    #[error("invalid execution provenance JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// A semantically invalid closed value was supplied.
    #[error("invalid execution provenance: {0}")]
    Invalid(String),
}

/// A bounded, source-controlled reviewed-profile identifier.
///
/// It is an identifier only.  In particular, it is not a pathname, URL,
/// command, executable name, or authority to execute anything.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ReviewedProfileId(String);

impl ReviewedProfileId {
    /// Parses one bounded reviewed-profile identifier.
    ///
    /// # Errors
    ///
    /// Returns an error unless `value` is a 1--64 byte ASCII identifier whose
    /// first character is alphanumeric and whose remaining characters are
    /// alphanumeric, `.`, `_`, or `-`.
    pub fn parse(value: impl Into<String>) -> Result<Self, ExecutionProvenanceError> {
        let value = value.into();
        if !is_identifier(&value) {
            return Err(ExecutionProvenanceError::Invalid(
                "reviewed_profile must be a bounded identifier".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    /// Returns the bounded identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for ReviewedProfileId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(value).map_err(serde::de::Error::custom)
    }
}

/// A stable key naming one required execution-context group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RequiredPinKey {
    /// Batch and micro-batch shape.
    BatchUbatch,
    /// Prefill/decode thread counts and affinity policy.
    ThreadsAffinity,
    /// Rust host/target/compiler and ISA policy.
    RustIsa,
    /// Native build input and backend policy.
    NativeBuild,
    /// Runtime capability and dispatch policy.
    RuntimeDispatch,
    /// FMA contraction and fast-math policy.
    FloatingPoint,
    /// Attention-path policy.
    Attention,
    /// Greedy/tie or seeded sampling policy.
    Sampling,
}

impl RequiredPinKey {
    /// Returns the stable canonical field name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BatchUbatch => "batch_ubatch",
            Self::ThreadsAffinity => "threads_affinity",
            Self::RustIsa => "rust_isa",
            Self::NativeBuild => "native_build",
            Self::RuntimeDispatch => "runtime_dispatch",
            Self::FloatingPoint => "floating_point",
            Self::Attention => "attention",
            Self::Sampling => "sampling",
        }
    }
}

/// A required pin's closed availability state.
///
/// `Unavailable` deliberately does not match another `Unavailable`; callers
/// must treat it as a typed no-verdict rather than an equivalence relation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum RequiredPin<T> {
    /// The requirement is explicitly recorded.
    Recorded {
        /// The recorded requirement value.
        value: T,
    },
    /// The pin cannot apply for its exact, closed reason.
    NotApplicable {
        /// The pin-specific reason that it cannot apply.
        basis: PinSpecificBasis,
    },
    /// The required fact could not be established.
    Unavailable {
        /// The closed reason that the fact is unavailable.
        reason: UnavailableReason,
    },
}

impl<T: PartialEq> RequiredPin<T> {
    /// Tests the contract's equivalence relation for two pin states.
    ///
    /// Recorded values and not-applicable bases must match exactly.  Every
    /// comparison involving `Unavailable`, including unavailable/unavailable,
    /// returns `false`.
    #[must_use]
    pub fn matches_observation(&self, observed: &Self) -> bool {
        match (self, observed) {
            (Self::Recorded { value: expected }, Self::Recorded { value: actual }) => {
                expected == actual
            }
            (Self::NotApplicable { basis: expected }, Self::NotApplicable { basis: actual }) => {
                expected == actual
            }
            _ => false,
        }
    }
}

/// A closed basis for a pin-specific not-applicable state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinSpecificBasis {
    /// The fixture has no batching operation.
    NoBatching,
    /// The evaluator has no independently configurable thread phase.
    NoConfigurableThreads,
    /// The reviewed implementation has no Rust component.
    NoRustComponent,
    /// The reviewed implementation has no native component.
    NoNativeComponent,
    /// The reviewed implementation has no runtime dispatch component.
    NoRuntimeDispatch,
    /// The computation is integer-only.
    IntegerOnlyCompute,
    /// The profile executes no attention operation.
    NoAttention,
    /// Greedy decoding has no sampling RNG.
    GreedyNoSampling,
}

/// A closed reason why a required fact is unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableReason {
    /// No accepted audit has established the fact.
    NotAudited,
    /// The reviewed platform cannot expose the fact.
    UnsupportedPlatform,
    /// A reviewed tool needed to establish the fact is unavailable.
    ToolUnavailable,
    /// The fact is not observable through the reviewed mechanism.
    NotObservable,
    /// A required native/runtime/loader closure cannot be resolved.
    ClosureUnresolved,
    /// The policy has not yet been accepted.
    PolicyUnavailable,
}

/// Immutable identity of the fixture generator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationIdentity {
    /// The closed generator family.
    pub kind: GeneratorKind,
    /// The generator format revision.
    pub version: u32,
    /// Digest of the reviewed generator source/configuration identity.
    pub identity: BlobDigest,
}

/// The closed set of v0 generator families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneratorKind {
    /// A deterministic hand-authored fixture input.
    HandAuthored,
    /// Validity-by-construction seeded choice generation.
    SeededChoiceSequence,
}

/// The complete required execution-context contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionRequirements {
    /// Batch and micro-batch shape requirement.
    pub batch_ubatch: RequiredPin<BatchUbatch>,
    /// Thread counts and affinity requirement.
    pub threads_affinity: RequiredPin<ThreadsAffinity>,
    /// Rust host/target/compiler/ISA requirement.
    pub rust_isa: RequiredPin<RustIsaRequirement>,
    /// Native source/recipe/tool/backend requirement.
    pub native_build: RequiredPin<NativeBuildRequirement>,
    /// Runtime capability/backend/dispatch requirement.
    pub runtime_dispatch: RequiredPin<RuntimeDispatchRequirement>,
    /// FMA contraction and fast-math requirement.
    pub floating_point: RequiredPin<FloatingPointRequirement>,
    /// Attention-path requirement.
    pub attention: RequiredPin<AttentionRequirement>,
    /// Greedy/tie or seeded-sampling requirement.
    pub sampling: RequiredPin<SamplingRequirement>,
}

impl ExecutionRequirements {
    /// Canonically serializes this required-only contract.
    ///
    /// # Errors
    ///
    /// Returns an error if a state is not pin-specific or a recorded value is
    /// outside the v0 semantic bounds.
    pub fn canonical_json(&self) -> Result<Vec<u8>, ExecutionProvenanceError> {
        self.validate()?;
        canonical_json::to_vec(self).map_err(ExecutionProvenanceError::from)
    }

    /// Returns the ordinary BLAKE3 digest of the canonical required-only
    /// contract.  Generator identity, reviewed profile, and advisory data are
    /// deliberately excluded.
    ///
    /// # Errors
    ///
    /// Returns an error if this contract is semantically invalid.
    pub fn digest(&self) -> Result<BlobDigest, ExecutionProvenanceError> {
        Ok(BlobDigest::digest(&self.canonical_json()?))
    }

    fn validate(&self) -> Result<(), ExecutionProvenanceError> {
        validate_pin(
            RequiredPinKey::BatchUbatch,
            &self.batch_ubatch,
            validate_batch_ubatch,
        )?;
        validate_pin(
            RequiredPinKey::ThreadsAffinity,
            &self.threads_affinity,
            validate_threads_affinity,
        )?;
        validate_pin(RequiredPinKey::RustIsa, &self.rust_isa, validate_rust_isa)?;
        validate_pin(
            RequiredPinKey::NativeBuild,
            &self.native_build,
            validate_native_build,
        )?;
        validate_pin(
            RequiredPinKey::RuntimeDispatch,
            &self.runtime_dispatch,
            validate_runtime_dispatch,
        )?;
        validate_pin(
            RequiredPinKey::FloatingPoint,
            &self.floating_point,
            validate_floating_point,
        )?;
        validate_pin(RequiredPinKey::Attention, &self.attention, |_| Ok(()))?;
        validate_pin(RequiredPinKey::Sampling, &self.sampling, |_| Ok(()))?;
        Ok(())
    }
}

/// Recorded batch and micro-batch shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchUbatch {
    /// Number of independent batch elements.
    pub batch_size: u32,
    /// Number of elements in one micro-batch.
    pub ubatch_size: u32,
}

/// Recorded thread counts and affinity behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreadsAffinity {
    /// Exact prefill worker count.
    pub prefill_threads: u32,
    /// Exact decode worker count.
    pub decode_threads: u32,
    /// The required affinity policy.
    pub policy: AffinityPolicy,
    /// The mechanism that enforces the policy.
    pub enforcement: AffinityEnforcement,
}

/// Closed v0 affinity policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityPolicy {
    /// The launcher deliberately did not pin a CPU core.
    NotPinned,
}

/// Closed v0 affinity enforcement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityEnforcement {
    /// No core-binding operation was performed.
    None,
}

/// Recorded Rust compiler and ISA policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RustIsaRequirement {
    /// Closed host platform identity.
    pub host: Platform,
    /// Closed requested target platform identity.
    pub target: Platform,
    /// Compiler family and immutable identity.
    pub compiler: ToolIdentity,
    /// Requested Rust ISA policy.
    pub requested_isa: RustIsaPolicy,
    /// Effective Rust ISA policy.
    pub effective_isa: RustIsaPolicy,
}

/// Recorded native build inputs without a local executable or closure result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeBuildRequirement {
    /// Immutable reviewed source-tree identity.
    pub source_tree: BlobDigest,
    /// Immutable reviewed build-recipe identity.
    pub recipe: BlobDigest,
    /// Immutable lock/vendor/submodule inventory identity.
    pub input_inventory: BlobDigest,
    /// Compiler/linker/native-tool identities in canonical sorted key order.
    pub tools: BTreeMap<NativeToolKind, ToolIdentity>,
    /// Closed build-flags policy.
    pub flags: BuildFlagsPolicy,
    /// Closed backend selection.
    pub backend: Backend,
    /// A fresh local attestation must establish binary and closure facts.
    pub closure: ClosureRequirement,
}

/// Recorded runtime behavior required for a reviewed profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeDispatchRequirement {
    /// Closed runtime ISA/capability policy.
    pub capability: RuntimeCapability,
    /// Closed backend selection.
    pub backend: Backend,
    /// Closed dispatch behavior.
    pub dispatch: DispatchPolicy,
    /// Closed graph behavior.
    pub graph: GraphPolicy,
    /// Closed GEMM behavior.
    pub gemm: GemmPolicy,
    /// Closed KV-cache behavior.
    pub kv_cache: KvCachePolicy,
    /// Closed quantization behavior.
    pub quantization: QuantizationPolicy,
    /// Closed fallback behavior.
    pub fallback: FallbackPolicy,
}

/// Recorded FMA contraction and fast-math policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FloatingPointRequirement {
    /// FMA-contraction policy.
    pub fma_contraction: FmaContractionPolicy,
    /// Fast-math policy.
    pub fast_math: FastMathPolicy,
}

/// Recorded attention behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionRequirement {
    /// Configured attention-path policy.
    pub configured: AttentionPath,
    /// Effective attention-path policy.
    pub effective: AttentionPath,
}

/// Recorded greedy/tie or seeded sampling behavior.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingRequirement {
    /// Closed decoding policy.
    pub decoding: DecodingPolicy,
    /// Exact tie-break policy.
    pub tie_policy: TiePolicy,
}

/// Closed supported platform identities for v0 reviewed candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    /// Apple `AArch64` Darwin.
    Aarch64AppleDarwin,
}

/// A reviewed tool family and immutable tool identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolIdentity {
    /// Closed tool family.
    pub family: ToolFamily,
    /// Digest of the reviewed tool identity record.
    pub identity: BlobDigest,
}

/// Closed compiler/tool families used by v0 candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolFamily {
    /// Rust compiler.
    Rustc,
    /// Apple Clang C/C++ compiler.
    AppleClang,
    /// Apple linker.
    AppleLd,
}

/// Closed native tool role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeToolKind {
    /// C/C++ compiler.
    CCompiler,
    /// Linker.
    Linker,
}

/// Closed Rust ISA policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RustIsaPolicy {
    /// No target feature is requested or effective.
    Generic,
    /// The fixed Apple Candle target lane is generic plus `fp16`.
    GenericPlusFp16,
}

/// Closed native build-flags policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildFlagsPolicy {
    /// The reviewed recipe carries no extra native ISA flags.
    Generic,
    /// The reviewed Apple Candle recipe carries only the retained FP16 lane.
    AppleFp16TargetLane,
}

/// Closed backend choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// `InferSpec`'s scalar reference backend.
    ReferenceScalar,
    /// Candle CPU backend.
    CandleCpu,
    /// Candle Metal backend.
    CandleMetal,
}

/// Requirement for the fresh local binary/native/runtime/loader closure proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureRequirement {
    /// A future local attestation must prove the closure before admission.
    FreshLocalAttestationRequired,
}

/// Closed runtime capability policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeCapability {
    /// Scalar execution only.
    ScalarOnly,
    /// Apple `AArch64` FP16 capability is required.
    AppleAarch64Fp16,
}

/// Closed runtime dispatch policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchPolicy {
    /// No dynamic kernel dispatch is used.
    Static,
    /// Dispatch must be attested as a reviewed Candle CPU choice.
    CandleCpuAttested,
    /// Dispatch must be attested as a reviewed Candle Metal choice.
    CandleMetalAttested,
}

/// Closed graph policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphPolicy {
    /// Direct eager evaluation.
    Eager,
}

/// Closed GEMM policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmPolicy {
    /// Reference scalar matrix multiplication.
    ReferenceScalar,
    /// Candle's reviewed selected implementation, subject to attestation.
    CandleAttested,
}

/// Closed KV-cache policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCachePolicy {
    /// `InferSpec`'s v0 semantic cache.
    V0Semantic,
}

/// Closed quantization policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationPolicy {
    /// No quantization is permitted.
    None,
}

/// Closed fallback policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    /// No fallback is permitted.
    Forbidden,
}

/// Closed FMA-contraction policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FmaContractionPolicy {
    /// Contraction is disabled.
    Disabled,
    /// Contraction is enabled.
    Enabled,
}

/// Closed fast-math policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastMathPolicy {
    /// Fast-math is disabled.
    Disabled,
    /// Fast-math is enabled.
    Enabled,
}

/// Closed attention-path policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionPath {
    /// Standard attention path.
    Standard,
    /// Flash-attention path.
    Flash,
}

/// Closed decoding policies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecodingPolicy {
    /// Greedy decoding, with no sampling RNG.
    Greedy,
    /// Sampling with a portable bounded seed.
    Seeded {
        /// The exact portable seed.
        seed: u32,
    },
}

/// Closed deterministic tie policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiePolicy {
    /// Lowest token ID wins an exact tie.
    LowestTokenId,
}

/// Explicitly non-authoritative canonical descriptive metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdvisoryMetadata {
    /// Closed advisory labels.  They cannot select a profile or establish
    /// eligibility, and are excluded from the requirements digest.
    pub labels: BTreeMap<AdvisoryKey, AdvisoryValue>,
}

/// Closed advisory metadata keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdvisoryKey {
    /// A human-facing model family label.
    ModelFamily,
    /// A non-authoritative fixture purpose label.
    FixturePurpose,
    /// A non-authoritative campaign label.
    Campaign,
}

/// A bounded advisory value with no path, URL, command, or credential syntax.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AdvisoryValue(String);

impl AdvisoryValue {
    /// Parses one bounded advisory value.
    ///
    /// # Errors
    ///
    /// Returns an error unless `value` is a bounded identifier-like string.
    pub fn parse(value: impl Into<String>) -> Result<Self, ExecutionProvenanceError> {
        let value = value.into();
        if !is_identifier(&value) {
            return Err(ExecutionProvenanceError::Invalid(
                "advisory value must be a bounded identifier".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    /// Returns the advisory text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for AdvisoryValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Self::parse(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Strict immutable provenance carried by `provenance.canonical.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ExecutionProvenance {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    reviewed_profile: ReviewedProfileId,
    required: ExecutionRequirements,
    advisory: AdvisoryMetadata,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExecutionProvenance {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    reviewed_profile: ReviewedProfileId,
    required: ExecutionRequirements,
    advisory: AdvisoryMetadata,
}

impl ExecutionProvenance {
    /// Parses the exact canonical v0 execution-provenance document.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical, reordered, duplicate, unknown,
    /// missing, null, type-invalid, or semantically invalid data.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, ExecutionProvenanceError> {
        canonical_json::verify(bytes)?;
        let raw: RawExecutionProvenance = canonical_json::from_slice(bytes)?;
        let value = Self {
            schema: raw.schema,
            version: raw.version,
            generation: raw.generation,
            reviewed_profile: raw.reviewed_profile,
            required: raw.required,
            advisory: raw.advisory,
        };
        value.validate()?;
        Ok(value)
    }

    /// Serializes this document as strict canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if the document is semantically invalid.
    pub fn canonical_json(&self) -> Result<Vec<u8>, ExecutionProvenanceError> {
        self.validate()?;
        canonical_json::to_vec(self).map_err(ExecutionProvenanceError::from)
    }

    /// Returns the immutable generator identity.
    #[must_use]
    pub fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }

    /// Returns the bounded reviewed-profile identifier.
    #[must_use]
    pub fn reviewed_profile_id(&self) -> &ReviewedProfileId {
        &self.reviewed_profile
    }

    /// Returns the complete predeclared required contract.
    #[must_use]
    pub fn requirements(&self) -> &ExecutionRequirements {
        &self.required
    }

    /// Returns the canonical required-only contract digest.
    ///
    /// # Errors
    ///
    /// Returns an error if the document is semantically invalid.
    pub fn requirements_digest(&self) -> Result<BlobDigest, ExecutionProvenanceError> {
        self.required.digest()
    }

    /// Returns explicitly non-authoritative advisory metadata.
    #[must_use]
    pub fn advisory(&self) -> &AdvisoryMetadata {
        &self.advisory
    }

    fn validate(&self) -> Result<(), ExecutionProvenanceError> {
        if self.schema != EXECUTION_PROVENANCE_SCHEMA
            || self.version != EXECUTION_PROVENANCE_VERSION
        {
            return Err(ExecutionProvenanceError::Invalid(
                "unsupported execution-provenance schema or version".to_owned(),
            ));
        }
        self.required.validate()
    }
}

fn validate_pin<T>(
    key: RequiredPinKey,
    pin: &RequiredPin<T>,
    validate_recorded: impl Fn(&T) -> Result<(), ExecutionProvenanceError>,
) -> Result<(), ExecutionProvenanceError> {
    match pin {
        RequiredPin::Recorded { value } => validate_recorded(value),
        RequiredPin::NotApplicable { basis } if basis_allowed_for(key, *basis) => Ok(()),
        RequiredPin::NotApplicable { .. } => Err(ExecutionProvenanceError::Invalid(format!(
            "{} has a non-pin-specific not_applicable basis",
            key.as_str()
        ))),
        RequiredPin::Unavailable { .. } => Ok(()),
    }
}

fn basis_allowed_for(key: RequiredPinKey, basis: PinSpecificBasis) -> bool {
    matches!(
        (key, basis),
        (RequiredPinKey::BatchUbatch, PinSpecificBasis::NoBatching)
            | (
                RequiredPinKey::ThreadsAffinity,
                PinSpecificBasis::NoConfigurableThreads
            )
            | (RequiredPinKey::RustIsa, PinSpecificBasis::NoRustComponent)
            | (
                RequiredPinKey::NativeBuild,
                PinSpecificBasis::NoNativeComponent
            )
            | (
                RequiredPinKey::RuntimeDispatch,
                PinSpecificBasis::NoRuntimeDispatch
            )
            | (
                RequiredPinKey::FloatingPoint,
                PinSpecificBasis::IntegerOnlyCompute
            )
            | (RequiredPinKey::Attention, PinSpecificBasis::NoAttention)
            | (RequiredPinKey::Sampling, PinSpecificBasis::GreedyNoSampling)
    )
}

fn validate_batch_ubatch(value: &BatchUbatch) -> Result<(), ExecutionProvenanceError> {
    if value.batch_size == 0 || value.ubatch_size == 0 || value.ubatch_size > value.batch_size {
        return Err(ExecutionProvenanceError::Invalid(
            "batch_ubatch sizes must be nonzero and ubatch_size must not exceed batch_size"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_threads_affinity(value: &ThreadsAffinity) -> Result<(), ExecutionProvenanceError> {
    if value.prefill_threads == 0 || value.decode_threads == 0 {
        return Err(ExecutionProvenanceError::Invalid(
            "threads_affinity counts must be nonzero".to_owned(),
        ));
    }
    Ok(())
}

fn validate_rust_isa(value: &RustIsaRequirement) -> Result<(), ExecutionProvenanceError> {
    if matches!(value.requested_isa, RustIsaPolicy::GenericPlusFp16)
        && !matches!(value.effective_isa, RustIsaPolicy::GenericPlusFp16)
    {
        return Err(ExecutionProvenanceError::Invalid(
            "rust_isa generic_plus_fp16 must be effective when requested".to_owned(),
        ));
    }
    Ok(())
}

fn validate_native_build(value: &NativeBuildRequirement) -> Result<(), ExecutionProvenanceError> {
    if value.tools.is_empty() {
        return Err(ExecutionProvenanceError::Invalid(
            "native_build tools must not be empty".to_owned(),
        ));
    }
    Ok(())
}

fn validate_runtime_dispatch(
    value: &RuntimeDispatchRequirement,
) -> Result<(), ExecutionProvenanceError> {
    if matches!(value.backend, Backend::ReferenceScalar)
        && (!matches!(value.capability, RuntimeCapability::ScalarOnly)
            || !matches!(value.dispatch, DispatchPolicy::Static)
            || !matches!(value.gemm, GemmPolicy::ReferenceScalar))
    {
        return Err(ExecutionProvenanceError::Invalid(
            "reference_scalar runtime_dispatch must remain scalar and static".to_owned(),
        ));
    }
    Ok(())
}

fn validate_floating_point(
    value: &FloatingPointRequirement,
) -> Result<(), ExecutionProvenanceError> {
    if matches!(value.fast_math, FastMathPolicy::Enabled)
        && !matches!(value.fma_contraction, FmaContractionPolicy::Enabled)
    {
        return Err(ExecutionProvenanceError::Invalid(
            "fast_math enabled requires explicit fma_contraction enabled".to_owned(),
        ));
    }
    Ok(())
}

fn is_identifier(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_IDENTIFIER_BYTES
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

impl fmt::Display for ReviewedProfileId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}
