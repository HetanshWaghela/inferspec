//! Versioned domain schemas and content identities for `InferSpec`.

pub mod canonical_json;
pub mod execution_provenance;
mod identity;
mod model;
mod spec_version;

pub use execution_provenance::{
    AdvisoryKey, AdvisoryMetadata, AdvisoryValue, AffinityEnforcement, AffinityPolicy,
    AttentionPath, AttentionRequirement, Backend, BatchUbatch, BuildFlagsPolicy,
    ClosureRequirement, DecodingPolicy, DispatchPolicy, ExecutionProvenance,
    ExecutionProvenanceError, ExecutionRequirements, FallbackPolicy, FastMathPolicy,
    FloatingPointRequirement, FmaContractionPolicy, GemmPolicy, GenerationIdentity, GeneratorKind,
    GraphPolicy, KvCachePolicy, NativeBuildRequirement, NativeToolKind, PinSpecificBasis, Platform,
    QuantizationPolicy, RequiredPin, RequiredPinKey, ReviewedProfileId, RuntimeCapability,
    RuntimeDispatchRequirement, RustIsaPolicy, RustIsaRequirement, SamplingRequirement, TiePolicy,
    ToolFamily, ToolIdentity, UnavailableReason,
};
pub use identity::{BlobDigest, FixtureId, IdParseError, ProfileId, RunId};
pub use model::{
    CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioKind, ScenarioSpec, TensorSpec,
    ValidationCode, ValidationError, ValidationErrors,
};
pub use spec_version::SPEC_VERSION;
