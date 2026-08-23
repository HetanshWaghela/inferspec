//! Versioned domain schemas and content identities for `InferSpec`.

pub mod canonical_json;
pub mod execution_provenance;
pub mod fault_ground_truth;
pub mod fault_ground_truth_campaign;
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
pub use fault_ground_truth::{
    AttentionSelfOnlyMaskFault, CHOICE_SEQUENCE_DIGEST_DOMAIN, ClassificationReason, CleanControl,
    EarliestObservable, EarliestObservableKind, GroundTruthError, GroundTruthSpec,
    InstanceClassification, KvKeyPositionAdvanceFault, MlpOutputContributionOmissionFault,
    RngIdentity, RopePositionFault, SemanticFault, SemanticFaultKind, VisibilityExpectation,
    VisibilityExpectations, WeightTranspositionFault, choice_sequence_digest,
};
pub use fault_ground_truth_campaign::{
    GroundTruthCampaignEntry, GroundTruthCampaignError, GroundTruthCampaignInstance,
    GroundTruthCampaignSpec,
};
pub use identity::{BlobDigest, FixtureId, IdParseError, ProfileId, RunId};
pub use model::{
    CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioKind, ScenarioSpec, TensorSpec,
    ValidationCode, ValidationError, ValidationErrors,
};
pub use spec_version::SPEC_VERSION;
