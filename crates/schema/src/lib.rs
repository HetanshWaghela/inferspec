//! Versioned domain schemas and content identities for `InferSpec`.

mod campaign_manifest;
pub mod canonical_json;
pub mod comparison_calibration;
pub mod execution_provenance;
pub mod fault_ground_truth;
pub mod fault_ground_truth_campaign;
mod identity;
mod model;
pub mod policy_bound_result;
mod replay_result;
mod spec_version;

pub use campaign_manifest::{
    AdapterBuildExecutionId, CAMPAIGN_GENERATOR_VERSION, CAMPAIGN_IDENTITY_DOMAIN,
    CAMPAIGN_MANIFEST_SCHEMA, CAMPAIGN_MANIFEST_VERSION, CampaignEntry, CampaignFullRangeU64,
    CampaignIdentifier, CampaignManifest, CampaignManifestError, CampaignManifestId,
    DenominatorRules, ExpectedGroundTruth, FROZEN_V0_COMPARISON_PROFILE_BYTES,
    FROZEN_V0_COMPARISON_PROFILE_ID, FaultAssignment, MAX_CAMPAIGN_ENTRIES,
    MAX_CAMPAIGN_IDENTIFIER_BYTES, MAX_PREDICATE_VERSION_BYTES, PredicateVersionTag,
    ResourcePolicy,
};
pub use comparison_calibration::{
    BuildIdentity, CANDLE_STOCK_ADAPTER_ID, CalibrationRosterV0, CalibrationRosterV0Slot,
    CalibrationRosterV0SlotKind, ComparisonCalibrationEntry, ComparisonCalibrationError,
    ComparisonCalibrationSpec, ComparisonComputePath, ComparisonComputePathInput,
    ComparisonIdentifier, ComparisonImplementationId, ComparisonMetrics, ComparisonSubject,
    ComparisonWorkload, ExactF64, ExclusionReason, FullRangeU64, IntendedArm, MAX_TOP_K,
    MarginMetric, NormMetric, PREREGISTERED_ROSTER_V0_SLOTS, PairRelation,
    PreregisteredCalibrationRosterV0, ROSTER_REPETITIONS, SCALAR_REFERENCE_ADAPTER_ID, SqnrMetric,
    TopKMetric, exact_vector_digest,
};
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
pub use identity::{
    BlobDigest, ComparisonCalibrationId, ComparisonComputePathId, ComparisonWorkloadId, FixtureId,
    IdParseError, ProfileId, RunId,
};
pub use model::{
    CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioKind, ScenarioSpec, TensorSpec,
    ValidationCode, ValidationError, ValidationErrors,
};
pub use policy_bound_result::{
    AcceptedPolicyId, ClearExactTieResult, ComparisonOutcome, ComparisonPreparation,
    ComparisonRegime, ComparisonResult, ComparisonResultBinding, ComparisonResultError,
    ExactTieCleared, ExactTieSide, ExcludedExactTie, NearTieDispositioned, NumericalDispositioned,
    RegimeDeclared, StableRepeatability, UnavailableComparisonPolicy,
};
pub use replay_result::{
    FixtureAdmissionCategory, RepeatabilityContext, ReplayNoVerdict, ReplayNormalizeCategory,
    ReplayOutcome, ReplayResult, ReplayResultError, ReplayRunCategory, ReplaySuccess,
    ReviewedExecutableId,
};
pub use spec_version::SPEC_VERSION;
