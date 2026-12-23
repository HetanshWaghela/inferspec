//! Canonical v0 manifest for a closed semantic-fault ground-truth campaign.
//!
//! This manifest binds a deterministic generation identity to a bounded set
//! of five reference-level fault artifacts for each fixture.  It contains
//! descriptive artifact references only: the referenced ground-truth bytes
//! must be verified externally against each stored digest before they are
//! admitted to an artifact corpus. Detached artifact verification does not
//! replay the named fixture and therefore does not independently establish the
//! claimed evaluated-position count. The manifest also does not establish
//! adapter visibility, detection, localization, comparison policy, or a verdict.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::canonical_json::{self, CanonicalJsonError};
use crate::{
    AttentionSelfOnlyMaskFault, BlobDigest, EarliestObservable, EarliestObservableKind, FixtureId,
    GenerationIdentity, GeneratorKind, GroundTruthError, GroundTruthSpec, InstanceClassification,
    KvKeyPositionAdvanceFault, MlpOutputContributionOmissionFault, RngIdentity, RopePositionFault,
    SemanticFault, SemanticFaultKind, WeightTranspositionFault,
};

const CAMPAIGN_SCHEMA: &str = "inferspec.fault-ground-truth-campaign";
const CAMPAIGN_VERSION: u32 = 0;
const GENERATOR_VERSION: u32 = 0;
const TARGET_POLICY: &str = "layer=0;position=min(1,evaluated_positions-1);offset=+1";
const MAX_ENTRIES: usize = 1_000;
const CAMPAIGN_IDENTITY_DOMAIN: &[u8] = b"inferspec.fault-ground-truth-campaign.v0\0";
const CORPUS_IDENTITY_DOMAIN: &[u8] = b"inferspec.fault-ground-truth-corpus.v0\0";

// Keep this local until the single-artifact schema grows a public `all()`
// method.  The order is part of the campaign wire contract.
const CAMPAIGN_FAULT_KINDS: [SemanticFaultKind; 5] = [
    SemanticFaultKind::RopePosition,
    SemanticFaultKind::WeightTransposition,
    SemanticFaultKind::KvKeyPositionAdvance,
    SemanticFaultKind::MlpOutputContributionOmission,
    SemanticFaultKind::AttentionSelfOnlyMask,
];

/// Failure while parsing, producing, or validating a v0 campaign manifest.
#[derive(Debug, Error)]
pub enum GroundTruthCampaignError {
    /// The bytes are not strict canonical JSON or do not match the closed
    /// document representation.
    #[error("invalid fault-ground-truth campaign JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// A referenced single-artifact document could not be validated or
    /// digested.
    #[error("invalid referenced fault-ground-truth artifact: {0}")]
    GroundTruth(#[from] GroundTruthError),
    /// A detached artifact set has the wrong number of entries for this
    /// campaign.
    #[error("detached artifact entry count mismatch: expected {expected}, got {actual}")]
    ArtifactEntryCount {
        /// Number of artifact entry vectors required by the manifest.
        expected: usize,
        /// Number of artifact entry vectors supplied by the caller.
        actual: usize,
    },
    /// A detached entry has the wrong number of five-fault artifacts.
    #[error("detached artifact count mismatch at entry {entry}: expected {expected}, got {actual}")]
    ArtifactCount {
        /// Manifest ordinal of the entry whose vector has the wrong length.
        entry: u64,
        /// Required number of fault references.
        expected: usize,
        /// Supplied number of fault references.
        actual: usize,
    },
    /// A detached artifact does not match its manifest reference.
    #[error("detached artifact mismatch at entry {entry}, artifact {artifact}: {reason}")]
    ArtifactMismatch {
        /// Manifest ordinal of the mismatching entry.
        entry: u64,
        /// Zero-based position in the stable five-fault order.
        artifact: usize,
        /// Short actionable mismatch category.
        reason: &'static str,
    },
    /// A detached artifact could not produce a validated canonical digest.
    #[error("invalid detached artifact at entry {entry}, artifact {artifact}: {source}")]
    ArtifactInvalid {
        /// Manifest ordinal of the invalid entry.
        entry: u64,
        /// Zero-based position in the stable five-fault order.
        artifact: usize,
        #[source]
        /// Validation failure returned by the detached artifact schema.
        source: GroundTruthError,
    },
    /// The document or in-memory value violates a v0 campaign invariant.
    #[error("invalid fault-ground-truth campaign: {0}")]
    Invalid(String),
}

/// One validated reference to a single canonical ground-truth artifact.
///
/// The artifact bytes are intentionally not embedded.  Callers must verify
/// the external artifact's exact canonical bytes against [`Self::artifact_digest`]
/// before using the reference.  Its classification is descriptive metadata;
/// it is not a candidate result, policy, localization claim, or verdict.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroundTruthCampaignInstance {
    fault: SemanticFault,
    artifact_digest: BlobDigest,
    classification: InstanceClassification,
}

impl GroundTruthCampaignInstance {
    /// Creates a campaign reference only from a validated single-artifact
    /// ground-truth specification.
    ///
    /// The single-artifact schema validates itself while producing its exact
    /// canonical digest.  The digest is ordinary BLAKE3 over those exact
    /// bytes; no policy or verdict is inferred here.
    ///
    /// # Errors
    ///
    /// Returns an error if the supplied specification cannot produce its
    /// validated canonical digest.
    pub fn from_spec(spec: &GroundTruthSpec) -> Result<Self, GroundTruthCampaignError> {
        Ok(Self {
            fault: spec.fault(),
            artifact_digest: spec.canonical_digest()?,
            classification: spec.classification().clone(),
        })
    }

    /// Returns the semantic reference fault.
    #[must_use]
    pub const fn fault(&self) -> SemanticFault {
        self.fault
    }

    /// Returns the ordinary digest of the exact canonical artifact bytes.
    #[must_use]
    pub const fn artifact_digest(&self) -> BlobDigest {
        self.artifact_digest
    }

    /// Alias for [`Self::artifact_digest`] with the full identity wording.
    #[must_use]
    pub const fn artifact_canonical_digest(&self) -> BlobDigest {
        self.artifact_digest
    }

    /// Returns the full descriptive equivalent/non-triggered reason or actual
    /// first differing observation retained by the artifact.
    #[must_use]
    pub fn classification(&self) -> &InstanceClassification {
        &self.classification
    }

    fn from_raw(
        raw: RawGroundTruthCampaignInstance,
        generation: &GenerationIdentity,
        seed: u64,
        fixture_id: FixtureId,
    ) -> Result<Self, GroundTruthCampaignError> {
        let fault = raw.fault.into_semantic()?;
        let classification = raw.classification.into_classification()?;
        // Reuse the single-artifact validator for the closed fault and
        // classification relationship.  The choice digest is deliberately
        // not represented by this reference, so an empty sequence is only a
        // validation placeholder; the external artifact digest remains the
        // source of exact artifact identity.
        GroundTruthSpec::new(
            generation.clone(),
            seed,
            &[],
            fixture_id,
            fault,
            classification.clone(),
        )?;
        Ok(Self {
            fault,
            artifact_digest: raw.artifact_digest,
            classification,
        })
    }

    fn to_raw(&self) -> RawGroundTruthCampaignInstance {
        RawGroundTruthCampaignInstance {
            fault: RawSemanticFault::from_semantic(self.fault),
            artifact_digest: self.artifact_digest,
            classification: RawInstanceClassification::from_classification(&self.classification),
        }
    }
}

/// One fixture's complete ordered set of five semantic-fault references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundTruthCampaignEntry {
    ordinal: u64,
    seed: u64,
    fixture_id: FixtureId,
    generation: GenerationIdentity,
    choice_sequence_digest: BlobDigest,
    evaluated_positions: u32,
    artifacts: Vec<GroundTruthCampaignInstance>,
}

impl GroundTruthCampaignEntry {
    /// Builds one entry from all five validated single-artifact documents.
    ///
    /// Artifacts must be supplied in the stable [`SemanticFaultKind`] order
    /// used by campaign v0.  Every artifact must carry this entry's seed and
    /// fixture identity, and all artifacts must share one generation, retained
    /// choice-sequence digest, and the closed `ChaCha8` 0.9.0 RNG identity.
    /// The fixed target policy requires layer zero, position
    /// `min(1, evaluated_positions - 1)`, and `+1` for the two position-offset
    /// faults.
    ///
    /// # Errors
    ///
    /// Returns an error when the slice is not exactly the five artifacts in
    /// stable order, or when an artifact's seed, fixture, generation, choice
    /// digest, RNG, target coordinate, or semantic kind does not match the
    /// entry contract.
    pub fn from_artifacts(
        ordinal: u64,
        seed: u64,
        fixture_id: FixtureId,
        evaluated_positions: u32,
        artifacts: &[GroundTruthSpec],
    ) -> Result<Self, GroundTruthCampaignError> {
        let expected_position = target_position(evaluated_positions)?;
        if artifacts.len() != CAMPAIGN_FAULT_KINDS.len() {
            return Err(invalid(
                "each campaign entry must contain exactly five artifacts",
            ));
        }
        let first = artifacts
            .first()
            .ok_or_else(|| invalid("each campaign entry must contain artifacts"))?;
        let generation = first.generation().clone();
        let choice_sequence_digest = first.choice_sequence_digest();
        if generation.kind != GeneratorKind::SeededChoiceSequence
            || generation.version != GENERATOR_VERSION
        {
            return Err(invalid(
                "campaign artifacts must use seeded_choice_sequence generation version 0",
            ));
        }

        let mut instances = Vec::with_capacity(CAMPAIGN_FAULT_KINDS.len());
        for (index, (artifact, expected_kind)) in
            artifacts.iter().zip(CAMPAIGN_FAULT_KINDS).enumerate()
        {
            if artifact.seed() != seed {
                return Err(invalid(format!(
                    "artifact {index} seed does not match entry seed"
                )));
            }
            if artifact.base_fixture_id() != fixture_id {
                return Err(invalid(format!(
                    "artifact {index} fixture identity does not match entry fixture"
                )));
            }
            if artifact.generation() != &generation {
                return Err(invalid(format!(
                    "artifact {index} generation does not match the entry artifact set"
                )));
            }
            if artifact.choice_sequence_digest() != choice_sequence_digest {
                return Err(invalid(format!(
                    "artifact {index} choice-sequence digest does not match the entry artifact set"
                )));
            }
            if artifact.rng() != RngIdentity::CHA_CHA8_RNG_0_9_0 {
                return Err(invalid(format!(
                    "artifact {index} does not use ChaCha8Rng crate 0.9.0"
                )));
            }
            if artifact.fault().kind() != expected_kind {
                return Err(invalid(format!(
                    "artifact {index} must have fault kind {}",
                    expected_kind.as_str()
                )));
            }
            validate_target_fault(artifact.fault(), expected_position, index)?;
            instances.push(GroundTruthCampaignInstance::from_spec(artifact)?);
        }

        Ok(Self {
            ordinal,
            seed,
            fixture_id,
            generation,
            choice_sequence_digest,
            evaluated_positions,
            artifacts: instances,
        })
    }

    /// Returns the zero-based campaign ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        self.ordinal
    }

    /// Returns the fixture generation seed bound to this entry.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the generated fixture identity.
    #[must_use]
    pub const fn fixture_id(&self) -> FixtureId {
        self.fixture_id
    }

    /// Returns the number of logical positions evaluated by the fixture.
    #[must_use]
    pub const fn evaluated_positions(&self) -> u32 {
        self.evaluated_positions
    }

    /// Returns the entry's generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }

    /// Returns the common retained generator choice-sequence digest.
    #[must_use]
    pub const fn choice_sequence_digest(&self) -> BlobDigest {
        self.choice_sequence_digest
    }

    /// Returns the five artifacts in stable semantic-fault order.
    #[must_use]
    pub fn artifacts(&self) -> &[GroundTruthCampaignInstance] {
        &self.artifacts
    }

    /// Verifies detached canonical artifact bytes against every reference in
    /// this entry.
    ///
    /// This is the artifact-binding operation that turns detached
    /// [`GroundTruthSpec`] values into verified references. It checks count,
    /// stable fault order, generation, RNG, seed, common choice-sequence
    /// digest, fixture, target, classification, and exact canonical artifact
    /// digest. It does not load the fixture or replay its scenario, so it
    /// cannot independently verify that [`Self::evaluated_positions`] was
    /// derived from that fixture. Use a replay-backed integration binder
    /// before treating that field as trusted.
    ///
    /// # Errors
    ///
    /// Returns an index-bearing error for any missing, extra, mismatched, or
    /// invalid detached artifact.
    pub fn verify_artifacts(
        &self,
        artifacts: &[GroundTruthSpec],
    ) -> Result<(), GroundTruthCampaignError> {
        if artifacts.len() != self.artifacts.len() {
            return Err(GroundTruthCampaignError::ArtifactCount {
                entry: self.ordinal,
                expected: self.artifacts.len(),
                actual: artifacts.len(),
            });
        }
        let expected_position = target_position(self.evaluated_positions)?;
        for (index, (expected, actual)) in self.artifacts.iter().zip(artifacts).enumerate() {
            if actual.seed() != self.seed {
                return Err(artifact_mismatch(self.ordinal, index, "seed"));
            }
            if actual.base_fixture_id() != self.fixture_id {
                return Err(artifact_mismatch(self.ordinal, index, "fixture identity"));
            }
            if actual.generation() != &self.generation {
                return Err(artifact_mismatch(
                    self.ordinal,
                    index,
                    "generation identity",
                ));
            }
            if actual.rng() != RngIdentity::CHA_CHA8_RNG_0_9_0 {
                return Err(artifact_mismatch(self.ordinal, index, "RNG identity"));
            }
            if actual.choice_sequence_digest() != self.choice_sequence_digest {
                return Err(artifact_mismatch(
                    self.ordinal,
                    index,
                    "choice sequence digest",
                ));
            }
            let expected_kind = CAMPAIGN_FAULT_KINDS[index];
            if actual.fault().kind() != expected_kind {
                return Err(artifact_mismatch(
                    self.ordinal,
                    index,
                    "fault kind or order",
                ));
            }
            validate_target_fault(actual.fault(), expected_position, index)
                .map_err(|_| artifact_mismatch(self.ordinal, index, "target policy"))?;
            if actual.fault() != expected.fault {
                return Err(artifact_mismatch(self.ordinal, index, "fault parameters"));
            }
            if actual.classification() != &expected.classification {
                return Err(artifact_mismatch(self.ordinal, index, "classification"));
            }
            let digest = actual.canonical_digest().map_err(|source| {
                GroundTruthCampaignError::ArtifactInvalid {
                    entry: self.ordinal,
                    artifact: index,
                    source,
                }
            })?;
            if digest != expected.artifact_digest {
                return Err(artifact_mismatch(
                    self.ordinal,
                    index,
                    "canonical artifact digest",
                ));
            }
        }
        Ok(())
    }

    fn from_raw(
        raw: RawGroundTruthCampaignEntry,
        generation: &GenerationIdentity,
    ) -> Result<Self, GroundTruthCampaignError> {
        let ordinal = parse_u64_decimal(&raw.ordinal, "entry.ordinal")?;
        let seed = parse_u64_decimal(&raw.seed, "entry.seed")?;
        target_position(raw.evaluated_positions)?;
        if raw.artifacts.len() != CAMPAIGN_FAULT_KINDS.len() {
            return Err(invalid(
                "each campaign entry must contain exactly five artifacts",
            ));
        }
        let mut artifacts = Vec::with_capacity(CAMPAIGN_FAULT_KINDS.len());
        for (index, (raw_artifact, expected_kind)) in raw
            .artifacts
            .into_iter()
            .zip(CAMPAIGN_FAULT_KINDS)
            .enumerate()
        {
            let instance = GroundTruthCampaignInstance::from_raw(
                raw_artifact,
                generation,
                seed,
                raw.fixture_id,
            )?;
            if instance.fault().kind() != expected_kind {
                return Err(invalid(format!(
                    "artifact {index} must have fault kind {}",
                    expected_kind.as_str()
                )));
            }
            artifacts.push(instance);
        }
        Ok(Self {
            ordinal,
            seed,
            fixture_id: raw.fixture_id,
            generation: generation.clone(),
            choice_sequence_digest: raw.choice_sequence_digest,
            evaluated_positions: raw.evaluated_positions,
            artifacts,
        })
    }

    fn to_raw(&self) -> RawGroundTruthCampaignEntry {
        RawGroundTruthCampaignEntry {
            ordinal: self.ordinal.to_string(),
            seed: self.seed.to_string(),
            fixture_id: self.fixture_id,
            choice_sequence_digest: self.choice_sequence_digest,
            evaluated_positions: self.evaluated_positions,
            artifacts: self.artifacts.iter().map(Self::artifact_to_raw).collect(),
        }
    }

    fn artifact_to_raw(artifact: &GroundTruthCampaignInstance) -> RawGroundTruthCampaignInstance {
        artifact.to_raw()
    }
}

/// Canonical v0 aggregate manifest for a deterministic five-fault campaign.
///
/// The campaign binds only mathematical reference artifacts and their
/// descriptive classifications.  Artifact references require external
/// exact-byte verification.  This schema makes no claim about adapter
/// visibility, candidate detection, localization, comparison policy, or a
/// campaign verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundTruthCampaignSpec {
    generation: GenerationIdentity,
    rng: RngIdentity,
    target_policy: &'static str,
    base_seed: u64,
    count: u64,
    entries: Vec<GroundTruthCampaignEntry>,
    corpus_identity: BlobDigest,
    campaign_identity: BlobDigest,
}

impl GroundTruthCampaignSpec {
    /// Creates and identity-binds one campaign manifest.
    ///
    /// # Errors
    ///
    /// Returns an error when the campaign is empty, exceeds 1,000 entries,
    /// has noncontiguous ordinals or nonsequential seeds, repeats a fixture
    /// identity, or violates the closed generation/RNG/artifact contract.
    pub fn new(
        generation: GenerationIdentity,
        base_seed: u64,
        entries: Vec<GroundTruthCampaignEntry>,
    ) -> Result<Self, GroundTruthCampaignError> {
        let count = u64::try_from(entries.len())
            .map_err(|_| invalid("campaign entry count exceeds u64"))?;
        let mut value = Self {
            generation,
            rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
            target_policy: TARGET_POLICY,
            base_seed,
            count,
            entries,
            corpus_identity: BlobDigest::digest(&[]),
            campaign_identity: BlobDigest::digest(&[]),
        };
        value.validate_structure()?;
        value.corpus_identity = value.compute_corpus_identity()?;
        value.campaign_identity = value.compute_campaign_identity()?;
        value.validate()?;
        Ok(value)
    }

    /// Returns the fixed schema name.
    #[must_use]
    pub const fn schema() -> &'static str {
        CAMPAIGN_SCHEMA
    }

    /// Returns the fixed schema version.
    #[must_use]
    pub const fn version() -> u32 {
        CAMPAIGN_VERSION
    }

    /// Returns the exact fixed target-selection policy string.
    #[must_use]
    pub const fn target_policy(&self) -> &'static str {
        self.target_policy
    }

    /// Returns the closed RNG identity.
    #[must_use]
    pub const fn rng(&self) -> RngIdentity {
        self.rng
    }

    /// Returns the generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }

    /// Returns the first seed in the checked campaign sequence.
    #[must_use]
    pub const fn base_seed(&self) -> u64 {
        self.base_seed
    }

    /// Returns the number of entries.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Returns all entries in contiguous ordinal order.
    #[must_use]
    pub fn entries(&self) -> &[GroundTruthCampaignEntry] {
        &self.entries
    }

    /// Returns the corpus identity over ordinals, seeds, and fixture IDs.
    #[must_use]
    pub const fn corpus_identity(&self) -> BlobDigest {
        self.corpus_identity
    }

    /// Returns the campaign identity over the strict manifest content except
    /// this identity field itself.
    #[must_use]
    pub const fn campaign_identity(&self) -> BlobDigest {
        self.campaign_identity
    }

    /// Parses one exact canonical v0 campaign manifest.
    ///
    /// Canonical verification rejects duplicate, missing, unknown, null,
    /// reordered, and noncanonical fields.  Parsing also recomputes both
    /// identities and rejects any mismatch.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical JSON, unknown or missing fields,
    /// invalid artifacts/classifications, semantic invariant violations, or
    /// tampered corpus/campaign identities.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, GroundTruthCampaignError> {
        canonical_json::verify(bytes)?;
        let raw: RawGroundTruthCampaignSpec = canonical_json::from_slice(bytes)?;
        Self::from_raw(raw)
    }

    /// Serializes this validated manifest as strict RFC 8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if any campaign invariant or identity check fails, or
    /// if canonical serialization fails.
    pub fn canonical_json(&self) -> Result<Vec<u8>, GroundTruthCampaignError> {
        self.validate()?;
        canonical_json::to_vec(&self.to_raw()).map_err(GroundTruthCampaignError::from)
    }

    /// Verifies detached canonical artifacts for every campaign entry.
    ///
    /// The outer slice must be in manifest entry order and contain exactly one
    /// artifact vector per entry. Each inner vector is checked by
    /// [`GroundTruthCampaignEntry::verify_artifacts`]. This operation proves
    /// only exact reference-artifact binding. In particular, it does not
    /// replay fixtures to establish their evaluated-position counts, nor does
    /// it establish adapter visibility, detection, localization, policy, or a
    /// verdict.
    ///
    /// # Errors
    ///
    /// Returns an index-bearing error for an outer count mismatch or any
    /// missing, extra, mismatched, or invalid detached artifact.
    pub fn verify_artifacts(
        &self,
        artifacts: &[Vec<GroundTruthSpec>],
    ) -> Result<(), GroundTruthCampaignError> {
        if artifacts.len() != self.entries.len() {
            return Err(GroundTruthCampaignError::ArtifactEntryCount {
                expected: self.entries.len(),
                actual: artifacts.len(),
            });
        }
        for (entry, detached) in self.entries.iter().zip(artifacts) {
            entry.verify_artifacts(detached)?;
        }
        Ok(())
    }

    fn from_raw(raw: RawGroundTruthCampaignSpec) -> Result<Self, GroundTruthCampaignError> {
        if raw.schema != CAMPAIGN_SCHEMA {
            return Err(invalid(
                "schema must be inferspec.fault-ground-truth-campaign",
            ));
        }
        if raw.version != CAMPAIGN_VERSION {
            return Err(invalid("version must be 0"));
        }
        if raw.target_policy != TARGET_POLICY {
            return Err(invalid("target_policy does not match the fixed v0 policy"));
        }
        let rng = raw.rng.into_identity()?;
        let base_seed = parse_u64_decimal(&raw.base_seed, "base_seed")?;
        let count = parse_u64_decimal(&raw.count, "count")?;
        let entries = raw
            .entries
            .into_iter()
            .map(|entry| GroundTruthCampaignEntry::from_raw(entry, &raw.generation))
            .collect::<Result<Vec<_>, _>>()?;
        let value = Self {
            generation: raw.generation,
            rng,
            target_policy: TARGET_POLICY,
            base_seed,
            count,
            entries,
            corpus_identity: raw.corpus_identity,
            campaign_identity: raw.campaign_identity,
        };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawGroundTruthCampaignSpec {
        RawGroundTruthCampaignSpec {
            schema: CAMPAIGN_SCHEMA.to_owned(),
            version: CAMPAIGN_VERSION,
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            target_policy: self.target_policy.to_owned(),
            base_seed: self.base_seed.to_string(),
            count: self.count.to_string(),
            entries: self
                .entries
                .iter()
                .map(GroundTruthCampaignEntry::to_raw)
                .collect(),
            corpus_identity: self.corpus_identity,
            campaign_identity: self.campaign_identity,
        }
    }

    fn validate(&self) -> Result<(), GroundTruthCampaignError> {
        self.validate_structure()?;
        let expected_corpus = self.compute_corpus_identity()?;
        if self.corpus_identity != expected_corpus {
            return Err(invalid("corpus_identity does not match campaign entries"));
        }
        let expected_campaign = self.compute_campaign_identity()?;
        if self.campaign_identity != expected_campaign {
            return Err(invalid(
                "campaign_identity does not match canonical manifest content",
            ));
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), GroundTruthCampaignError> {
        if self.generation.kind != GeneratorKind::SeededChoiceSequence {
            return Err(invalid("generation.kind must be seeded_choice_sequence"));
        }
        if self.generation.version != GENERATOR_VERSION {
            return Err(invalid("generation.version must be 0"));
        }
        if self.rng != RngIdentity::CHA_CHA8_RNG_0_9_0 {
            return Err(invalid(
                "rng must identify rand_chacha::ChaCha8Rng crate 0.9.0",
            ));
        }
        if self.target_policy != TARGET_POLICY {
            return Err(invalid("target_policy does not match the fixed v0 policy"));
        }
        if self.entries.is_empty() {
            return Err(invalid("campaign entries must be nonempty"));
        }
        if self.entries.len() > MAX_ENTRIES {
            return Err(invalid(
                "campaign entries must contain at most 1000 entries",
            ));
        }
        if self.count != self.entries.len() as u64 {
            return Err(invalid("count must equal the number of entries"));
        }
        let mut fixture_ids = HashSet::with_capacity(self.entries.len());
        for (index, entry) in self.entries.iter().enumerate() {
            let ordinal = u64::try_from(index).map_err(|_| invalid("entry ordinal exceeds u64"))?;
            if entry.ordinal != ordinal {
                return Err(invalid(
                    "entry ordinals must be contiguous starting at zero",
                ));
            }
            let expected_seed = self
                .base_seed
                .checked_add(ordinal)
                .ok_or_else(|| invalid("base_seed + ordinal overflows u64"))?;
            if entry.seed != expected_seed {
                return Err(invalid("entry seeds must equal base_seed + ordinal"));
            }
            if entry.generation != self.generation {
                return Err(invalid(
                    "entry generation does not match campaign generation",
                ));
            }
            if !fixture_ids.insert(entry.fixture_id) {
                return Err(invalid(
                    "fixture IDs must be unique across campaign entries",
                ));
            }
            if entry.artifacts.len() != CAMPAIGN_FAULT_KINDS.len() {
                return Err(invalid("each entry must contain exactly five artifacts"));
            }
            let expected_position = target_position(entry.evaluated_positions)?;
            for (index, (artifact, expected_kind)) in
                entry.artifacts.iter().zip(CAMPAIGN_FAULT_KINDS).enumerate()
            {
                if artifact.fault.kind() != expected_kind {
                    return Err(invalid(
                        "entry artifact fault kinds must use stable v0 order",
                    ));
                }
                validate_target_fault(artifact.fault, expected_position, index)?;
            }
        }
        Ok(())
    }

    fn compute_corpus_identity(&self) -> Result<BlobDigest, GroundTruthCampaignError> {
        let count = u64::try_from(self.entries.len())
            .map_err(|_| invalid("campaign entry count exceeds u64"))?;
        let mut bytes =
            Vec::with_capacity(CORPUS_IDENTITY_DOMAIN.len() + 8 + 48 * self.entries.len());
        bytes.extend_from_slice(CORPUS_IDENTITY_DOMAIN);
        bytes.extend_from_slice(&count.to_le_bytes());
        for entry in &self.entries {
            bytes.extend_from_slice(&entry.ordinal.to_le_bytes());
            bytes.extend_from_slice(&entry.seed.to_le_bytes());
            bytes.extend_from_slice(entry.fixture_id.as_bytes());
        }
        Ok(BlobDigest::digest(&bytes))
    }

    fn compute_campaign_identity(&self) -> Result<BlobDigest, GroundTruthCampaignError> {
        let bytes = canonical_json::to_vec(&self.to_identity_raw())?;
        let mut input = Vec::with_capacity(CAMPAIGN_IDENTITY_DOMAIN.len() + bytes.len());
        input.extend_from_slice(CAMPAIGN_IDENTITY_DOMAIN);
        input.extend_from_slice(&bytes);
        Ok(BlobDigest::digest(&input))
    }

    fn to_identity_raw(&self) -> RawGroundTruthCampaignIdentityInput {
        RawGroundTruthCampaignIdentityInput {
            schema: CAMPAIGN_SCHEMA.to_owned(),
            version: CAMPAIGN_VERSION,
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            target_policy: self.target_policy.to_owned(),
            base_seed: self.base_seed.to_string(),
            count: self.count.to_string(),
            entries: self
                .entries
                .iter()
                .map(GroundTruthCampaignEntry::to_raw)
                .collect(),
            corpus_identity: self.corpus_identity,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroundTruthCampaignSpec {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    target_policy: String,
    base_seed: String,
    count: String,
    entries: Vec<RawGroundTruthCampaignEntry>,
    corpus_identity: BlobDigest,
    campaign_identity: BlobDigest,
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
struct RawGroundTruthCampaignIdentityInput {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    target_policy: String,
    base_seed: String,
    count: String,
    entries: Vec<RawGroundTruthCampaignEntry>,
    corpus_identity: BlobDigest,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroundTruthCampaignEntry {
    ordinal: String,
    seed: String,
    fixture_id: FixtureId,
    choice_sequence_digest: BlobDigest,
    evaluated_positions: u32,
    artifacts: Vec<RawGroundTruthCampaignInstance>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGroundTruthCampaignInstance {
    fault: RawSemanticFault,
    artifact_digest: BlobDigest,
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

    fn into_identity(self) -> Result<RngIdentity, GroundTruthCampaignError> {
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
    fn into_semantic(self) -> Result<SemanticFault, GroundTruthCampaignError> {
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
    fn into_classification(self) -> Result<InstanceClassification, GroundTruthCampaignError> {
        match self {
            Self::Eligible { first_difference } => {
                let layer = first_difference.layer;
                let position = first_difference.position;
                let observation = match first_difference.kind.into() {
                    EarliestObservableKind::AttentionQueryPostRope => {
                        EarliestObservable::attention_query_post_rope(layer, position)
                    }
                    EarliestObservableKind::AttentionKeyPostRope => {
                        EarliestObservable::attention_key_post_rope(layer, position)
                    }
                    EarliestObservableKind::AttentionProbabilities => {
                        EarliestObservable::attention_probabilities(layer, position)
                    }
                    EarliestObservableKind::BlockResidOut => {
                        EarliestObservable::block_resid_out(layer, position)
                    }
                };
                Ok(InstanceClassification::eligible(observation))
            }
            Self::Equivalent { reason } => {
                InstanceClassification::equivalent(reason).map_err(GroundTruthCampaignError::from)
            }
            Self::NonTriggered { reason } => InstanceClassification::non_triggered(reason)
                .map_err(GroundTruthCampaignError::from),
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

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEarliestObservable {
    kind: RawEarliestObservableKind,
    layer: u32,
    position: u32,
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

fn target_position(evaluated_positions: u32) -> Result<u32, GroundTruthCampaignError> {
    if evaluated_positions == 0 {
        return Err(invalid("evaluated_positions must be greater than zero"));
    }
    Ok(u32::from(evaluated_positions > 1))
}

fn validate_target_fault(
    fault: SemanticFault,
    expected_position: u32,
    artifact: usize,
) -> Result<(), GroundTruthCampaignError> {
    if fault.layer() != 0 {
        return Err(invalid(format!(
            "artifact {artifact} target layer must be zero"
        )));
    }
    if fault.position() != expected_position {
        return Err(invalid(format!(
            "artifact {artifact} target position must equal {expected_position}"
        )));
    }
    match fault {
        SemanticFault::RopePosition(value) if value.offset() != 1 => Err(invalid(format!(
            "artifact {artifact} RoPE target offset must be +1"
        ))),
        SemanticFault::KvKeyPositionAdvance(value) if value.offset() != 1 => Err(invalid(format!(
            "artifact {artifact} KV-key target offset must be +1"
        ))),
        _ => Ok(()),
    }
}

fn artifact_mismatch(
    entry: u64,
    artifact: usize,
    reason: &'static str,
) -> GroundTruthCampaignError {
    GroundTruthCampaignError::ArtifactMismatch {
        entry,
        artifact,
        reason,
    }
}

fn parse_u64_decimal(value: &str, field: &str) -> Result<u64, GroundTruthCampaignError> {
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

fn parse_i64_decimal(value: &str, field: &str) -> Result<i64, GroundTruthCampaignError> {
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

fn invalid(reason: impl Into<String>) -> GroundTruthCampaignError {
    GroundTruthCampaignError::Invalid(reason.into())
}
