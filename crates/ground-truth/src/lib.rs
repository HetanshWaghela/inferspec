//! End-to-end derivation of one canonical mathematical fault-ground-truth artifact.
//!
//! [`derive_ground_truth`] deliberately owns the trust boundary between the
//! generator, a published fixture bundle, the reviewed provenance registry,
//! and the scalar mathematical reference.  The schema crate remains a pure
//! canonical data model: callers cannot establish a ground-truth claim by
//! parsing or constructing a [`GroundTruthSpec`] alone.
//!
//! This crate does not run candidate adapters and does not produce campaign
//! verdicts, policy decisions, or candidate visibility claims.

use std::io;

use inferspec_fixture::{BundleError, FixtureBundle, FixtureStore};
use inferspec_gen::{GeneratedFixture, Generator, MaterializeError, materialize};
use inferspec_provenance::reviewed_profile;
use inferspec_reference::{
    Observation, ReferenceError, ReferenceFaultPlan, ReferenceModel, ReferenceRun,
};
use inferspec_schema::{
    AttentionSelfOnlyMaskFault, EarliestObservable, EarliestObservableKind, GenerationIdentity,
    GeneratorKind, GroundTruthCampaignEntry, GroundTruthCampaignError, GroundTruthCampaignSpec,
    GroundTruthError, GroundTruthSpec, InstanceClassification, KvKeyPositionAdvanceFault,
    MlpOutputContributionOmissionFault, RopePositionFault, SemanticFault, WeightTranspositionFault,
};
use tempfile::tempdir;
use thiserror::Error;

const EQUIVALENT_REASON: &str = "clean and faulted reference runs are bit-equivalent";

/// Hard cap shared by the v0 ground-truth campaign binder and manifest.
pub const MAX_GROUND_TRUTH_CAMPAIGN_ENTRIES: usize = 1_000;

/// Derivation failure at the generator/fixture/reference trust boundary.
#[derive(Debug, Error)]
pub enum GroundTruthBindingError {
    /// A successful batch must bind at least one semantic fault.
    #[error("ground-truth fault batch must be nonempty")]
    EmptyFaultBatch,
    /// The caller-supplied bundle could not be reopened and verified.
    #[error("input fixture bundle verification failed: {0}")]
    Bundle(#[source] BundleError),
    /// The replay could not be materialized into publishable bundle sources.
    #[error("generated fixture materialization failed: {0}")]
    Materialize(#[source] MaterializeError),
    /// The temporary store could not publish or reopen the replay bundle.
    #[error("replay fixture store operation failed: {0}")]
    Store(#[source] BundleError),
    /// The bounded temporary staging/store directory could not be created.
    #[error("temporary ground-truth storage failed: {0}")]
    TemporaryStorage(#[source] io::Error),
    /// The generated replay's content identity differs from the input bundle.
    #[error("replayed fixture identity differs: expected {expected}, got {actual}")]
    ReplayIdentityMismatch {
        /// Identity of the caller-supplied verified bundle.
        expected: inferspec_schema::FixtureId,
        /// Identity produced by replaying and republishing `seed`.
        actual: inferspec_schema::FixtureId,
    },
    /// The reviewed profile's family identity does not match bundle provenance.
    #[error(
        "reviewed profile {profile} generation identity does not match provenance (expected {expected:?}, got {actual:?})"
    )]
    ProfileGenerationMismatch {
        /// The bounded profile identifier named by provenance.
        profile: String,
        /// Identity supplied by the source-controlled profile registry.
        expected: GenerationIdentity,
        /// Identity carried by the verified bundle provenance.
        actual: GenerationIdentity,
    },
    /// The reviewed profile is not present in the source-controlled registry.
    #[error("reviewed profile lookup failed: {0}")]
    Registry(#[source] inferspec_provenance::RegistryError),
    /// The provenance family is outside the seeded v0 generator contract.
    #[error("provenance generation identity is not seeded choice sequence v0: {0:?}")]
    GeneratorIdentity(GenerationIdentity),
    /// The mathematical reference could not load or evaluate the replay bundle.
    #[error("mathematical reference evaluation failed: {0}")]
    Reference(#[source] ReferenceError),
    /// The two reference traces have different structure at one index.
    #[error("reference observation trace structure mismatch: {0}")]
    TraceStructure(TraceStructureError),
    /// The first differing observation is not a closed coordinate supported by
    /// the bound semantic fault.
    #[error("unexpected first differing observation: {0}")]
    UnexpectedFirstPoint(UnexpectedFirstPointError),
    /// Run-level state differs although no observation value bits differ.
    #[error("reference run diverged without an observed differing point: {0}")]
    UnobservedDivergence(UnobservedDivergenceReason),
    /// The derived values violate the canonical ground-truth schema.
    #[error("ground-truth schema construction failed: {0}")]
    Schema(#[source] GroundTruthError),
    /// The internal batch derivation did not preserve one result per request.
    #[error("ground-truth derivation produced {actual} artifacts for {requested} requested faults")]
    ArtifactCount {
        /// Number of semantic faults supplied to the derivation.
        requested: usize,
        /// Number of artifacts produced.
        actual: usize,
    },
}

/// Derivation failure for an ordered aggregate ground-truth campaign.
#[derive(Debug, Error)]
pub enum GroundTruthCampaignBindingError {
    /// A campaign must bind at least one generated fixture.
    #[error("ground-truth campaign must contain at least one fixture")]
    Empty,
    /// The requested campaign exceeds the fixed v0 resource cap.
    #[error("ground-truth campaign contains {count} fixtures; maximum is {maximum}")]
    TooMany {
        /// Requested number of fixture entries.
        count: usize,
        /// Fixed maximum number of entries.
        maximum: usize,
    },
    /// A supplied seed does not follow the checked base-seed sequence.
    #[error(
        "ground-truth campaign entry {ordinal} has seed {actual}, expected checked base_seed + ordinal = {expected}"
    )]
    SeedSequence {
        /// Zero-based entry ordinal.
        ordinal: u64,
        /// Expected seed.
        expected: u64,
        /// Supplied seed.
        actual: u64,
    },
    /// The checked base-seed sequence overflowed `u64`.
    #[error("ground-truth campaign seed sequence overflows at ordinal {ordinal}")]
    SeedOverflow {
        /// First ordinal that cannot be added to the base seed.
        ordinal: u64,
    },
    /// One fixture could not be replayed or classified.
    #[error("ground-truth campaign entry {ordinal} (seed {seed}) failed: {source}")]
    Entry {
        /// Zero-based entry ordinal.
        ordinal: u64,
        /// Fixture generation seed.
        seed: u64,
        /// Underlying single-fixture binding failure.
        #[source]
        source: GroundTruthBindingError,
    },
    /// Aggregate canonical manifest construction failed.
    #[error("ground-truth campaign manifest construction failed: {0}")]
    Manifest(#[from] GroundTruthCampaignError),
    /// An evaluated-position count could not be represented safely.
    #[error("ground-truth campaign target selection overflowed for seed {seed}")]
    TargetPositionOverflow {
        /// Fixture generation seed.
        seed: u64,
    },
}

/// One derived fixture entry and its five exact canonical artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedGroundTruthCampaignEntry {
    seed: u64,
    fixture_id: inferspec_schema::FixtureId,
    artifacts: Vec<GroundTruthSpec>,
}

impl DerivedGroundTruthCampaignEntry {
    /// Returns the fixture generation seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the verified generated fixture identity.
    #[must_use]
    pub const fn fixture_id(&self) -> inferspec_schema::FixtureId {
        self.fixture_id
    }

    /// Returns the five canonical artifacts in stable semantic-fault order.
    #[must_use]
    pub fn artifacts(&self) -> &[GroundTruthSpec] {
        &self.artifacts
    }
}

/// A validated aggregate manifest plus the exact artifacts it references.
///
/// The manifest remains descriptive mathematical ground truth. It contains no
/// candidate execution, detection/localization result, comparison policy, or
/// verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DerivedGroundTruthCampaign {
    manifest: GroundTruthCampaignSpec,
    entries: Vec<DerivedGroundTruthCampaignEntry>,
}

impl DerivedGroundTruthCampaign {
    /// Returns the strict aggregate campaign manifest.
    #[must_use]
    pub const fn manifest(&self) -> &GroundTruthCampaignSpec {
        &self.manifest
    }

    /// Returns every derived entry and exact referenced artifact.
    #[must_use]
    pub fn entries(&self) -> &[DerivedGroundTruthCampaignEntry] {
        &self.entries
    }
}

/// A structural mismatch between clean and faulted reference observations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TraceStructureError {
    /// The two traces contain different numbers of observations.
    #[error("trace lengths differ (clean {clean}, faulted {faulted})")]
    Length {
        /// Number of clean observations.
        clean: usize,
        /// Number of faulted observations.
        faulted: usize,
    },
    /// Logical point or original coordinate differs at one index.
    #[error(
        "observation {index} coordinate differs (clean {clean_point}@{clean_position}, faulted {faulted_point}@{faulted_position})"
    )]
    Coordinate {
        /// Zero-based observation index.
        index: usize,
        /// Clean logical point.
        clean_point: String,
        /// Faulted logical point.
        faulted_point: String,
        /// Clean original evaluated position.
        clean_position: u32,
        /// Faulted original evaluated position.
        faulted_position: u32,
    },
    /// Observation shapes differ at one index.
    #[error("observation {index} shape differs")]
    Shape {
        /// Zero-based observation index.
        index: usize,
    },
    /// The value count disagrees despite matching declared shapes.
    #[error("observation {index} value counts differ (clean {clean}, faulted {faulted})")]
    ValueCount {
        /// Zero-based observation index.
        index: usize,
        /// Number of clean scalar values.
        clean: usize,
        /// Number of faulted scalar values.
        faulted: usize,
    },
}

/// Why the first differing logical point could not be represented by v0.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum UnexpectedFirstPointError {
    /// The first difference occurred at an unsupported logical point or coordinate.
    #[error(
        "index {index} is {logical_point}@{position}, but fault {fault_kind} at {layer}@{fault_position} permits {expected}"
    )]
    Unsupported {
        /// Zero-based observation index.
        index: usize,
        /// First differing reference logical point.
        logical_point: String,
        /// First differing original evaluated position.
        position: u32,
        /// Stable semantic fault kind.
        fault_kind: &'static str,
        /// Fault layer.
        layer: u32,
        /// Fault target position.
        fault_position: u32,
        /// Closed expected logical-point description.
        expected: &'static str,
    },
}

/// Why a non-equivalent reference run had no differing observation value bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum UnobservedDivergenceReason {
    /// Visible token IDs differ even though all observations match.
    #[error("token IDs differ")]
    TokenIds,
    /// The committed cache-position count differs even though all observations match.
    #[error("committed positions differ")]
    CommittedPositions,
    /// The semantic state digest differs even though all observations match.
    #[error("state digests differ")]
    StateDigest,
}

/// Derives and verifies one canonical ground-truth artifact from a published
/// generated fixture bundle and a semantic mathematical-reference fault.
///
/// The caller supplies only the seed, verified bundle handle, and closed
/// semantic fault.  This function replays the generator, materializes and
/// republishes that replay in bounded temporary storage, and requires the
/// resulting content identity to equal the supplied bundle identity before it
/// evaluates either reference run.  Classification and first-difference
/// coordinates are always derived from the two traces.
///
/// This function establishes no candidate result, policy, campaign verdict,
/// or adapter visibility claim.
///
/// # Errors
///
/// Returns a typed [`GroundTruthBindingError`] when the bundle, replay
/// identity, reviewed provenance, reference evaluation, observation trace, or
/// canonical artifact is invalid.
pub fn derive_ground_truth(
    seed: u64,
    bundle: &FixtureBundle,
    fault: SemanticFault,
) -> Result<GroundTruthSpec, GroundTruthBindingError> {
    let artifacts = derive_ground_truth_batch(seed, bundle, &[fault])?;
    let actual = artifacts.len();
    if actual != 1 {
        return Err(GroundTruthBindingError::ArtifactCount {
            requested: 1,
            actual,
        });
    }
    artifacts
        .into_iter()
        .next()
        .ok_or(GroundTruthBindingError::ArtifactCount {
            requested: 1,
            actual,
        })
}

/// Derives multiple canonical ground-truth artifacts from one verified replay.
///
/// The fixture identity and reviewed generator provenance are verified once,
/// and the clean mathematical reference is evaluated once. Each supplied
/// fault is then independently validated and evaluated against that same clean
/// run. Results preserve input order and are returned atomically: any invalid
/// fault or trace aborts the whole request.
///
/// The fault slice must be nonempty so success always represents at least one
/// verified artifact binding. This function establishes no candidate result,
/// policy, campaign verdict, or adapter visibility claim.
///
/// # Errors
///
/// Returns a typed [`GroundTruthBindingError`] for the same trust-boundary and
/// semantic failures as [`derive_ground_truth`].
pub fn derive_ground_truth_batch(
    seed: u64,
    bundle: &FixtureBundle,
    faults: &[SemanticFault],
) -> Result<Vec<GroundTruthSpec>, GroundTruthBindingError> {
    if faults.is_empty() {
        return Err(GroundTruthBindingError::EmptyFaultBatch);
    }

    let prepared = prepare_replay(seed, bundle)?;
    derive_from_prepared(&prepared, faults)
}

/// Derives an identity-bound five-fault manifest for an ordered fixture corpus.
///
/// Inputs must be ordered by the checked sequence `base_seed + ordinal` and
/// contain between one and 1,000 verified generated bundles. For every entry,
/// the fixed v0 target policy selects layer zero and position one when it is
/// evaluated, otherwise position zero; both position faults use offset `+1`.
/// One replay and one clean mathematical evaluation are shared by the five
/// independent fault evaluations.
///
/// The returned manifest binds ordinals, seeds, fixture identities, all exact
/// artifact digests, and complete descriptive classifications. It does not run
/// a candidate adapter or establish detection, localization, policy, or a
/// verdict.
///
/// # Errors
///
/// Returns a typed error for invalid campaign size/order, replay or reference
/// failures, target arithmetic, or aggregate manifest invariants.
pub fn derive_ground_truth_campaign(
    fixtures: &[(u64, FixtureBundle)],
) -> Result<DerivedGroundTruthCampaign, GroundTruthCampaignBindingError> {
    if fixtures.is_empty() {
        return Err(GroundTruthCampaignBindingError::Empty);
    }
    if fixtures.len() > MAX_GROUND_TRUTH_CAMPAIGN_ENTRIES {
        return Err(GroundTruthCampaignBindingError::TooMany {
            count: fixtures.len(),
            maximum: MAX_GROUND_TRUTH_CAMPAIGN_ENTRIES,
        });
    }

    let base_seed = fixtures[0].0;
    let mut manifest_entries = Vec::with_capacity(fixtures.len());
    let mut derived_entries = Vec::with_capacity(fixtures.len());
    for (index, (seed, bundle)) in fixtures.iter().enumerate() {
        let ordinal =
            u64::try_from(index).map_err(|_| GroundTruthCampaignBindingError::TooMany {
                count: fixtures.len(),
                maximum: MAX_GROUND_TRUTH_CAMPAIGN_ENTRIES,
            })?;
        let expected = base_seed
            .checked_add(ordinal)
            .ok_or(GroundTruthCampaignBindingError::SeedOverflow { ordinal })?;
        if *seed != expected {
            return Err(GroundTruthCampaignBindingError::SeedSequence {
                ordinal,
                expected,
                actual: *seed,
            });
        }

        let prepared = prepare_replay(*seed, bundle).map_err(|source| {
            GroundTruthCampaignBindingError::Entry {
                ordinal,
                seed: *seed,
                source,
            }
        })?;
        let (evaluated_positions, faults) = campaign_faults(&prepared.replay)
            .ok_or(GroundTruthCampaignBindingError::TargetPositionOverflow { seed: *seed })?;
        let artifacts = derive_from_prepared(&prepared, &faults).map_err(|source| {
            GroundTruthCampaignBindingError::Entry {
                ordinal,
                seed: *seed,
                source,
            }
        })?;
        manifest_entries.push(GroundTruthCampaignEntry::from_artifacts(
            ordinal,
            *seed,
            prepared.fixture_id,
            evaluated_positions,
            &artifacts,
        )?);
        derived_entries.push(DerivedGroundTruthCampaignEntry {
            seed: *seed,
            fixture_id: prepared.fixture_id,
            artifacts,
        });
    }

    let generation = manifest_entries
        .first()
        .ok_or(GroundTruthCampaignBindingError::Empty)?
        .generation()
        .clone();
    let manifest = GroundTruthCampaignSpec::new(generation, base_seed, manifest_entries)?;
    Ok(DerivedGroundTruthCampaign {
        manifest,
        entries: derived_entries,
    })
}

fn campaign_faults(fixture: &GeneratedFixture) -> Option<(u32, [SemanticFault; 5])> {
    let scenario = fixture.scenario();
    let prompt_positions = u32::try_from(scenario.tokens().len()).ok()?;
    let decode_positions = scenario.max_new_tokens().map_or(0, |steps| steps.get() - 1);
    let evaluated_positions = prompt_positions.checked_add(decode_positions)?;
    let position = u32::from(evaluated_positions > 1);
    Some((
        evaluated_positions,
        [
            RopePositionFault::new(0, position, 1).into(),
            WeightTranspositionFault::new(0, position).into(),
            KvKeyPositionAdvanceFault::new(0, position, 1).into(),
            MlpOutputContributionOmissionFault::new(0, position).into(),
            AttentionSelfOnlyMaskFault::new(0, position).into(),
        ],
    ))
}

struct PreparedReplay {
    generation: GenerationIdentity,
    fixture_id: inferspec_schema::FixtureId,
    replay: GeneratedFixture,
    reference: ReferenceModel,
    clean: ReferenceRun,
}

fn prepare_replay(
    seed: u64,
    bundle: &FixtureBundle,
) -> Result<PreparedReplay, GroundTruthBindingError> {
    let verified_input =
        FixtureBundle::open(bundle.path()).map_err(GroundTruthBindingError::Bundle)?;
    let expected_id = verified_input.id();

    let replay = Generator::new().generate(seed);
    let storage = tempdir().map_err(GroundTruthBindingError::TemporaryStorage)?;
    let staging = storage.path().join("materialized");
    let sources = materialize(&replay, &staging).map_err(GroundTruthBindingError::Materialize)?;
    let store = FixtureStore::new(storage.path()).map_err(GroundTruthBindingError::Store)?;
    let handle = store
        .publish(&sources)
        .map_err(GroundTruthBindingError::Store)?;
    let replay_bundle =
        FixtureBundle::open(handle.path()).map_err(GroundTruthBindingError::Store)?;
    let actual_id = replay_bundle.id();
    if actual_id != expected_id {
        return Err(GroundTruthBindingError::ReplayIdentityMismatch {
            expected: expected_id,
            actual: actual_id,
        });
    }

    let provenance = replay_bundle
        .execution_provenance()
        .map_err(GroundTruthBindingError::Store)?;
    let profile_id = provenance.reviewed_profile_id();
    let profile = reviewed_profile(profile_id).map_err(GroundTruthBindingError::Registry)?;
    let expected_generation = profile.generation_identity();
    let actual_generation = provenance.generation().clone();
    if actual_generation != expected_generation {
        return Err(GroundTruthBindingError::ProfileGenerationMismatch {
            profile: profile_id.to_string(),
            expected: expected_generation,
            actual: actual_generation,
        });
    }
    if actual_generation.kind != GeneratorKind::SeededChoiceSequence
        || actual_generation.version != inferspec_gen::GENERATOR_VERSION
    {
        return Err(GroundTruthBindingError::GeneratorIdentity(
            actual_generation,
        ));
    }

    let reference =
        ReferenceModel::load(&replay_bundle).map_err(GroundTruthBindingError::Reference)?;
    let clean = reference
        .evaluate(replay.scenario())
        .map_err(GroundTruthBindingError::Reference)?;
    Ok(PreparedReplay {
        generation: actual_generation,
        fixture_id: expected_id,
        replay,
        reference,
        clean,
    })
}

fn derive_from_prepared(
    prepared: &PreparedReplay,
    faults: &[SemanticFault],
) -> Result<Vec<GroundTruthSpec>, GroundTruthBindingError> {
    let mut artifacts = Vec::with_capacity(faults.len());
    for &fault in faults {
        let faulted = prepared
            .reference
            .evaluate_with_fault(prepared.replay.scenario(), &ReferenceFaultPlan::from(fault))
            .map_err(GroundTruthBindingError::Reference)?;
        let classification = classify_traces(&prepared.clean, &faulted, fault)?;
        artifacts.push(
            GroundTruthSpec::new(
                prepared.generation.clone(),
                prepared.replay.seed(),
                prepared.replay.choice_sequence(),
                prepared.fixture_id,
                fault,
                classification,
            )
            .map_err(GroundTruthBindingError::Schema)?,
        );
    }
    Ok(artifacts)
}

fn classify_traces(
    clean: &inferspec_reference::ReferenceRun,
    faulted: &inferspec_reference::ReferenceRun,
    fault: SemanticFault,
) -> Result<InstanceClassification, GroundTruthBindingError> {
    let first_difference = first_observation_difference(clean, faulted)?;
    if let Some((index, observation)) = first_difference {
        let coordinate = map_first_difference(index, observation, fault)?;
        return Ok(InstanceClassification::eligible(coordinate));
    }

    if clean.token_ids() != faulted.token_ids() {
        return Err(GroundTruthBindingError::UnobservedDivergence(
            UnobservedDivergenceReason::TokenIds,
        ));
    }
    if clean.committed_positions() != faulted.committed_positions() {
        return Err(GroundTruthBindingError::UnobservedDivergence(
            UnobservedDivergenceReason::CommittedPositions,
        ));
    }
    if clean.state_digest() != faulted.state_digest() {
        return Err(GroundTruthBindingError::UnobservedDivergence(
            UnobservedDivergenceReason::StateDigest,
        ));
    }

    InstanceClassification::equivalent(EQUIVALENT_REASON).map_err(GroundTruthBindingError::Schema)
}

fn first_observation_difference<'a>(
    clean: &'a inferspec_reference::ReferenceRun,
    faulted: &'a inferspec_reference::ReferenceRun,
) -> Result<Option<(usize, &'a Observation)>, GroundTruthBindingError> {
    if clean.observations().len() != faulted.observations().len() {
        return Err(GroundTruthBindingError::TraceStructure(
            TraceStructureError::Length {
                clean: clean.observations().len(),
                faulted: faulted.observations().len(),
            },
        ));
    }

    for (index, (left, right)) in clean
        .observations()
        .iter()
        .zip(faulted.observations())
        .enumerate()
    {
        if left.logical_point() != right.logical_point() || left.position() != right.position() {
            return Err(GroundTruthBindingError::TraceStructure(
                TraceStructureError::Coordinate {
                    index,
                    clean_point: left.logical_point().to_owned(),
                    faulted_point: right.logical_point().to_owned(),
                    clean_position: left.position(),
                    faulted_position: right.position(),
                },
            ));
        }
        if left.shape() != right.shape() {
            return Err(GroundTruthBindingError::TraceStructure(
                TraceStructureError::Shape { index },
            ));
        }
        if left.values().len() != right.values().len() {
            return Err(GroundTruthBindingError::TraceStructure(
                TraceStructureError::ValueCount {
                    index,
                    clean: left.values().len(),
                    faulted: right.values().len(),
                },
            ));
        }
        if left
            .values()
            .iter()
            .zip(right.values())
            .any(|(clean, faulted)| clean.to_bits() != faulted.to_bits())
        {
            return Ok(Some((index, right)));
        }
    }
    Ok(None)
}

fn map_first_difference(
    index: usize,
    observation: &Observation,
    fault: SemanticFault,
) -> Result<EarliestObservable, GroundTruthBindingError> {
    let layer = fault.layer();
    let position = fault.position();
    if observation.position() != position {
        return Err(unexpected_first_point(index, observation, fault));
    }

    let q_point = format!("block[{layer}].q_post_rope");
    let k_point = format!("block[{layer}].k_post_rope");
    let probabilities_point = format!("block[{layer}].attention_probabilities");
    let residual_point = format!("block[{layer}].resid_out");
    let coordinate = if observation.logical_point() == q_point {
        Some(EarliestObservable::attention_query_post_rope(
            layer, position,
        ))
    } else if observation.logical_point() == k_point {
        Some(EarliestObservable::attention_key_post_rope(layer, position))
    } else if observation.logical_point() == probabilities_point {
        Some(EarliestObservable::attention_probabilities(layer, position))
    } else if observation.logical_point() == residual_point {
        Some(EarliestObservable::block_resid_out(layer, position))
    } else {
        None
    };

    let Some(coordinate) = coordinate else {
        return Err(unexpected_first_point(index, observation, fault));
    };
    let allowed = match fault {
        SemanticFault::RopePosition(_) => matches!(
            coordinate.kind(),
            EarliestObservableKind::AttentionQueryPostRope
                | EarliestObservableKind::AttentionKeyPostRope
        ),
        SemanticFault::WeightTransposition(_) => {
            coordinate.kind() == EarliestObservableKind::AttentionQueryPostRope
        }
        SemanticFault::KvKeyPositionAdvance(_) => {
            coordinate.kind() == EarliestObservableKind::AttentionKeyPostRope
        }
        SemanticFault::MlpOutputContributionOmission(_) => {
            coordinate.kind() == EarliestObservableKind::BlockResidOut
        }
        SemanticFault::AttentionSelfOnlyMask(_) => {
            coordinate.kind() == EarliestObservableKind::AttentionProbabilities
        }
    };
    if !allowed {
        return Err(unexpected_first_point(index, observation, fault));
    }
    Ok(coordinate)
}

fn unexpected_first_point(
    index: usize,
    observation: &Observation,
    fault: SemanticFault,
) -> GroundTruthBindingError {
    let expected = match fault {
        SemanticFault::RopePosition(_) => "q_post_rope or k_post_rope at the fault target",
        SemanticFault::WeightTransposition(_) => "q_post_rope at the fault target",
        SemanticFault::KvKeyPositionAdvance(_) => "k_post_rope at the fault target",
        SemanticFault::MlpOutputContributionOmission(_) => "resid_out at the fault target",
        SemanticFault::AttentionSelfOnlyMask(_) => "attention_probabilities at the fault target",
    };
    GroundTruthBindingError::UnexpectedFirstPoint(UnexpectedFirstPointError::Unsupported {
        index,
        logical_point: observation.logical_point().to_owned(),
        position: observation.position(),
        fault_kind: fault.kind().as_str(),
        layer: fault.layer(),
        fault_position: fault.position(),
        expected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferspec_fixture::{FixtureBundle, FixtureStore};
    use inferspec_gen::{Generator, materialize};
    use inferspec_reference::SourceWeights;
    use inferspec_schema::{
        AttentionSelfOnlyMaskFault, DenseLlamaGqaV0Input, KvKeyPositionAdvanceFault,
        MlpOutputContributionOmissionFault, ModelSpec, RopePositionFault, ScenarioSpec,
        SemanticFault, WeightTranspositionFault,
    };
    use tempfile::{TempDir, tempdir};

    struct PublishedFixture {
        _root: TempDir,
        bundle: FixtureBundle,
    }

    fn published(seed: u64) -> PublishedFixture {
        let root = tempdir().unwrap();
        let fixture = Generator::new().generate(seed);
        published_fixture(root, &fixture)
    }

    fn published_fixture(
        root: TempDir,
        fixture: &inferspec_gen::GeneratedFixture,
    ) -> PublishedFixture {
        let sources = materialize(fixture, &root.path().join("materialized")).unwrap();
        let store = FixtureStore::new(root.path().join("store")).unwrap();
        let handle = store.publish(&sources).unwrap();
        let bundle = FixtureBundle::open(handle.path()).unwrap();
        PublishedFixture {
            _root: root,
            bundle,
        }
    }

    fn published_with_position(position: u32) -> (u64, PublishedFixture) {
        for seed in 0..128 {
            let fixture = Generator::new().generate(seed);
            let evaluated_positions = fixture.scenario().tokens().len()
                + fixture
                    .scenario()
                    .max_new_tokens()
                    .map_or(0, |steps| usize::try_from(steps.get() - 1).unwrap());
            if evaluated_positions > usize::try_from(position).unwrap() {
                let root = tempdir().unwrap();
                return (seed, published_fixture(root, &fixture));
            }
        }
        panic!("no generated fixture evaluated position {position}");
    }

    fn zero_query_reference() -> (ReferenceModel, ScenarioSpec) {
        let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            vocab_size: 2,
            context_length: 4,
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
        let mut bytes = Vec::new();
        for tensor in model.expected_tensors() {
            let length = tensor
                .shape()
                .iter()
                .map(|&dimension| usize::try_from(dimension).unwrap())
                .product::<usize>();
            let mut values = vec![1.0_f32; length];
            if tensor.name() == "model.embed_tokens.weight" {
                values.fill(0.0);
                values[0] = 1.0;
            } else if tensor.name() == "model.layers.0.self_attn.q_proj.weight" {
                values.fill(0.0);
            }
            for value in values {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        let weights = SourceWeights::from_bytes(&model, &bytes).unwrap();
        let reference = ReferenceModel::new(model, weights).unwrap();
        let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
        (reference, scenario)
    }

    fn observed_bits<'a>(
        run: &'a inferspec_reference::ReferenceRun,
        point: &str,
    ) -> impl Iterator<Item = u64> + 'a {
        run.observations()
            .iter()
            .find(|observation| observation.logical_point() == point)
            .unwrap()
            .values()
            .iter()
            .map(|value| value.to_bits())
    }

    #[test]
    fn derives_rope_ground_truth_and_round_trips_canonical_bytes() {
        let published = published(0);
        let fault = SemanticFault::from(RopePositionFault::new(0, 0, 1));
        let artifact = derive_ground_truth(0, &published.bundle, fault).unwrap();
        let bytes = artifact.canonical_json().unwrap();
        assert_eq!(
            GroundTruthSpec::from_canonical_json(&bytes)
                .unwrap()
                .canonical_json()
                .unwrap(),
            bytes
        );
        assert_eq!(artifact.base_fixture_id(), published.bundle.id());
    }

    #[test]
    fn rope_with_invariant_query_records_key_as_the_actual_first_difference() {
        let (reference, scenario) = zero_query_reference();
        let fault = SemanticFault::from(RopePositionFault::new(0, 0, 1));
        let clean = reference.evaluate(&scenario).unwrap();
        let faulted = reference
            .evaluate_with_fault(&scenario, &ReferenceFaultPlan::from(fault))
            .unwrap();

        assert!(
            observed_bits(&clean, "block[0].q_post_rope")
                .eq(observed_bits(&faulted, "block[0].q_post_rope"))
        );
        assert!(
            !observed_bits(&clean, "block[0].k_post_rope")
                .eq(observed_bits(&faulted, "block[0].k_post_rope"))
        );
        assert_eq!(
            classify_traces(&clean, &faulted, fault)
                .unwrap()
                .first_difference(),
            Some(EarliestObservable::attention_key_post_rope(0, 0))
        );
    }

    #[test]
    fn derives_weight_transposition_ground_truth() {
        let published = published(1);
        let fault = SemanticFault::from(WeightTranspositionFault::new(0, 0));
        let artifact = derive_ground_truth(1, &published.bundle, fault).unwrap();
        assert_eq!(artifact.fault().kind().as_str(), "weight_transposition");
    }

    #[test]
    fn derives_key_position_advance_and_records_the_key_boundary() {
        let published = published(2);
        let fault = SemanticFault::from(KvKeyPositionAdvanceFault::new(0, 0, 1));
        let artifact = derive_ground_truth(2, &published.bundle, fault).unwrap();
        assert_eq!(
            artifact
                .classification()
                .first_difference()
                .expect("advancing the key position must change the rotated key")
                .kind()
                .as_str(),
            "attention_key_post_rope"
        );
    }

    #[test]
    fn derives_mlp_omission_and_records_the_residual_boundary() {
        let published = published(2);
        let fault = SemanticFault::from(MlpOutputContributionOmissionFault::new(0, 0));
        let artifact = derive_ground_truth(2, &published.bundle, fault).unwrap();
        assert_eq!(
            artifact
                .classification()
                .first_difference()
                .expect("omitting the MLP contribution must change block residual output")
                .kind()
                .as_str(),
            "block_resid_out"
        );
    }

    #[test]
    fn batch_derivation_preserves_all_five_faults_in_request_order() {
        let (seed, published) = published_with_position(1);
        let faults = [
            SemanticFault::from(RopePositionFault::new(0, 1, 1)),
            SemanticFault::from(WeightTranspositionFault::new(0, 1)),
            SemanticFault::from(KvKeyPositionAdvanceFault::new(0, 1, 1)),
            SemanticFault::from(MlpOutputContributionOmissionFault::new(0, 1)),
            SemanticFault::from(AttentionSelfOnlyMaskFault::new(0, 1)),
        ];
        let artifacts = derive_ground_truth_batch(seed, &published.bundle, &faults).unwrap();
        assert_eq!(artifacts.len(), faults.len());
        assert!(
            artifacts
                .iter()
                .zip(faults)
                .all(|(artifact, fault)| artifact.fault() == fault)
        );
        assert!(artifacts.iter().all(|artifact| {
            artifact.seed() == seed && artifact.base_fixture_id() == published.bundle.id()
        }));
        assert!(matches!(
            derive_ground_truth_batch(seed, &published.bundle, &[]),
            Err(GroundTruthBindingError::EmptyFaultBatch)
        ));
    }

    #[test]
    fn campaign_derivation_binds_ordered_corpus_and_all_exact_artifacts() {
        let first = published(20);
        let second = published(21);
        let fixtures = vec![(20, first.bundle.clone()), (21, second.bundle.clone())];
        let campaign = derive_ground_truth_campaign(&fixtures).unwrap();
        assert_eq!(campaign.manifest().base_seed(), 20);
        assert_eq!(campaign.manifest().count(), 2);
        assert_eq!(campaign.entries().len(), 2);
        for (entry, manifest_entry) in campaign.entries().iter().zip(campaign.manifest().entries())
        {
            assert_eq!(entry.seed(), manifest_entry.seed());
            assert_eq!(entry.fixture_id(), manifest_entry.fixture_id());
            assert!(manifest_entry.evaluated_positions() > 0);
            assert_eq!(entry.artifacts().len(), 5);
            assert!(
                entry
                    .artifacts()
                    .iter()
                    .zip(manifest_entry.artifacts())
                    .all(|(artifact, reference)| artifact.canonical_digest().unwrap()
                        == reference.artifact_digest())
            );
        }
        let bytes = campaign.manifest().canonical_json().unwrap();
        assert_eq!(
            GroundTruthCampaignSpec::from_canonical_json(&bytes)
                .unwrap()
                .canonical_json()
                .unwrap(),
            bytes
        );
        let detached = campaign
            .entries()
            .iter()
            .map(|entry| entry.artifacts().to_vec())
            .collect::<Vec<_>>();
        campaign.manifest().verify_artifacts(&detached).unwrap();
    }

    #[test]
    fn campaign_derivation_is_byte_identical_across_fixture_store_roots() {
        let first_left = published(30);
        let second_left = published(31);
        let first_right = published(30);
        let second_right = published(31);
        let left = derive_ground_truth_campaign(&[
            (30, first_left.bundle.clone()),
            (31, second_left.bundle.clone()),
        ])
        .unwrap();
        let right = derive_ground_truth_campaign(&[
            (30, first_right.bundle.clone()),
            (31, second_right.bundle.clone()),
        ])
        .unwrap();
        assert_eq!(
            left.manifest().canonical_json().unwrap(),
            right.manifest().canonical_json().unwrap()
        );
        assert!(
            left.entries()
                .iter()
                .zip(right.entries())
                .all(|(left_entry, right_entry)| left_entry
                    .artifacts()
                    .iter()
                    .zip(right_entry.artifacts())
                    .all(|(left, right)| left.canonical_json().unwrap()
                        == right.canonical_json().unwrap()))
        );
    }

    #[test]
    fn campaign_target_policy_uses_position_one_when_it_is_evaluated() {
        let (seed, published) = published_with_position(1);
        let campaign = derive_ground_truth_campaign(&[(seed, published.bundle.clone())]).unwrap();
        assert!(
            campaign.entries()[0].artifacts().iter().all(|artifact| {
                artifact.fault().position() == 1 && artifact.fault().layer() == 0
            })
        );
        let mask = campaign.entries()[0]
            .artifacts()
            .iter()
            .find(|artifact| {
                artifact.fault().kind()
                    == inferspec_schema::SemanticFaultKind::AttentionSelfOnlyMask
            })
            .unwrap();
        assert!(mask.classification().is_eligible());
    }

    #[test]
    fn campaign_rejects_empty_noncontiguous_and_mismatched_inputs() {
        assert!(matches!(
            derive_ground_truth_campaign(&[]),
            Err(GroundTruthCampaignBindingError::Empty)
        ));

        let first = published(40);
        let second = published(42);
        assert!(matches!(
            derive_ground_truth_campaign(&[
                (40, first.bundle.clone()),
                (42, second.bundle.clone())
            ]),
            Err(GroundTruthCampaignBindingError::SeedSequence {
                ordinal: 1,
                expected: 41,
                actual: 42
            })
        ));

        assert!(matches!(
            derive_ground_truth_campaign(&[(41, first.bundle.clone())]),
            Err(GroundTruthCampaignBindingError::Entry {
                ordinal: 0,
                seed: 41,
                source: GroundTruthBindingError::ReplayIdentityMismatch { .. }
            })
        ));
    }

    #[test]
    fn derives_attention_mask_at_a_prior_key_and_records_probabilities() {
        let (seed, published) = published_with_position(1);
        let fault = SemanticFault::from(AttentionSelfOnlyMaskFault::new(0, 1));
        let artifact = derive_ground_truth(seed, &published.bundle, fault).unwrap();
        assert_eq!(
            artifact
                .classification()
                .first_difference()
                .expect("mask at position one must change probabilities")
                .kind()
                .as_str(),
            "attention_probabilities"
        );
    }

    #[test]
    fn attention_mask_at_position_zero_is_equivalent() {
        let published = published(3);
        let fault = SemanticFault::from(AttentionSelfOnlyMaskFault::new(0, 0));
        let artifact = derive_ground_truth(3, &published.bundle, fault).unwrap();
        assert_eq!(artifact.classification().kind(), "equivalent");
    }

    #[test]
    fn wrong_seed_reports_exact_replayed_identity_mismatch() {
        let published = published(0);
        let error = derive_ground_truth(
            1,
            &published.bundle,
            SemanticFault::from(RopePositionFault::new(0, 0, 1)),
        )
        .unwrap_err();
        assert!(
            matches!(error, GroundTruthBindingError::ReplayIdentityMismatch { expected, actual } if expected == published.bundle.id() && actual != expected)
        );
    }

    #[test]
    fn invalid_fault_is_returned_as_reference_error() {
        let published = published(0);
        let error = derive_ground_truth(
            0,
            &published.bundle,
            SemanticFault::from(RopePositionFault::new(u32::MAX, 0, 1)),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            GroundTruthBindingError::Reference(ReferenceError::InvalidFault(_))
        ));
    }

    #[test]
    fn repeated_derivation_is_byte_deterministic() {
        let published = published(0);
        let fault = SemanticFault::from(RopePositionFault::new(0, 0, 1));
        let first = derive_ground_truth(0, &published.bundle, fault)
            .unwrap()
            .canonical_json()
            .unwrap();
        let second = derive_ground_truth(0, &published.bundle, fault)
            .unwrap()
            .canonical_json()
            .unwrap();
        assert_eq!(first, second);
    }
}
