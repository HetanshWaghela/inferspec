//! Constructs the locked campaign manifest from a seed range and a
//! fault-assignment plan (WP-08a).
//!
//! The plan is FIXED before execution and returned as part of an immutable
//! [`CampaignPlan`]. The five fault classes come from the preregistered
//! [`CAMPAIGN_FAULT_KINDS`] constant in
//! `crates/schema/src/fault_ground_truth_campaign.rs` (lines ~35-41); this
//! module consumes that constant and does NOT reorder or invent.
//!
//! The manifest is built via [`CampaignManifest::new`] + [`CampaignEntry::new`]
//! so every v0 invariant (contiguous ordinals, unique fixture IDs, pinned
//! generator/RNG/profile, `expected_slot_count` == entry count) is enforced by
//! the schema layer. [`DenominatorRules`] is fixed at construction:
//! `expected_slot_count == entry count`, `first_ordinal ..= last_ordinal`.
//!
//! # Nonclaims
//!
//! - This builder encodes no threshold, tolerance, or verdict.
//! - It does not execute the fixture; it generates, materializes, and
//!   publishes to obtain a real [`inferspec_schema::FixtureId`]. The injected executor (in
//!   [`crate::executor`]) is the only observation path.
//! - `expected_ground_truth` is left `None` on every entry: the per-case
//!   ground-truth [`EarliestObservable`] reference is derived from
//!   [`inferspec_schema::SemanticFault::earliest_observable()`] using the preregistered target
//!   policy (`layer=0; position=min(1,evaluated_positions-1); offset=+1`), not
//!   from a stored ground-truth artifact digest. Binding the full
//!   [`inferspec_schema::GroundTruthSpec`] artifact per entry is a separate, future
//!   work-package.

use std::path::Path;

use inferspec_fixture::{BundleError, FixtureStore};
use inferspec_gen::{GeneratedFixture, Generator, MaterializeError};
use inferspec_schema::{
    BlobDigest, BuildIdentity, CampaignEntry, CampaignFullRangeU64, CampaignIdentifier,
    CampaignManifest, CampaignManifestError, ComparisonComputePath, ComparisonComputePathInput,
    ComparisonWorkload, DenominatorRules, EarliestObservable, FROZEN_V0_COMPARISON_PROFILE_BYTES,
    FaultAssignment, FullRangeU64, GenerationIdentity, PredicateVersionTag, ProfileId,
    ResourcePolicy, SemanticFault, SemanticFaultKind, UnavailableReason, choice_sequence_digest,
};
use thiserror::Error;

/// The preregistered five fault kinds, in the exact order fixed by
/// `crates/schema/src/fault_ground_truth_campaign.rs` (`CAMPAIGN_FAULT_KINDS`,
/// lines ~35-41). Consumed verbatim; never reordered or invented.
///
/// This is redeclared here as a `pub` constant because the schema crate keeps
/// `CAMPAIGN_FAULT_KINDS` private (see the comment in
/// `fault_ground_truth_campaign.rs` lines ~33-41: "Keep this local until the
/// single-artifact schema grows a public `all()` method"). The values and order
/// are copied exactly from that constant; a regression test in
/// `tests/driver_scaffold.rs` asserts they match the public
/// [`SemanticFaultKind::as_str`] names in the documented order.
pub const CAMPAIGN_FAULT_KINDS: [SemanticFaultKind; 5] = [
    SemanticFaultKind::RopePosition,
    SemanticFaultKind::WeightTransposition,
    SemanticFaultKind::KvKeyPositionAdvance,
    SemanticFaultKind::MlpOutputContributionOmission,
    SemanticFaultKind::AttentionSelfOnlyMask,
];

/// The fixed target-selection policy string, matching
/// `crates/schema/src/fault_ground_truth_campaign.rs` `TARGET_POLICY`.
pub const TARGET_POLICY: &str = "layer=0;position=min(1,evaluated_positions-1);offset=+1";

/// The pinned adapter/build/execution and compute-path identities bound to
/// every campaign entry. Fixed before execution; never tuned after observing
/// outcomes.
#[derive(Debug, Clone)]
pub struct CampaignIdentities {
    /// The pinned generation identity (the reviewed seeded-choice generator).
    generation: GenerationIdentity,
    /// The adapter identifier (e.g. `reference.scalar.v0`).
    adapter: String,
    /// The evaluator identifier.
    evaluator: String,
    /// The implementation identifier.
    implementation: String,
    /// The reviewed execution-profile identifier.
    reviewed_execution_profile_id: String,
    /// The target identifier.
    target: String,
    /// The requested instruction-set identifier.
    requested_isa: String,
    /// The backend identifier.
    backend: String,
    /// The device identifier.
    device: String,
    /// The dtype identifier.
    dtype: String,
    /// The dispatch-requirements identifier.
    dispatch_requirements: String,
    /// The floating-point-requirements identifier.
    floating_point_requirements: String,
    /// The logical observation-path identifier.
    logical_observation_path: String,
    /// The build identity (recorded or typed unavailable). The hermetic
    /// scaffold uses a typed-unavailable build identity because no real
    /// adapter build is audited here; a recorded build identity is a separate,
    /// externally-blocked work-package.
    build: BuildIdentity,
    /// The ordinary digest of the same-engine execution-context bytes. This
    /// is a same-engine repetition binding only; it is NOT a cross-engine
    /// comparability identity.
    execution_context_digest: BlobDigest,
    /// The fixed predicate-version tag.
    predicate_version: PredicateVersionTag,
    /// The structural resource policy (containment ceilings, not thresholds).
    resource_policy: ResourcePolicy,
}

impl CampaignIdentities {
    /// Builds one pinned identity set. The build identity defaults to a typed
    /// unavailable `NotAudited` (the hermetic scaffold has no audited real
    /// adapter build); callers may override via [`Self::with_build`].
    ///
    /// # Errors
    ///
    /// Returns an error when any identifier fails the closed alphabet or the
    /// predicate-version tag is invalid.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        generation: GenerationIdentity,
        adapter: impl Into<String>,
        evaluator: impl Into<String>,
        implementation: impl Into<String>,
        reviewed_execution_profile_id: impl Into<String>,
        target: impl Into<String>,
        requested_isa: impl Into<String>,
        backend: impl Into<String>,
        device: impl Into<String>,
        dtype: impl Into<String>,
        dispatch_requirements: impl Into<String>,
        floating_point_requirements: impl Into<String>,
        logical_observation_path: impl Into<String>,
        execution_context_digest: BlobDigest,
        predicate_version: impl Into<String>,
        resource_policy: ResourcePolicy,
    ) -> Result<Self, CampaignManifestError> {
        Ok(Self {
            generation,
            adapter: CampaignIdentifier::parse(adapter)?.as_str().to_owned(),
            evaluator: CampaignIdentifier::parse(evaluator)?.as_str().to_owned(),
            implementation: CampaignIdentifier::parse(implementation)?
                .as_str()
                .to_owned(),
            reviewed_execution_profile_id: CampaignIdentifier::parse(
                reviewed_execution_profile_id,
            )?
            .as_str()
            .to_owned(),
            target: CampaignIdentifier::parse(target)?.as_str().to_owned(),
            requested_isa: CampaignIdentifier::parse(requested_isa)?
                .as_str()
                .to_owned(),
            backend: CampaignIdentifier::parse(backend)?.as_str().to_owned(),
            device: CampaignIdentifier::parse(device)?.as_str().to_owned(),
            dtype: CampaignIdentifier::parse(dtype)?.as_str().to_owned(),
            dispatch_requirements: CampaignIdentifier::parse(dispatch_requirements)?
                .as_str()
                .to_owned(),
            floating_point_requirements: CampaignIdentifier::parse(floating_point_requirements)?
                .as_str()
                .to_owned(),
            logical_observation_path: CampaignIdentifier::parse(logical_observation_path)?
                .as_str()
                .to_owned(),
            build: BuildIdentity::unavailable(UnavailableReason::NotAudited),
            execution_context_digest,
            predicate_version: PredicateVersionTag::new(predicate_version)?,
            resource_policy,
        })
    }

    /// Overrides the build identity (e.g. to a recorded build for a future
    /// real-adapter work-package).
    #[must_use]
    pub const fn with_build(mut self, build: BuildIdentity) -> Self {
        self.build = build;
        self
    }

    /// Returns the pinned generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }
    /// Returns the adapter identifier.
    #[must_use]
    pub fn adapter(&self) -> &str {
        &self.adapter
    }
    /// Returns the evaluator identifier.
    #[must_use]
    pub fn evaluator(&self) -> &str {
        &self.evaluator
    }
    /// Returns the implementation identifier.
    #[must_use]
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    /// Returns the reviewed execution-profile identifier.
    #[must_use]
    pub fn reviewed_execution_profile_id(&self) -> &str {
        &self.reviewed_execution_profile_id
    }
    /// Returns the target identifier.
    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }
    /// Returns the requested ISA identifier.
    #[must_use]
    pub fn requested_isa(&self) -> &str {
        &self.requested_isa
    }
    /// Returns the backend identifier.
    #[must_use]
    pub fn backend(&self) -> &str {
        &self.backend
    }
    /// Returns the device identifier.
    #[must_use]
    pub fn device(&self) -> &str {
        &self.device
    }
    /// Returns the dtype identifier.
    #[must_use]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }
    /// Returns the dispatch-requirements identifier.
    #[must_use]
    pub fn dispatch_requirements(&self) -> &str {
        &self.dispatch_requirements
    }
    /// Returns the floating-point-requirements identifier.
    #[must_use]
    pub fn floating_point_requirements(&self) -> &str {
        &self.floating_point_requirements
    }
    /// Returns the logical observation-path identifier.
    #[must_use]
    pub fn logical_observation_path(&self) -> &str {
        &self.logical_observation_path
    }
    /// Returns the build identity.
    #[must_use]
    pub const fn build(&self) -> BuildIdentity {
        self.build
    }
    /// Returns the same-engine execution-context digest.
    #[must_use]
    pub const fn execution_context_digest(&self) -> BlobDigest {
        self.execution_context_digest
    }
    /// Returns the predicate-version tag.
    #[must_use]
    pub fn predicate_version(&self) -> &PredicateVersionTag {
        &self.predicate_version
    }
    /// Returns the resource policy.
    #[must_use]
    pub const fn resource_policy(&self) -> ResourcePolicy {
        self.resource_policy
    }
}

/// The fault-assignment plan for one entry: a clean control or one of the five
/// preregistered fault kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAssignment {
    /// A clean negative control.
    CleanControl,
    /// A seeded semantic fault of the named class.
    Faulted(SemanticFaultKind),
}

impl PlanAssignment {
    /// Converts to the manifest's [`FaultAssignment`].
    #[must_use]
    pub const fn to_fault_assignment(self) -> FaultAssignment {
        match self {
            Self::CleanControl => FaultAssignment::CleanControl,
            Self::Faulted(kind) => FaultAssignment::Faulted(kind),
        }
    }
}

/// The locked campaign plan: the fixed manifest plus the per-entry generation
/// artifacts and ground-truth references needed to drive the campaign.
///
/// This is immutable once built. The driver consumes it to iterate entries,
/// call the injected executor, and record per-case evidence. No field here is
/// tuned after observing outcomes.
#[derive(Debug, Clone)]
pub struct CampaignPlan {
    manifest: CampaignManifest,
    entries: Vec<PlanEntry>,
}

impl CampaignPlan {
    /// Builds and locks the campaign plan from a seed range and a
    /// fault-assignment plan.
    ///
    /// `first_seed .. first_seed + plan.len()` produces one entry per plan
    /// slot. Each entry is generated, materialized, and published to the
    /// `store` to obtain a real [`inferspec_schema::FixtureId`]; the staging directory holds the
    /// per-fixture staged files. The plan is FIXED before execution and
    /// returned as an immutable value.
    ///
    /// # Errors
    ///
    /// Returns [`PlanBuildError`] for generation, materialization,
    /// publication, workload/compute-path derivation, or manifest
    /// construction failures.
    ///
    /// # Panics
    ///
    /// Panics if the plan is empty or the seed range overflows `u64`.
    pub fn build(
        generator: &Generator,
        store: &FixtureStore,
        staging_root: &Path,
        identities: &CampaignIdentities,
        first_seed: u64,
        plan: Vec<PlanAssignment>,
    ) -> Result<Self, PlanBuildError> {
        if plan.is_empty() {
            return Err(PlanBuildError::EmptyPlan);
        }
        let last_ordinal = u64::try_from(plan.len() - 1).expect("plan len fits u64");
        let slot_count = u64::try_from(plan.len()).expect("plan len fits u64");
        let denominator = DenominatorRules::new(slot_count, 0, last_ordinal)?;

        let mut manifest_entries = Vec::with_capacity(plan.len());
        let mut plan_entries = Vec::with_capacity(plan.len());

        for (index, assignment) in plan.into_iter().enumerate() {
            let ordinal = u64::try_from(index).expect("ordinal fits u64");
            let seed = first_seed
                .checked_add(ordinal)
                .ok_or(PlanBuildError::SeedRangeOverflow)?;
            let fixture = generator.generate(seed);
            let evaluated_positions = evaluated_positions(&fixture);
            let ground_truth_earliest = match assignment {
                PlanAssignment::CleanControl => None,
                PlanAssignment::Faulted(kind) => Some(ground_truth_for(kind, evaluated_positions)),
            };

            let staging_dir = staging_root.join(format!("entry-{ordinal}"));
            let sources = inferspec_gen::materialize(&fixture, &staging_dir)?;
            let handle = store.publish(&sources)?;
            let fixture_id = handle.id();

            // Re-open the published bundle to read the exact pinned generation
            // identity that `materialize` wrote into the provenance document.
            // This keeps the manifest's `generation` field consistent with the
            // bundle's provenance without a `inferspec-provenance` dependency.
            let bundle = store.open_by_id(&fixture_id)?;
            let bundle_generation = bundle.execution_provenance()?.generation().clone();

            let scenario_digest = BlobDigest::digest(&inferspec_schema::canonical_json::to_vec(
                fixture.scenario(),
            )?);
            let choice_digest = choice_sequence_digest(fixture.choice_sequence())?;
            let workload = ComparisonWorkload::empirical(
                bundle_generation.clone(),
                FullRangeU64::new(seed),
                choice_digest,
                fixture_id,
                scenario_digest,
                frozen_profile_id()?,
            )?;
            let workload_id = workload.identity()?;
            let compute_path = ComparisonComputePath::new(ComparisonComputePathInput {
                workload_id,
                implementation_id: identities.implementation.clone(),
                adapter_id: identities.adapter.clone(),
                evaluator_id: identities.evaluator.clone(),
                reviewed_execution_profile_id: identities.reviewed_execution_profile_id.clone(),
                target: identities.target.clone(),
                requested_isa: identities.requested_isa.clone(),
                backend: identities.backend.clone(),
                device: identities.device.clone(),
                dtype: identities.dtype.clone(),
                dispatch_requirements: identities.dispatch_requirements.clone(),
                floating_point_requirements: identities.floating_point_requirements.clone(),
                logical_observation_path: identities.logical_observation_path.clone(),
            })?;
            let compute_path_id = compute_path.identity()?;

            let adapter_build_execution = inferspec_schema::AdapterBuildExecutionId::new(
                identities.adapter.clone(),
                identities.evaluator.clone(),
                identities.implementation.clone(),
                identities.build,
                identities.execution_context_digest,
            )?;

            let entry = CampaignEntry::new(
                ordinal,
                CampaignFullRangeU64::new(seed),
                bundle_generation.clone(),
                workload_id,
                fixture_id,
                scenario_digest,
                choice_digest,
                adapter_build_execution,
                compute_path_id,
                assignment.to_fault_assignment(),
                None,
                identities.resource_policy,
                identities.predicate_version.clone(),
            )?;
            manifest_entries.push(entry);
            plan_entries.push(PlanEntry {
                fixture,
                fault_assignment: assignment.to_fault_assignment(),
                ground_truth_earliest,
                evaluated_positions,
            });
        }

        let manifest = CampaignManifest::new(
            identities.generation.clone(),
            identities.predicate_version.clone(),
            denominator,
            manifest_entries,
        )?;
        Ok(Self {
            manifest,
            entries: plan_entries,
        })
    }

    /// Returns the locked manifest.
    #[must_use]
    pub fn manifest(&self) -> &CampaignManifest {
        &self.manifest
    }
    /// Returns the per-entry plan data (fixture, assignment, ground truth).
    #[must_use]
    pub fn entries(&self) -> &[PlanEntry] {
        &self.entries
    }
}

/// One entry's plan data: the generated fixture, the fault assignment, and the
/// ground-truth earliest observable (for faulted cases).
#[derive(Debug, Clone)]
pub struct PlanEntry {
    /// The generated fixture (clean, or a structurally-valid clean fixture —
    /// the hermetic scaffold does NOT execute the provisional `gen::FaultKind`
    /// perturbations as detection ground truth; the ground truth is the
    /// [`SemanticFaultKind`] + [`EarliestObservable`]).
    fixture: GeneratedFixture,
    /// The fault or negative-control assignment fixed before execution.
    fault_assignment: FaultAssignment,
    /// The ground-truth earliest observable, if this is a faulted case.
    ground_truth_earliest: Option<EarliestObservable>,
    /// The number of logical positions evaluated by the fixture's scenario.
    evaluated_positions: u32,
}

impl PlanEntry {
    /// Returns the generated fixture.
    #[must_use]
    pub fn fixture(&self) -> &GeneratedFixture {
        &self.fixture
    }
    /// Returns the fault or negative-control assignment.
    #[must_use]
    pub const fn fault_assignment(&self) -> FaultAssignment {
        self.fault_assignment
    }
    /// Returns the ground-truth earliest observable, if faulted.
    #[must_use]
    pub const fn ground_truth_earliest(&self) -> Option<EarliestObservable> {
        self.ground_truth_earliest
    }
    /// Returns the number of evaluated positions.
    #[must_use]
    pub const fn evaluated_positions(&self) -> u32 {
        self.evaluated_positions
    }
}

/// Failure while building a [`CampaignPlan`].
#[derive(Debug, Error)]
pub enum PlanBuildError {
    /// The plan was empty.
    #[error("campaign plan must be nonempty")]
    EmptyPlan,
    /// The seed range overflowed `u64`.
    #[error("seed range overflows u64")]
    SeedRangeOverflow,
    /// Fixture materialization failed.
    #[error("fixture materialization failed: {0}")]
    Materialize(#[from] MaterializeError),
    /// Bundle publication or re-open failed.
    #[error("fixture bundle failed: {0}")]
    Bundle(#[from] BundleError),
    /// Canonical JSON serialization failed.
    #[error("canonical JSON failed: {0}")]
    CanonicalJson(#[from] inferspec_schema::canonical_json::CanonicalJsonError),
    /// Workload or compute-path derivation failed.
    #[error("comparison identity derivation failed: {0}")]
    ComparisonCalibration(#[from] inferspec_schema::ComparisonCalibrationError),
    /// Manifest construction failed.
    #[error("campaign manifest construction failed: {0}")]
    CampaignManifest(#[from] CampaignManifestError),
    /// The ground-truth choice-sequence digest failed (should not occur for a
    /// valid generated fixture).
    #[error("choice-sequence digest failed: {0}")]
    GroundTruth(#[from] inferspec_schema::GroundTruthError),
}

/// Computes the frozen v0 comparison-profile identity from the public frozen
/// canonical bytes constant. This is the same identity the schema layer pins
/// into every campaign entry; deriving it here avoids a private-accessor
/// dependency.
fn frozen_profile_id() -> Result<ProfileId, PlanBuildError> {
    ProfileId::from_canonical_bytes(FROZEN_V0_COMPARISON_PROFILE_BYTES)
        .map_err(PlanBuildError::CanonicalJson)
}

/// Returns the number of logical positions a fixture's scenario evaluates.
///
/// Prefill evaluates every prompt position; decode evaluates the prompt
/// positions plus the generated continuation positions. This matches the
/// ground-truth campaign's `evaluated_positions` contract.
fn evaluated_positions(fixture: &GeneratedFixture) -> u32 {
    let scenario = fixture.scenario();
    let prompt = u32::try_from(scenario.tokens().len()).unwrap_or(0);
    match scenario.max_new_tokens() {
        Some(steps) => prompt.saturating_add(steps.get()),
        None => prompt,
    }
}

/// Builds the [`SemanticFault`] for a fault kind under the preregistered
/// target policy (`layer=0; position=min(1,evaluated_positions-1); offset=+1`)
/// and returns its [`EarliestObservable`].
fn ground_truth_for(kind: SemanticFaultKind, evaluated_positions: u32) -> EarliestObservable {
    let layer = 0;
    let position = u32::from(evaluated_positions > 1);
    let fault = match kind {
        SemanticFaultKind::RopePosition => SemanticFault::rope_position(
            inferspec_schema::RopePositionFault::new(layer, position, 1),
        ),
        SemanticFaultKind::WeightTransposition => SemanticFault::weight_transposition(
            inferspec_schema::WeightTranspositionFault::new(layer, position),
        ),
        SemanticFaultKind::KvKeyPositionAdvance => SemanticFault::kv_key_position_advance(
            inferspec_schema::KvKeyPositionAdvanceFault::new(layer, position, 1),
        ),
        SemanticFaultKind::MlpOutputContributionOmission => {
            SemanticFault::mlp_output_contribution_omission(
                inferspec_schema::MlpOutputContributionOmissionFault::new(layer, position),
            )
        }
        SemanticFaultKind::AttentionSelfOnlyMask => SemanticFault::attention_self_only_mask(
            inferspec_schema::AttentionSelfOnlyMaskFault::new(layer, position),
        ),
    };
    fault.earliest_observable()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn campaign_fault_kinds_match_preregistered_order() {
        // Mirror of the private `CAMPAIGN_FAULT_KINDS` in
        // `crates/schema/src/fault_ground_truth_campaign.rs`. Assert the
        // public kind strings appear in the documented order so a reorder or
        // typo here is caught.
        let names: Vec<&str> = CAMPAIGN_FAULT_KINDS
            .iter()
            .copied()
            .map(SemanticFaultKind::as_str)
            .collect();
        assert_eq!(
            names,
            [
                "rope_position",
                "weight_transposition",
                "kv_key_position_advance",
                "mlp_output_contribution_omission",
                "attention_self_only_mask",
            ]
        );
    }

    #[test]
    fn target_policy_string_matches_preregistration() {
        assert_eq!(
            TARGET_POLICY,
            "layer=0;position=min(1,evaluated_positions-1);offset=+1"
        );
    }
}
