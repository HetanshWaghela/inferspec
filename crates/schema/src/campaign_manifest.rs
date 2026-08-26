//! Campaign-manifest binding schema for the policy-bound comparison campaign
//! (WP-07).
//!
//! [`CampaignManifest`] is a *closed* canonical-JSON manifest binding exactly
//! the WP-07 campaign-binding list (see `GATE_A_EXECUTION_PLAN.md` §WP-07):
//!
//! - schema/campaign/generator/RNG/profile versions;
//! - exact ordered ordinal, seed, choice digest, fixture ID, and scenario
//!   digest;
//! - adapter/build/execution identities;
//! - fault or negative-control assignment fixed before execution;
//! - expected ground-truth identity where applicable;
//! - resource policy;
//! - predicate version; and
//! - exact denominator rules.
//!
//! The comparison [`ProfileId`] is **pinned** to the frozen v0
//! unavailable-profile identity
//! ([`FROZEN_V0_COMPARISON_PROFILE_ID`]) — the exact identity derived from the
//! frozen canonical profile bytes constant
//! ([`FROZEN_V0_COMPARISON_PROFILE_BYTES`], matching the oracles'
//! `EXPECTED_PROFILE_BYTES` pattern). The manifest records this pinned profile
//! identity, never an arbitrary one. The bytes are a compile-time constant;
//! the profile is never read from disk at runtime.
//!
//! # Nonclaims
//!
//! - The manifest binds identities and structural rules. It encodes **no
//!   threshold, tolerance, margin, ULP, or epsilon**. Denominator rules are
//!   structural (e.g. fixed slot count, ordinal range), not numerical
//!   thresholds.
//! - [`ExecutionContextId`](../../crates/normalize/src/lib.rs) is a same-engine
//!   repetition identity and is **not** used as a cross-engine comparability
//!   identity. The manifest records an execution-context *digest* (ordinary
//!   BLAKE3 over the context bytes) as a same-engine binding only; it is never
//!   compared across engines to assert comparability.
//! - The manifest is descriptive: it does not produce a comparison verdict,
//!   policy, or suspect-engine label. Verdicts come from
//!   [`crate::ComparisonResult`], whose production-reachable outcomes are
//!   exact-tie exclusion and `PolicyUnavailable`.
//!
//! Canonical serialization uses strict RFC-8785 via [`crate::canonical_json`]
//! (not `serde_json::to_vec_pretty`). The manifest's identity is derived under
//! the `inferspec comparison campaign identity v1` BLAKE3 derive-key domain,
//! matching the existing [`crate::identity`] pattern. `deny_unknown_fields`
//! rejects mutated bindings.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::canonical_json::{self, CanonicalJsonError};
use crate::identity::{ComparisonComputePathId, ComparisonWorkloadId, FixtureId, ProfileId};
use crate::{
    BlobDigest, BuildIdentity, GenerationIdentity, GeneratorKind, RngIdentity, SemanticFaultKind,
    UnavailableReason,
};

/// The fixed v0 campaign schema name.
pub const CAMPAIGN_MANIFEST_SCHEMA: &str = "inferspec.comparison-campaign-manifest";
/// The fixed v0 schema and manifest version.
pub const CAMPAIGN_MANIFEST_VERSION: u32 = 0;
/// The BLAKE3 derive-key domain for the campaign-manifest identity.
pub const CAMPAIGN_IDENTITY_DOMAIN: &str = "inferspec comparison campaign identity v1";
/// The reviewed generator version pinned by the comparison campaign.
pub const CAMPAIGN_GENERATOR_VERSION: u32 = 0;
/// The maximum number of campaign entries.
pub const MAX_CAMPAIGN_ENTRIES: usize = 4_096;
/// The maximum length of any bounded campaign identifier.
pub const MAX_CAMPAIGN_IDENTIFIER_BYTES: usize = 128;
/// The maximum predicate-version tag length.
pub const MAX_PREDICATE_VERSION_BYTES: usize = 128;

/// The exact frozen canonical bytes of the v0 comparison profile.
///
/// This mirrors the oracles' `EXPECTED_PROFILE_BYTES` pattern
/// (`crates/oracles/src/lib.rs`): a compile-time constant that is the only
/// production-loadable comparison profile. The profile is never read from disk
/// at runtime.
pub const FROZEN_V0_COMPARISON_PROFILE_BYTES: &[u8] = br#"{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#;

/// The frozen v0 comparison-profile identity, derived from
/// [`FROZEN_V0_COMPARISON_PROFILE_BYTES`] under the `inferspec profile identity
/// v1` domain.
///
/// This is `66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c`,
/// matching the accepted F-10 successor's frozen identity. It is computed once
/// at first use and cached; constructing it never reads a file.
pub static FROZEN_V0_COMPARISON_PROFILE_ID: once_cell_cache::Cached<ProfileId> =
    once_cell_cache::Cached::new();

/// Failure while parsing, constructing, or validating a campaign manifest.
#[derive(Debug, Error)]
pub enum CampaignManifestError {
    /// The bytes are not strict canonical JSON or do not match the closed
    /// document representation.
    #[error("invalid campaign-manifest JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// The document is canonical JSON but violates a v0 semantic invariant.
    #[error("invalid campaign manifest: {0}")]
    Invalid(String),
}

fn invalid(message: impl Into<String>) -> CampaignManifestError {
    CampaignManifestError::Invalid(message.into())
}

/// A bounded ASCII identifier (adapter, evaluator, implementation, target,
/// backend, device, dtype, build tool, predicate version).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CampaignIdentifier(String);

impl CampaignIdentifier {
    /// Parses one bounded ASCII identifier.
    ///
    /// # Errors
    ///
    /// Returns an error when the value is empty, oversized, non-ASCII, or
    /// outside the closed identifier alphabet.
    pub fn parse(value: impl Into<String>) -> Result<Self, CampaignManifestError> {
        let value = value.into();
        let bytes = value.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_CAMPAIGN_IDENTIFIER_BYTES
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            return Err(invalid(
                "campaign identifiers must be 1..=128 ASCII alphanumeric, '.', '_', or '-' bytes",
            ));
        }
        Ok(Self(value))
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A full-range `u64` represented by canonical decimal text on the wire, so
/// full-range seeds and ordinals (including `u64::MAX`) stay inside the I-JSON
/// safe-integer range. Mirrors the comparison-calibration `FullRangeU64` wire
/// contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CampaignFullRangeU64(u64);

impl CampaignFullRangeU64 {
    /// Creates a canonical decimal `u64` wrapper.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Parses canonical decimal syntax with no leading zeroes.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical syntax or a value outside `u64`.
    pub fn parse(value: &str) -> Result<Self, CampaignManifestError> {
        if value.is_empty()
            || value.len() > 20
            || (value.len() > 1 && value.starts_with('0'))
            || !value.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(invalid("full-range u64 must use canonical decimal syntax"));
        }
        let parsed = value
            .parse::<u64>()
            .map_err(|_| invalid("full-range u64 is outside the u64 range"))?;
        Ok(Self(parsed))
    }

    /// Returns the numeric value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

/// A stable, comparable predicate-version tag, mirroring the WP-10 reducer's
/// `PredicateVersion` shape: a short canonical string treated opaquely. Equal
/// bytes mean equal predicates; different bytes mean incompatible caches. The
/// manifest carries it so the campaign's fixed-before-execution predicate
/// identity is bound, never tuned after observing outcomes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PredicateVersionTag(String);

impl PredicateVersionTag {
    /// Constructs a predicate-version tag from a canonical string, rejecting
    /// empty, oversized, non-ASCII, or NUL-bearing input.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid tag.
    pub fn new(tag: impl Into<String>) -> Result<Self, CampaignManifestError> {
        let tag = tag.into();
        let bytes = tag.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_PREDICATE_VERSION_BYTES
            || bytes.contains(&0u8)
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii() && *byte != b'\n' && *byte != b'\r')
        {
            return Err(invalid(
                "predicate version must be 1..=128 non-NUL printable ASCII bytes",
            ));
        }
        Ok(Self(tag))
    }

    /// Returns the canonical bytes of the version tag.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// Returns the tag text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The structural resource policy bound to a campaign entry. Every ceiling is
/// a fixed-width byte count or microsecond count; **none is a numerical
/// threshold or tolerance**. They are containment ceilings fixed before
/// execution, matching the accepted W1.P preregistration §2.1 resource
/// policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourcePolicy {
    /// Wall-time ceiling in microseconds.
    wall_time_micros: u64,
    /// Stdout byte ceiling.
    stdout_bytes: u64,
    /// Stderr byte ceiling.
    stderr_bytes: u64,
    /// Control-frame byte ceiling.
    frame_bytes: u64,
    /// Blob output byte ceiling.
    blob_bytes: u64,
    /// Private temporary-storage byte ceiling.
    temp_bytes: u64,
    /// Fixed CPU thread count (one, where supported), zero means unbound.
    cpu_thread_count: u32,
    /// Whether only one adapter process may run at a time.
    single_process: bool,
}

impl ResourcePolicy {
    /// Builds and validates a resource policy. Every byte/microsecond ceiling
    /// must be nonzero.
    ///
    /// # Errors
    ///
    /// Returns an error when any ceiling is zero.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        wall_time_micros: u64,
        stdout_bytes: u64,
        stderr_bytes: u64,
        frame_bytes: u64,
        blob_bytes: u64,
        temp_bytes: u64,
        cpu_thread_count: u32,
        single_process: bool,
    ) -> Result<Self, CampaignManifestError> {
        if wall_time_micros == 0
            || stdout_bytes == 0
            || stderr_bytes == 0
            || frame_bytes == 0
            || blob_bytes == 0
            || temp_bytes == 0
        {
            return Err(CampaignManifestError::Invalid(
                "resource policy ceilings must all be nonzero".to_owned(),
            ));
        }
        Ok(Self {
            wall_time_micros,
            stdout_bytes,
            stderr_bytes,
            frame_bytes,
            blob_bytes,
            temp_bytes,
            cpu_thread_count,
            single_process,
        })
    }

    /// Returns the wall-time ceiling in microseconds.
    #[must_use]
    pub const fn wall_time_micros(self) -> u64 {
        self.wall_time_micros
    }
    /// Returns the stdout byte ceiling.
    #[must_use]
    pub const fn stdout_bytes(self) -> u64 {
        self.stdout_bytes
    }
    /// Returns the stderr byte ceiling.
    #[must_use]
    pub const fn stderr_bytes(self) -> u64 {
        self.stderr_bytes
    }
    /// Returns the control-frame byte ceiling.
    #[must_use]
    pub const fn frame_bytes(self) -> u64 {
        self.frame_bytes
    }
    /// Returns the blob output byte ceiling.
    #[must_use]
    pub const fn blob_bytes(self) -> u64 {
        self.blob_bytes
    }
    /// Returns the private temporary-storage byte ceiling.
    #[must_use]
    pub const fn temp_bytes(self) -> u64 {
        self.temp_bytes
    }
    /// Returns the fixed CPU thread count.
    #[must_use]
    pub const fn cpu_thread_count(self) -> u32 {
        self.cpu_thread_count
    }
    /// Returns whether only one adapter process may run at a time.
    #[must_use]
    pub const fn single_process(self) -> bool {
        self.single_process
    }
}

/// The fault or negative-control assignment fixed before execution for one
/// campaign entry. This is fixed before observing outcomes; the manifest
/// records exactly which assignment was chosen, never an after-the-fact
/// reclassification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultAssignment {
    /// A clean control: no fault injected.
    CleanControl,
    /// A seeded semantic fault of the named class.
    Faulted(SemanticFaultKind),
}

/// The expected ground-truth identity, recorded where applicable. This is a
/// descriptive reference (ordinary BLAKE3 digest of the canonical
/// ground-truth artifact bytes), never a verdict. `None` means no expected
/// ground-truth artifact is bound to this entry (e.g. a clean cross-implementation
/// slot with no injected fault).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpectedGroundTruth {
    digest: BlobDigest,
}

impl ExpectedGroundTruth {
    /// Builds an expected ground-truth reference from an ordinary digest.
    #[must_use]
    pub const fn new(digest: BlobDigest) -> Self {
        Self { digest }
    }

    /// Returns the ordinary digest of the canonical ground-truth artifact.
    #[must_use]
    pub const fn digest(self) -> BlobDigest {
        self.digest
    }
}

/// The exact denominator rules for one campaign, structural only. These are
/// fixed slot counts and ordinal ranges, never numerical thresholds. The
/// `expected_slot_count` is the exact number of entries the campaign must
/// contain; a manifest with the wrong slot count is rejected. The
/// `ordinal_range` is the inclusive `[first, last]` ordinal range the entries
/// must occupy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenominatorRules {
    /// The exact number of entries the campaign must contain.
    expected_slot_count: u64,
    /// The first (inclusive) ordinal.
    first_ordinal: u64,
    /// The last (inclusive) ordinal.
    last_ordinal: u64,
}

impl DenominatorRules {
    /// Builds and validates denominator rules. `expected_slot_count` must be
    /// nonzero, and `last_ordinal` must equal
    /// `first_ordinal + expected_slot_count - 1` without overflow.
    ///
    /// # Errors
    ///
    /// Returns an error when the slot count is zero or the ordinal range is
    /// inconsistent.
    pub fn new(
        expected_slot_count: u64,
        first_ordinal: u64,
        last_ordinal: u64,
    ) -> Result<Self, CampaignManifestError> {
        if expected_slot_count == 0 {
            return Err(invalid("expected_slot_count must be nonzero"));
        }
        let expected_last = first_ordinal
            .checked_add(expected_slot_count)
            .and_then(|sum| sum.checked_sub(1))
            .ok_or_else(|| invalid("ordinal range overflows u64"))?;
        if last_ordinal != expected_last {
            return Err(invalid(
                "last_ordinal must equal first_ordinal + expected_slot_count - 1",
            ));
        }
        Ok(Self {
            expected_slot_count,
            first_ordinal,
            last_ordinal,
        })
    }

    /// Returns the exact expected slot count.
    #[must_use]
    pub const fn expected_slot_count(self) -> u64 {
        self.expected_slot_count
    }
    /// Returns the first (inclusive) ordinal.
    #[must_use]
    pub const fn first_ordinal(self) -> u64 {
        self.first_ordinal
    }
    /// Returns the last (inclusive) ordinal.
    #[must_use]
    pub const fn last_ordinal(self) -> u64 {
        self.last_ordinal
    }
}

/// One adapter/build/execution identity triple bound to a campaign entry.
///
/// The adapter, evaluator, and implementation are bounded ASCII identifiers.
/// The build identity reuses the comparison-calibration [`BuildIdentity`]
/// type (recorded digest or typed unavailable), constructed through its
/// public constructors. The execution identity is the ordinary BLAKE3 digest
/// of the same-engine execution context bytes; it is a same-engine
/// repetition binding **only** and is never used as a cross-engine
/// comparability identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterBuildExecutionId {
    adapter: CampaignIdentifier,
    evaluator: CampaignIdentifier,
    implementation: CampaignIdentifier,
    build: BuildIdentity,
    execution_context_digest: BlobDigest,
}

impl AdapterBuildExecutionId {
    /// Builds and validates one adapter/build/execution identity triple.
    ///
    /// # Errors
    ///
    /// Returns an error when any identifier is invalid.
    pub fn new(
        adapter: impl Into<String>,
        evaluator: impl Into<String>,
        implementation: impl Into<String>,
        build: BuildIdentity,
        execution_context_digest: BlobDigest,
    ) -> Result<Self, CampaignManifestError> {
        Ok(Self {
            adapter: CampaignIdentifier::parse(adapter)?,
            evaluator: CampaignIdentifier::parse(evaluator)?,
            implementation: CampaignIdentifier::parse(implementation)?,
            build,
            execution_context_digest,
        })
    }

    /// Returns the adapter identifier.
    #[must_use]
    pub fn adapter(&self) -> &str {
        self.adapter.as_str()
    }
    /// Returns the evaluator identifier.
    #[must_use]
    pub fn evaluator(&self) -> &str {
        self.evaluator.as_str()
    }
    /// Returns the implementation identifier.
    #[must_use]
    pub fn implementation(&self) -> &str {
        self.implementation.as_str()
    }
    /// Returns the build identity (recorded or typed unavailable).
    #[must_use]
    pub const fn build(&self) -> BuildIdentity {
        self.build
    }
    /// Returns the ordinary digest of the same-engine execution-context bytes.
    ///
    /// This is a same-engine repetition binding; it is **not** a cross-engine
    /// comparability identity.
    #[must_use]
    pub const fn execution_context_digest(&self) -> BlobDigest {
        self.execution_context_digest
    }
}

/// One validated, ordered campaign entry binding exactly the WP-07 list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignEntry {
    ordinal: u64,
    seed: CampaignFullRangeU64,
    generation: GenerationIdentity,
    rng: RngIdentity,
    profile_id: ProfileId,
    workload_id: ComparisonWorkloadId,
    fixture_id: FixtureId,
    scenario_digest: BlobDigest,
    choice_sequence_digest: BlobDigest,
    adapter_build_execution: AdapterBuildExecutionId,
    compute_path_id: ComparisonComputePathId,
    fault_assignment: FaultAssignment,
    expected_ground_truth: Option<ExpectedGroundTruth>,
    resource_policy: ResourcePolicy,
    predicate_version: PredicateVersionTag,
}

impl CampaignEntry {
    /// Builds and validates one campaign entry.
    ///
    /// # Errors
    ///
    /// Returns an error when the generation is not the reviewed seeded-choice
    /// family/version, the RNG is not the pinned `ChaCha8` 0.9.0, or the profile
    /// is not the frozen v0 unavailable-profile identity.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        ordinal: u64,
        seed: CampaignFullRangeU64,
        generation: GenerationIdentity,
        workload_id: ComparisonWorkloadId,
        fixture_id: FixtureId,
        scenario_digest: BlobDigest,
        choice_sequence_digest: BlobDigest,
        adapter_build_execution: AdapterBuildExecutionId,
        compute_path_id: ComparisonComputePathId,
        fault_assignment: FaultAssignment,
        expected_ground_truth: Option<ExpectedGroundTruth>,
        resource_policy: ResourcePolicy,
        predicate_version: PredicateVersionTag,
    ) -> Result<Self, CampaignManifestError> {
        let value = Self {
            ordinal,
            seed,
            rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
            profile_id: frozen_v0_profile_id()?,
            generation,
            workload_id,
            fixture_id,
            scenario_digest,
            choice_sequence_digest,
            adapter_build_execution,
            compute_path_id,
            fault_assignment,
            expected_ground_truth,
            resource_policy,
            predicate_version,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the consecutive campaign ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        self.ordinal
    }
    /// Returns the full-range generation seed.
    #[must_use]
    pub const fn seed(&self) -> CampaignFullRangeU64 {
        self.seed
    }
    /// Returns the generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }
    /// Returns the closed RNG identity.
    #[must_use]
    pub const fn rng(&self) -> RngIdentity {
        self.rng
    }
    /// Returns the pinned comparison profile identity.
    #[must_use]
    pub const fn profile_id(&self) -> ProfileId {
        self.profile_id
    }
    /// Returns the bound comparison workload identity.
    #[must_use]
    pub const fn workload_id(&self) -> ComparisonWorkloadId {
        self.workload_id
    }
    /// Returns the generated fixture identity.
    #[must_use]
    pub const fn fixture_id(&self) -> FixtureId {
        self.fixture_id
    }
    /// Returns the canonical scenario digest.
    #[must_use]
    pub const fn scenario_digest(&self) -> BlobDigest {
        self.scenario_digest
    }
    /// Returns the choice-sequence digest.
    #[must_use]
    pub const fn choice_sequence_digest(&self) -> BlobDigest {
        self.choice_sequence_digest
    }
    /// Returns the adapter/build/execution identity triple.
    #[must_use]
    pub fn adapter_build_execution(&self) -> &AdapterBuildExecutionId {
        &self.adapter_build_execution
    }
    /// Returns the build-independent common compute-path identity.
    #[must_use]
    pub const fn compute_path_id(&self) -> ComparisonComputePathId {
        self.compute_path_id
    }
    /// Returns the fault or negative-control assignment fixed before execution.
    #[must_use]
    pub const fn fault_assignment(&self) -> FaultAssignment {
        self.fault_assignment
    }
    /// Returns the expected ground-truth reference, if any.
    #[must_use]
    pub const fn expected_ground_truth(&self) -> Option<ExpectedGroundTruth> {
        self.expected_ground_truth
    }
    /// Returns the structural resource policy.
    #[must_use]
    pub const fn resource_policy(&self) -> ResourcePolicy {
        self.resource_policy
    }
    /// Returns the fixed predicate-version tag.
    #[must_use]
    pub fn predicate_version(&self) -> &PredicateVersionTag {
        &self.predicate_version
    }

    fn from_raw(raw: RawCampaignEntry) -> Result<Self, CampaignManifestError> {
        let ordinal = CampaignFullRangeU64::parse(&raw.ordinal).map(CampaignFullRangeU64::value)?;
        let seed = CampaignFullRangeU64::parse(&raw.seed)?;
        let resource_policy = ResourcePolicy::new(
            raw.resource_policy.wall_time_micros,
            raw.resource_policy.stdout_bytes,
            raw.resource_policy.stderr_bytes,
            raw.resource_policy.frame_bytes,
            raw.resource_policy.blob_bytes,
            raw.resource_policy.temp_bytes,
            raw.resource_policy.cpu_thread_count,
            raw.resource_policy.single_process,
        )?;
        let fault_assignment = match raw.fault_assignment {
            RawFaultAssignment::CleanControl => FaultAssignment::CleanControl,
            RawFaultAssignment::Faulted { kind } => {
                FaultAssignment::Faulted(fault_kind_from_raw(&kind)?)
            }
        };
        let expected_ground_truth = raw.expected_ground_truth.map(ExpectedGroundTruth::new);
        let value = Self {
            ordinal,
            seed,
            rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
            profile_id: raw.profile_id,
            generation: raw.generation,
            workload_id: raw.workload_id,
            fixture_id: raw.fixture_id,
            scenario_digest: raw.scenario_digest,
            choice_sequence_digest: raw.choice_sequence_digest,
            adapter_build_execution: AdapterBuildExecutionId::new(
                raw.adapter_build_execution.adapter,
                raw.adapter_build_execution.evaluator,
                raw.adapter_build_execution.implementation,
                build_identity_from_raw(&raw.adapter_build_execution.build),
                raw.adapter_build_execution.execution_context_digest,
            )?,
            compute_path_id: raw.compute_path_id,
            fault_assignment,
            expected_ground_truth,
            resource_policy,
            predicate_version: PredicateVersionTag::new(raw.predicate_version)?,
        };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawCampaignEntry {
        RawCampaignEntry {
            ordinal: self.ordinal.to_string(),
            seed: self.seed.value().to_string(),
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            profile_id: self.profile_id,
            workload_id: self.workload_id,
            fixture_id: self.fixture_id,
            scenario_digest: self.scenario_digest,
            choice_sequence_digest: self.choice_sequence_digest,
            adapter_build_execution: RawAdapterBuildExecutionId {
                adapter: self.adapter_build_execution.adapter.as_str().to_owned(),
                evaluator: self.adapter_build_execution.evaluator.as_str().to_owned(),
                implementation: self
                    .adapter_build_execution
                    .implementation
                    .as_str()
                    .to_owned(),
                build: build_identity_to_raw(self.adapter_build_execution.build),
                execution_context_digest: self.adapter_build_execution.execution_context_digest,
            },
            compute_path_id: self.compute_path_id,
            fault_assignment: match self.fault_assignment {
                FaultAssignment::CleanControl => RawFaultAssignment::CleanControl,
                FaultAssignment::Faulted(kind) => RawFaultAssignment::Faulted {
                    kind: fault_kind_to_raw(kind),
                },
            },
            expected_ground_truth: self.expected_ground_truth.map(ExpectedGroundTruth::digest),
            resource_policy: RawResourcePolicy {
                wall_time_micros: self.resource_policy.wall_time_micros,
                stdout_bytes: self.resource_policy.stdout_bytes,
                stderr_bytes: self.resource_policy.stderr_bytes,
                frame_bytes: self.resource_policy.frame_bytes,
                blob_bytes: self.resource_policy.blob_bytes,
                temp_bytes: self.resource_policy.temp_bytes,
                cpu_thread_count: self.resource_policy.cpu_thread_count,
                single_process: self.resource_policy.single_process,
            },
            predicate_version: self.predicate_version.as_str().to_owned(),
        }
    }

    fn validate(&self) -> Result<(), CampaignManifestError> {
        if self.generation.kind != GeneratorKind::SeededChoiceSequence
            || self.generation.version != CAMPAIGN_GENERATOR_VERSION
        {
            return Err(invalid(
                "campaign generation must be seeded_choice_sequence version 0",
            ));
        }
        if self.rng != RngIdentity::CHA_CHA8_RNG_0_9_0 {
            return Err(invalid("campaign RNG must be ChaCha8Rng crate 0.9.0"));
        }
        if self.profile_id != frozen_v0_profile_id()? {
            return Err(invalid(
                "campaign profile_id must be the frozen v0 unavailable-profile identity",
            ));
        }
        Ok(())
    }
}

/// The complete closed campaign manifest.
///
/// Binds the generator/RNG/profile versions, the ordered entries, the
/// denominator rules, the predicate version, and the pinned profile identity.
/// Canonical-JSON round-trippable with `deny_unknown_fields`. Its identity is
/// derived under `inferspec comparison campaign identity v1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignManifest {
    schema: &'static str,
    version: u32,
    generation: GenerationIdentity,
    rng: RngIdentity,
    profile_id: ProfileId,
    predicate_version: PredicateVersionTag,
    denominator: DenominatorRules,
    entries: Vec<CampaignEntry>,
    identity: CampaignManifestId,
}

/// The domain-separated identity of a canonical campaign manifest, derived
/// under `inferspec comparison campaign identity v1` from the manifest's
/// canonical bytes (excluding the identity field itself).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CampaignManifestId([u8; 32]);

impl CampaignManifestId {
    /// Derives the manifest identity from its canonical bytes under the
    /// `inferspec comparison campaign identity v1` domain.
    fn from_canonical_bytes(bytes: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(CAMPAIGN_IDENTITY_DOMAIN);
        hasher.update(bytes);
        Self(*hasher.finalize().as_bytes())
    }

    /// Returns the raw 32-byte identity.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Display for CampaignManifestId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&blake3::Hash::from_bytes(self.0).to_hex())
    }
}

impl CampaignManifest {
    /// Builds and identity-binds one campaign manifest.
    ///
    /// # Errors
    ///
    /// Returns an error when the entry count does not match the denominator's
    /// `expected_slot_count`, the ordinals are noncontiguous, fixture IDs
    /// repeat, the generation/RNG/profile/predicate invariants fail, or the
    /// canonical identity cannot be derived.
    pub fn new(
        generation: GenerationIdentity,
        predicate_version: PredicateVersionTag,
        denominator: DenominatorRules,
        entries: Vec<CampaignEntry>,
    ) -> Result<Self, CampaignManifestError> {
        let mut value = Self {
            schema: CAMPAIGN_MANIFEST_SCHEMA,
            version: CAMPAIGN_MANIFEST_VERSION,
            generation,
            rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
            profile_id: frozen_v0_profile_id()?,
            predicate_version,
            denominator,
            entries,
            identity: CampaignManifestId([0; 32]),
        };
        value.validate_structure()?;
        let bytes = canonical_json::to_vec(&value.to_identity_raw())
            .map_err(CampaignManifestError::from)?;
        value.identity = CampaignManifestId::from_canonical_bytes(&bytes);
        value.validate()?;
        Ok(value)
    }

    /// Returns the fixed schema name.
    #[must_use]
    pub const fn schema(&self) -> &'static str {
        self.schema
    }

    /// Returns the fixed schema version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the generation identity.
    #[must_use]
    pub const fn generation(&self) -> &GenerationIdentity {
        &self.generation
    }

    /// Returns the closed RNG identity.
    #[must_use]
    pub const fn rng(&self) -> RngIdentity {
        self.rng
    }

    /// Returns the pinned comparison profile identity.
    #[must_use]
    pub const fn profile_id(&self) -> ProfileId {
        self.profile_id
    }

    /// Returns the fixed predicate-version tag.
    #[must_use]
    pub fn predicate_version(&self) -> &PredicateVersionTag {
        &self.predicate_version
    }

    /// Returns the structural denominator rules.
    #[must_use]
    pub const fn denominator(&self) -> DenominatorRules {
        self.denominator
    }

    /// Returns all entries in contiguous ordinal order.
    #[must_use]
    pub fn entries(&self) -> &[CampaignEntry] {
        &self.entries
    }

    /// Returns the manifest identity.
    #[must_use]
    pub const fn identity(&self) -> CampaignManifestId {
        self.identity
    }

    /// Parses one exact canonical v0 campaign manifest.
    ///
    /// Canonical verification rejects duplicate, missing, unknown, null,
    /// reordered, and noncanonical fields. Parsing recomputes the identity and
    /// rejects any mismatch.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical JSON, unknown or missing fields,
    /// semantic invariant violations, or a tampered identity.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, CampaignManifestError> {
        canonical_json::verify(bytes)?;
        let raw: RawCampaignManifest = canonical_json::from_slice(bytes)?;
        Self::from_raw(raw)
    }

    /// Serializes this validated manifest as strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if any invariant or identity check fails, or if
    /// canonical serialization fails.
    pub fn canonical_json(&self) -> Result<Vec<u8>, CampaignManifestError> {
        self.validate()?;
        canonical_json::to_vec(&self.to_raw()).map_err(CampaignManifestError::from)
    }

    fn from_raw(raw: RawCampaignManifest) -> Result<Self, CampaignManifestError> {
        if raw.schema != CAMPAIGN_MANIFEST_SCHEMA {
            return Err(invalid(
                "schema must be inferspec.comparison-campaign-manifest",
            ));
        }
        if raw.version != CAMPAIGN_MANIFEST_VERSION {
            return Err(invalid("version must be 0"));
        }
        let rng = raw.rng.into_identity()?;
        let denominator = DenominatorRules::new(
            parse_u64_decimal(
                &raw.denominator.expected_slot_count,
                "denominator.expected_slot_count",
            )?,
            parse_u64_decimal(&raw.denominator.first_ordinal, "denominator.first_ordinal")?,
            parse_u64_decimal(&raw.denominator.last_ordinal, "denominator.last_ordinal")?,
        )?;
        let predicate_version = PredicateVersionTag::new(raw.predicate_version)?;
        let entries: Vec<CampaignEntry> = raw
            .entries
            .into_iter()
            .map(CampaignEntry::from_raw)
            .collect::<Result<Vec<_>, _>>()?;
        let value = Self {
            schema: CAMPAIGN_MANIFEST_SCHEMA,
            version: CAMPAIGN_MANIFEST_VERSION,
            generation: raw.generation,
            rng,
            profile_id: raw.profile_id,
            predicate_version,
            denominator,
            entries,
            identity: raw.identity,
        };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawCampaignManifest {
        RawCampaignManifest {
            schema: self.schema.to_owned(),
            version: self.version,
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            profile_id: self.profile_id,
            predicate_version: self.predicate_version.as_str().to_owned(),
            denominator: RawDenominatorRules {
                expected_slot_count: self.denominator.expected_slot_count.to_string(),
                first_ordinal: self.denominator.first_ordinal.to_string(),
                last_ordinal: self.denominator.last_ordinal.to_string(),
            },
            entries: self.entries.iter().map(CampaignEntry::to_raw).collect(),
            identity: self.identity,
        }
    }

    fn to_identity_raw(&self) -> RawCampaignManifestIdentityInput {
        // The identity is computed over the canonical manifest content
        // *except* the identity field itself, so the digest is not
        // self-referential.
        RawCampaignManifestIdentityInput {
            schema: self.schema.to_owned(),
            version: self.version,
            generation: self.generation.clone(),
            rng: RawRngIdentity::from_identity(self.rng),
            profile_id: self.profile_id,
            predicate_version: self.predicate_version.as_str().to_owned(),
            denominator: RawDenominatorRules {
                expected_slot_count: self.denominator.expected_slot_count.to_string(),
                first_ordinal: self.denominator.first_ordinal.to_string(),
                last_ordinal: self.denominator.last_ordinal.to_string(),
            },
            entries: self.entries.iter().map(CampaignEntry::to_raw).collect(),
        }
    }

    fn validate(&self) -> Result<(), CampaignManifestError> {
        self.validate_structure()?;
        let bytes =
            canonical_json::to_vec(&self.to_identity_raw()).map_err(CampaignManifestError::from)?;
        let expected = CampaignManifestId::from_canonical_bytes(&bytes);
        if self.identity != expected {
            return Err(invalid(
                "campaign identity does not match canonical manifest content",
            ));
        }
        Ok(())
    }

    fn validate_structure(&self) -> Result<(), CampaignManifestError> {
        if self.generation.kind != GeneratorKind::SeededChoiceSequence {
            return Err(invalid("generation.kind must be seeded_choice_sequence"));
        }
        if self.generation.version != CAMPAIGN_GENERATOR_VERSION {
            return Err(invalid("generation.version must be 0"));
        }
        if self.rng != RngIdentity::CHA_CHA8_RNG_0_9_0 {
            return Err(invalid(
                "rng must identify rand_chacha::ChaCha8Rng crate 0.9.0",
            ));
        }
        if self.profile_id != frozen_v0_profile_id()? {
            return Err(invalid(
                "profile_id must be the frozen v0 unavailable-profile identity",
            ));
        }
        if self.entries.is_empty() {
            return Err(invalid("campaign entries must be nonempty"));
        }
        if self.entries.len() > MAX_CAMPAIGN_ENTRIES {
            return Err(invalid(format!(
                "campaign entries must contain at most {MAX_CAMPAIGN_ENTRIES} entries"
            )));
        }
        if self.entries.len() as u64 != self.denominator.expected_slot_count {
            return Err(invalid(
                "entry count must equal denominator.expected_slot_count",
            ));
        }
        let mut fixture_ids = HashSet::with_capacity(self.entries.len());
        for (index, entry) in self.entries.iter().enumerate() {
            let ordinal = u64::try_from(index).map_err(|_| invalid("entry ordinal exceeds u64"))?;
            if entry.ordinal
                != self
                    .denominator
                    .first_ordinal
                    .checked_add(ordinal)
                    .ok_or_else(|| invalid("first_ordinal + index overflows u64"))?
            {
                return Err(invalid(
                    "entry ordinals must be contiguous starting at denominator.first_ordinal",
                ));
            }
            if entry.generation != self.generation {
                return Err(invalid("entry generation must match campaign generation"));
            }
            if entry.rng != self.rng {
                return Err(invalid("entry rng must match campaign rng"));
            }
            if entry.profile_id != self.profile_id {
                return Err(invalid("entry profile_id must match campaign profile_id"));
            }
            if !fixture_ids.insert(entry.fixture_id) {
                return Err(invalid(
                    "fixture IDs must be unique across campaign entries",
                ));
            }
        }
        Ok(())
    }
}

fn parse_u64_decimal(value: &str, field: &str) -> Result<u64, CampaignManifestError> {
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

/// Returns the frozen v0 comparison-profile identity, computing it once from
/// the frozen canonical bytes constant and caching it.
fn frozen_v0_profile_id() -> Result<ProfileId, CampaignManifestError> {
    FROZEN_V0_COMPARISON_PROFILE_ID
        .get_or_init(|| {
            ProfileId::from_canonical_bytes(FROZEN_V0_COMPARISON_PROFILE_BYTES)
                .map_err(CampaignManifestError::from)
        })
        .copied()
}

/// A tiny once-cell cache for the frozen profile identity. This avoids
/// re-deriving the BLAKE3 identity on every manifest construction; the result
/// is deterministic and immutable. It is not a general cache and holds exactly
/// one value.
mod once_cell_cache {
    use std::sync::OnceLock;

    pub struct Cached<T>(OnceLock<T>);

    impl<T> Cached<T> {
        pub const fn new() -> Self {
            Self(OnceLock::new())
        }

        pub fn get_or_init<F, E>(&self, init: F) -> Result<&T, E>
        where
            F: FnOnce() -> Result<T, E>,
        {
            if let Some(value) = self.0.get() {
                return Ok(value);
            }
            let value = init()?;
            // Race-safe: a concurrent initializer may have stored first; either
            // stored value is byte-identical (deterministic derivation), so we
            // return whichever won the race.
            Ok(self.0.get_or_init(|| value))
        }
    }
}

// Serialize/Deserialize impls for the carrier types that store non-serde types.

impl serde::Serialize for CampaignIdentifier {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for CampaignIdentifier {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        CampaignIdentifier::parse(value).map_err(serde::de::Error::custom)
    }
}

impl serde::Serialize for CampaignFullRangeU64 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0.to_string())
    }
}

impl<'de> serde::Deserialize<'de> for CampaignFullRangeU64 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        CampaignFullRangeU64::parse(&value).map_err(serde::de::Error::custom)
    }
}

impl serde::Serialize for PredicateVersionTag {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for PredicateVersionTag {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        PredicateVersionTag::new(value).map_err(serde::de::Error::custom)
    }
}

impl serde::Serialize for ResourcePolicy {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for ResourcePolicy {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawResourcePolicy::deserialize(deserializer)?;
        ResourcePolicy::new(
            raw.wall_time_micros,
            raw.stdout_bytes,
            raw.stderr_bytes,
            raw.frame_bytes,
            raw.blob_bytes,
            raw.temp_bytes,
            raw.cpu_thread_count,
            raw.single_process,
        )
        .map_err(serde::de::Error::custom)
    }
}

impl ResourcePolicy {
    fn to_raw(self) -> RawResourcePolicy {
        RawResourcePolicy {
            wall_time_micros: self.wall_time_micros,
            stdout_bytes: self.stdout_bytes,
            stderr_bytes: self.stderr_bytes,
            frame_bytes: self.frame_bytes,
            blob_bytes: self.blob_bytes,
            temp_bytes: self.temp_bytes,
            cpu_thread_count: self.cpu_thread_count,
            single_process: self.single_process,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawResourcePolicy {
    wall_time_micros: u64,
    stdout_bytes: u64,
    stderr_bytes: u64,
    frame_bytes: u64,
    blob_bytes: u64,
    temp_bytes: u64,
    cpu_thread_count: u32,
    single_process: bool,
}

impl serde::Serialize for AdapterBuildExecutionId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for AdapterBuildExecutionId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawAdapterBuildExecutionId::deserialize(deserializer)?;
        AdapterBuildExecutionId::new(
            raw.adapter,
            raw.evaluator,
            raw.implementation,
            build_identity_from_raw(&raw.build),
            raw.execution_context_digest,
        )
        .map_err(serde::de::Error::custom)
    }
}

impl AdapterBuildExecutionId {
    fn to_raw(&self) -> RawAdapterBuildExecutionId {
        RawAdapterBuildExecutionId {
            adapter: self.adapter.as_str().to_owned(),
            evaluator: self.evaluator.as_str().to_owned(),
            implementation: self.implementation.as_str().to_owned(),
            build: build_identity_to_raw(self.build),
            execution_context_digest: self.execution_context_digest,
        }
    }
}

/// A local serde adapter for [`BuildIdentity`], mapping to/from its public
/// constructors. This reuses [`BuildIdentity`] as the storage type; it is not a
/// new identity type (it carries only an ordinary [`BlobDigest`] and a
/// [`UnavailableReason`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum RawBuildIdentityState {
    /// A reviewed recorded build/closure identity.
    Recorded { digest: BlobDigest },
    /// A typed unavailable build identity.
    Unavailable { reason: UnavailableReason },
}

fn build_identity_to_raw(value: BuildIdentity) -> RawBuildIdentityState {
    match value {
        BuildIdentity::Recorded { digest } => RawBuildIdentityState::Recorded { digest },
        BuildIdentity::Unavailable { reason } => RawBuildIdentityState::Unavailable { reason },
    }
}

fn build_identity_from_raw(raw: &RawBuildIdentityState) -> BuildIdentity {
    match raw {
        RawBuildIdentityState::Recorded { digest } => BuildIdentity::recorded(*digest),
        RawBuildIdentityState::Unavailable { reason } => BuildIdentity::unavailable(*reason),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAdapterBuildExecutionId {
    adapter: String,
    evaluator: String,
    implementation: String,
    build: RawBuildIdentityState,
    execution_context_digest: BlobDigest,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum RawFaultAssignment {
    CleanControl,
    Faulted { kind: String },
}

/// Maps a [`SemanticFaultKind`] to its canonical wire string.
fn fault_kind_to_raw(kind: SemanticFaultKind) -> String {
    kind.as_str().to_owned()
}

/// Parses a canonical fault-kind wire string back into a [`SemanticFaultKind`].
fn fault_kind_from_raw(raw: &str) -> Result<SemanticFaultKind, CampaignManifestError> {
    for kind in [
        SemanticFaultKind::RopePosition,
        SemanticFaultKind::WeightTransposition,
        SemanticFaultKind::KvKeyPositionAdvance,
        SemanticFaultKind::MlpOutputContributionOmission,
        SemanticFaultKind::AttentionSelfOnlyMask,
    ] {
        if kind.as_str() == raw {
            return Ok(kind);
        }
    }
    Err(invalid(
        "fault_assignment kind is not a closed v0 semantic fault kind",
    ))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCampaignEntry {
    ordinal: String,
    seed: String,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    profile_id: ProfileId,
    workload_id: ComparisonWorkloadId,
    fixture_id: FixtureId,
    scenario_digest: BlobDigest,
    choice_sequence_digest: BlobDigest,
    adapter_build_execution: RawAdapterBuildExecutionId,
    compute_path_id: ComparisonComputePathId,
    fault_assignment: RawFaultAssignment,
    expected_ground_truth: Option<BlobDigest>,
    resource_policy: RawResourcePolicy,
    predicate_version: String,
}

impl serde::Serialize for CampaignEntry {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for CampaignEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawCampaignEntry::deserialize(deserializer)?;
        CampaignEntry::from_raw(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCampaignManifest {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    profile_id: ProfileId,
    predicate_version: String,
    denominator: RawDenominatorRules,
    entries: Vec<RawCampaignEntry>,
    identity: CampaignManifestId,
}

#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
struct RawCampaignManifestIdentityInput {
    schema: String,
    version: u32,
    generation: GenerationIdentity,
    rng: RawRngIdentity,
    profile_id: ProfileId,
    predicate_version: String,
    denominator: RawDenominatorRules,
    entries: Vec<RawCampaignEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDenominatorRules {
    expected_slot_count: String,
    first_ordinal: String,
    last_ordinal: String,
}

impl serde::Serialize for CampaignManifestId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for CampaignManifestId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        parse_manifest_id(&value).map_err(serde::de::Error::custom)
    }
}

fn parse_manifest_id(value: &str) -> Result<CampaignManifestId, CampaignManifestError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(invalid(
            "campaign identity must be 64 lowercase hex characters",
        ));
    }
    let hash =
        blake3::Hash::from_hex(value).map_err(|_| invalid("invalid campaign identity hex"))?;
    Ok(CampaignManifestId(*hash.as_bytes()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

    fn into_identity(self) -> Result<RngIdentity, CampaignManifestError> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(n: u8) -> BlobDigest {
        BlobDigest::digest(&[n])
    }

    fn profile() -> ProfileId {
        frozen_v0_profile_id().unwrap()
    }

    fn workload_id(n: u8) -> ComparisonWorkloadId {
        ComparisonWorkloadId::from_canonical_bytes(
            canonical_json::to_vec(&serde_json::json!({"w": n}))
                .unwrap()
                .as_slice(),
        )
        .unwrap()
    }

    fn compute_path_id(n: u8) -> ComparisonComputePathId {
        ComparisonComputePathId::from_canonical_bytes(
            canonical_json::to_vec(&serde_json::json!({"p": n}))
                .unwrap()
                .as_slice(),
        )
        .unwrap()
    }

    fn fixture_id(n: u8) -> FixtureId {
        FixtureId::from_canonical_bytes(
            canonical_json::to_vec(&serde_json::json!({"f": n}))
                .unwrap()
                .as_slice(),
        )
        .unwrap()
    }

    fn generation() -> GenerationIdentity {
        GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: digest(0),
        }
    }

    fn adapter_build_exec(n: u8) -> AdapterBuildExecutionId {
        AdapterBuildExecutionId::new(
            "inferspec.reference.v0",
            "scalar-f64-rne",
            "libm-0.2.16",
            BuildIdentity::recorded(digest(n)),
            digest(n),
        )
        .unwrap()
    }

    fn resource_policy() -> ResourcePolicy {
        ResourcePolicy::new(
            4_000_000, 131_072, 32_768, 32_768, 4_194_304, 4_194_304, 1, true,
        )
        .unwrap()
    }

    fn entry(ordinal: u64, n: u8) -> CampaignEntry {
        CampaignEntry::new(
            ordinal,
            CampaignFullRangeU64::new(ordinal),
            generation(),
            workload_id(n),
            fixture_id(n),
            digest(n),
            digest(n.wrapping_add(1)),
            adapter_build_exec(n),
            compute_path_id(n),
            FaultAssignment::CleanControl,
            None,
            resource_policy(),
            PredicateVersionTag::new("predicate.v0").unwrap(),
        )
        .unwrap()
    }

    fn manifest(slot_count: u64) -> CampaignManifest {
        let entries: Vec<CampaignEntry> = (0..slot_count)
            .map(|ordinal| {
                let n = u8::try_from(ordinal).expect("test slot count fits u8");
                entry(ordinal, n)
            })
            .collect();
        let denominator = DenominatorRules::new(slot_count, 0, slot_count - 1).unwrap();
        CampaignManifest::new(
            generation(),
            PredicateVersionTag::new("predicate.v0").unwrap(),
            denominator,
            entries,
        )
        .unwrap()
    }

    #[test]
    fn frozen_profile_id_matches_accepted_constant() {
        // The frozen v0 comparison-profile identity must be the exact accepted
        // constant from the F-10 successor record.
        assert_eq!(
            profile().to_string(),
            "66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c"
        );
    }

    #[test]
    fn manifest_round_trips_canonical_json() {
        let m = manifest(3);
        let json = m.canonical_json().unwrap();
        let restored = CampaignManifest::from_canonical_json(&json).unwrap();
        assert_eq!(m, restored);
    }

    #[test]
    fn manifest_identity_is_stable_across_constructions() {
        let a = manifest(3);
        let b = manifest(3);
        assert_eq!(a.identity(), b.identity());
    }

    #[test]
    fn wrong_slot_count_is_rejected() {
        // Denominator says 3 slots but only 2 entries are supplied.
        let entries = vec![entry(0, 0), entry(1, 1)];
        let denominator = DenominatorRules::new(3, 0, 2).unwrap();
        let err = CampaignManifest::new(
            generation(),
            PredicateVersionTag::new("predicate.v0").unwrap(),
            denominator,
            entries,
        )
        .unwrap_err();
        assert!(matches!(err, CampaignManifestError::Invalid(_)));
    }

    #[test]
    fn denominator_rules_reject_inconsistent_ordinal_range() {
        // last_ordinal must equal first + count - 1; here it does not.
        assert!(DenominatorRules::new(3, 0, 5).is_err());
        assert!(DenominatorRules::new(0, 0, 0).is_err());
    }

    #[test]
    fn noncontiguous_ordinals_are_rejected() {
        let entries = vec![entry(0, 0), entry(2, 2)];
        let denominator = DenominatorRules::new(2, 0, 1).unwrap();
        assert!(
            CampaignManifest::new(
                generation(),
                PredicateVersionTag::new("predicate.v0").unwrap(),
                denominator,
                entries,
            )
            .is_err()
        );
    }

    #[test]
    fn repeated_fixture_ids_are_rejected() {
        let entries = vec![entry(0, 0), entry(1, 0)];
        let denominator = DenominatorRules::new(2, 0, 1).unwrap();
        assert!(
            CampaignManifest::new(
                generation(),
                PredicateVersionTag::new("predicate.v0").unwrap(),
                denominator,
                entries,
            )
            .is_err()
        );
    }

    #[test]
    fn mutated_profile_binding_is_rejected() {
        let m = manifest(2);
        let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
        // Mutate the top-level pinned profile_id to an arbitrary value.
        let original = profile().to_string();
        let fake = "0".repeat(64);
        json = json.replace(original.as_str(), fake.as_str());
        assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
    }

    #[test]
    fn injected_unknown_field_is_rejected() {
        let m = manifest(2);
        let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
        json = json.replace("\"schema\"", "\"threshold\":1e-9,\"schema\"");
        assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
    }

    #[test]
    fn tampered_identity_is_rejected() {
        let m = manifest(2);
        let mut json = String::from_utf8(m.canonical_json().unwrap()).unwrap();
        // Mutate the embedded identity field; the recomputed identity will not
        // match.
        let id = m.identity().to_string();
        let fake = "f".repeat(64);
        json = json.replace(id.as_str(), fake.as_str());
        assert!(CampaignManifest::from_canonical_json(json.as_bytes()).is_err());
    }

    #[test]
    fn wrong_generation_is_rejected() {
        let mut bad_generation = generation();
        bad_generation.version = 1;
        assert!(
            CampaignEntry::new(
                0,
                CampaignFullRangeU64::new(0),
                bad_generation,
                workload_id(0),
                fixture_id(0),
                digest(0),
                digest(1),
                adapter_build_exec(0),
                compute_path_id(0),
                FaultAssignment::CleanControl,
                None,
                resource_policy(),
                PredicateVersionTag::new("predicate.v0").unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn resource_policy_rejects_zero_ceiling() {
        assert!(ResourcePolicy::new(0, 1, 1, 1, 1, 1, 1, true).is_err());
        assert!(ResourcePolicy::new(1, 0, 1, 1, 1, 1, 1, true).is_err());
        assert!(ResourcePolicy::new(1, 1, 1, 1, 1, 1, 1, true).is_ok());
    }

    #[test]
    fn faulted_assignment_round_trips() {
        let e = CampaignEntry::new(
            0,
            CampaignFullRangeU64::new(0),
            generation(),
            workload_id(0),
            fixture_id(0),
            digest(0),
            digest(1),
            adapter_build_exec(0),
            compute_path_id(0),
            FaultAssignment::Faulted(SemanticFaultKind::RopePosition),
            Some(ExpectedGroundTruth::new(digest(9))),
            resource_policy(),
            PredicateVersionTag::new("predicate.v0").unwrap(),
        )
        .unwrap();
        let m = CampaignManifest::new(
            generation(),
            PredicateVersionTag::new("predicate.v0").unwrap(),
            DenominatorRules::new(1, 0, 0).unwrap(),
            vec![e],
        )
        .unwrap();
        let json = m.canonical_json().unwrap();
        let restored = CampaignManifest::from_canonical_json(&json).unwrap();
        assert_eq!(m, restored);
        assert!(matches!(
            restored.entries()[0].fault_assignment(),
            FaultAssignment::Faulted(SemanticFaultKind::RopePosition)
        ));
    }
}
