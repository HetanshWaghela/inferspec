//! Schema-only carrier for the trusted-replay private-copy result (WP-06).
//!
//! [`ReplayResult`] is a *result carrier*, not a verdict. It deliberately
//! exposes no `pass`/`fail`/`equivalent` outcome and no threshold or policy
//! surface: the replay mechanism only reports whether a reviewed executable,
//! run over an admitted private copy of a fixture, produced a normalized run
//! whose [`RunId`] can be compared for equality. Any attempt to add a
//! verdict-shaped variant must be rejected at review time.
//!
//! The carrier is closed: every field is constructed through typed builders
//! and the JSON form uses `deny_unknown_fields`, so an attacker cannot inject
//! policy by editing a stored result. The closed-category enums below are the
//! only reasons the mechanism may emit.

use crate::BlobDigest;
use crate::execution_provenance::ReviewedProfileId;
use crate::identity::{FixtureId, ProfileId, RunId};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A replay outcome that carries a normalized run id and an admitting context.
///
/// This is the only success-shaped variant; it never states that two runs are
/// *equivalent*, only that both produced the same canonical [`RunId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplaySuccess {
    fixture_id: FixtureId,
    reviewed_executable: ReviewedExecutableId,
    run_id: RunId,
    context: RepeatabilityContext,
}

impl ReplaySuccess {
    /// Returns the fixture that was replayed.
    #[must_use]
    pub fn fixture_id(&self) -> &FixtureId {
        &self.fixture_id
    }

    /// Returns the reviewed executable identifier that produced this run.
    #[must_use]
    pub fn reviewed_executable(&self) -> &ReviewedExecutableId {
        &self.reviewed_executable
    }

    /// Returns the canonical run id of the replayed run.
    #[must_use]
    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }

    /// Returns the repeatability context bound to this replay.
    #[must_use]
    pub fn context(&self) -> &RepeatabilityContext {
        &self.context
    }
}

/// A closed set of reasons a replay could not produce a normalized run.
///
/// No variant asserts equivalence or a verdict; each names a typed, closed
/// failure mode of the replay mechanism.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReplayNoVerdict {
    /// The fixture could not be admitted against the reviewed profile.
    FixtureUnadmitted {
        /// The closed admission failure category.
        category: FixtureAdmissionCategory,
    },
    /// The resolved executable is not on the reviewed-executable allowlist.
    ExecutableNotReviewed,
    /// The admitted fixture failed re-verification before execution.
    FixtureReverifyFailed,
    /// The reviewed adapter run failed with a stable runner failure.
    RunFailure {
        /// The closed runner-failure category.
        category: ReplayRunCategory,
    },
    /// The adapter produced partial canonical output that cannot be normalized.
    PartialCanonicalOutput,
    /// Normalization failed with a stable normalize error.
    NormalizationFailed {
        /// The closed normalization-failure category.
        category: ReplayNormalizeCategory,
    },
}

/// Closed categories for fixture admission failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum FixtureAdmissionCategory {
    /// The fixture's execution provenance was missing or malformed.
    MalformedProvenance,
    /// The fixture's reviewed profile id did not match the requested executable.
    ProfileMismatch,
}

/// Closed categories for runner failures during replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ReplayRunCategory {
    /// The adapter process could not be spawned.
    Spawn,
    /// A requested containment property was unavailable.
    ContainmentUnavailable,
    /// The adapter exceeded the wall-clock ceiling.
    Timeout,
    /// A bounded output channel exceeded its ceiling.
    OutputLimit,
    /// The private temporary area exceeded its ceiling.
    TempLimit,
    /// Temporary-area preparation or monitoring failed.
    Temp,
    /// The fixture changed identity before execution.
    Fixture,
    /// The adapter exited unsuccessfully or was killed.
    Crash,
    /// The adapter returned malformed protocol output.
    Malformed,
    /// The adapter ended after a valid nonterminal protocol prefix.
    Partial,
    /// The adapter returned a typed terminal error.
    Adapter,
    /// Blob output exceeded its ceiling or failed verification.
    Blob,
    /// The private run directory could not be removed.
    Cleanup,
}

/// Closed categories for normalization failures during replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ReplayNormalizeCategory {
    /// The case spec could not be resolved from the fixture.
    CaseResolution,
    /// The normalized inventory was empty or inconsistent.
    Inventory,
    /// The run extent could not be bounded.
    Extent,
    /// Another stable normalization failure occurred.
    Other,
}

/// The outcome of one trusted replay: either a normalized run was produced or
/// a closed no-verdict reason was recorded.
///
/// This is a *result carrier*: it never states that two runs are equivalent or
/// that a replay passed/failed. Consumers compare [`ReplaySuccess::run_id`]
/// values for equality; this type performs no such comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ReplayOutcome {
    /// A normalized run was produced and can be compared by run id.
    Success(ReplaySuccess),
    /// A closed no-verdict reason was recorded; no run id is available.
    NoVerdict(ReplayNoVerdict),
}

impl ReplayOutcome {
    /// Returns the success payload if this outcome is `Success`.
    #[must_use]
    pub fn as_success(&self) -> Option<&ReplaySuccess> {
        match self {
            ReplayOutcome::Success(success) => Some(success),
            ReplayOutcome::NoVerdict(_) => None,
        }
    }

    /// Returns the no-verdict reason if this outcome is `NoVerdict`.
    #[must_use]
    pub fn as_no_verdict(&self) -> Option<&ReplayNoVerdict> {
        match self {
            ReplayOutcome::NoVerdict(reason) => Some(reason),
            ReplayOutcome::Success(_) => None,
        }
    }
}

/// The complete trusted-replay result carrier.
///
/// Schema-valid, canonical-JSON round-trippable, and closed against verdict
/// injection. Construct through [`ReplayResult::success`] or
/// [`ReplayResult::no_verdict`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayResult {
    schema_version: String,
    fixture_id: FixtureId,
    reviewed_executable: ReviewedExecutableId,
    outcome: ReplayOutcome,
    context: RepeatabilityContext,
}

impl ReplayResult {
    /// The schema version carried by every replay result.
    pub const SCHEMA_VERSION: &'static str = "inferspec.replay.v0";

    /// Builds a successful replay result carrying the normalized run id.
    ///
    /// # Errors
    ///
    /// Returns [`ReplayResultError`] if the carrier cannot be constructed.
    pub fn success(
        fixture_id: FixtureId,
        reviewed_executable: ReviewedExecutableId,
        run_id: RunId,
        context: RepeatabilityContext,
    ) -> Result<Self, ReplayResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            fixture_id,
            outcome: ReplayOutcome::Success(ReplaySuccess {
                fixture_id,
                reviewed_executable: reviewed_executable.clone(),
                run_id,
                context: context.clone(),
            }),
            reviewed_executable,
            context,
        })
    }

    /// Builds a no-verdict replay result carrying a closed failure reason.
    ///
    /// # Errors
    ///
    /// Returns [`ReplayResultError`] if the carrier cannot be constructed.
    pub fn no_verdict(
        fixture_id: FixtureId,
        reviewed_executable: ReviewedExecutableId,
        reason: ReplayNoVerdict,
        context: RepeatabilityContext,
    ) -> Result<Self, ReplayResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            fixture_id,
            reviewed_executable,
            outcome: ReplayOutcome::NoVerdict(reason),
            context,
        })
    }

    /// Returns the fixture id this result pertains to.
    #[must_use]
    pub fn fixture_id(&self) -> &FixtureId {
        &self.fixture_id
    }

    /// Returns the reviewed executable identifier.
    #[must_use]
    pub fn reviewed_executable(&self) -> &ReviewedExecutableId {
        &self.reviewed_executable
    }

    /// Returns the replay outcome.
    #[must_use]
    pub fn outcome(&self) -> &ReplayOutcome {
        &self.outcome
    }

    /// Returns the repeatability context bound to this result.
    #[must_use]
    pub fn context(&self) -> &RepeatabilityContext {
        &self.context
    }

    /// Serializes this result to canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`ReplayResultError`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<Vec<u8>, ReplayResultError> {
        // Use the strict RFC-8785 canonical serializer so the carrier's bytes
        // are byte-identical across implementations (the project-wide canonical
        // serialization invariant). `serde_json::to_vec_pretty` would round-trip
        // through this carrier's own parser but is not RFC-8785 and is not
        // stable across implementations.
        crate::canonical_json::to_vec(self)
            .map_err(|error| ReplayResultError::Serialization(error.to_string()))
    }

    /// Parses a result from canonical JSON, rejecting unknown fields.
    ///
    /// # Errors
    ///
    /// Returns [`ReplayResultError`] if the input is not a valid carrier.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, ReplayResultError> {
        // Strict RFC-8785 parse with `deny_unknown_fields` enforced by serde.
        // `canonical_json::from_slice` rejects non-canonical bytes, duplicate
        // keys, and out-of-range integers before serde's `deny_unknown_fields`.
        crate::canonical_json::from_slice(bytes)
            .map_err(|error| ReplayResultError::Deserialization(error.to_string()))
    }
}

/// The context that binds a replay's repeatability: the reviewed profile id and
/// the provenance requirements digest under which the normalized run was
/// produced. Environment and dispatch aggregates are functionally determined
/// by the reviewed profile, so they are not stored separately on the carrier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepeatabilityContext {
    profile_id: ProfileId,
    requirements_digest: BlobDigest,
}

impl RepeatabilityContext {
    /// Builds a repeatability context from its binding components.
    #[must_use]
    pub const fn new(profile_id: ProfileId, requirements_digest: BlobDigest) -> Self {
        Self {
            profile_id,
            requirements_digest,
        }
    }

    /// Returns the reviewed profile id bound to this replay.
    #[must_use]
    pub const fn profile_id(&self) -> ProfileId {
        self.profile_id
    }

    /// Returns the provenance requirements digest bound to this replay.
    #[must_use]
    pub const fn requirements_digest(&self) -> BlobDigest {
        self.requirements_digest
    }
}

/// A reviewed-executable identifier: the reviewed profile id plus the resolved
/// on-disk executable path used for the private-copy run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewedExecutableId {
    profile_id: ReviewedProfileId,
    executable_path: String,
}

impl ReviewedExecutableId {
    /// Builds a reviewed-executable identifier.
    #[must_use]
    pub fn new(profile_id: ReviewedProfileId, executable_path: String) -> Self {
        Self {
            profile_id,
            executable_path,
        }
    }

    /// Returns the reviewed profile id.
    #[must_use]
    pub fn profile_id(&self) -> &ReviewedProfileId {
        &self.profile_id
    }

    /// Returns the resolved executable path as a string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.executable_path
    }
}

/// Construction or (de)serialization failure for a [`ReplayResult`] carrier.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReplayResultError {
    /// Canonical JSON serialization failed.
    #[error("replay result serialization failed")]
    Serialization(String),
    /// Canonical JSON deserialization failed or rejected unknown fields.
    #[error("replay result deserialization failed")]
    Deserialization(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_context() -> RepeatabilityContext {
        RepeatabilityContext::new(
            ProfileId::from_canonical_bytes(b"\"profile-a\"").unwrap(),
            BlobDigest::digest(b"requirements"),
        )
    }

    fn sample_fixture_id() -> FixtureId {
        FixtureId::from_canonical_bytes(
            b"\"fix-0000000000000000000000000000000000000000000000000000000000000000\"",
        )
        .unwrap()
    }

    fn sample_executable() -> ReviewedExecutableId {
        ReviewedExecutableId::new(
            ReviewedProfileId::parse("reference.scalar.v0").unwrap(),
            "/bin/true".to_owned(),
        )
    }

    fn sample_run_id() -> RunId {
        RunId::from_canonical_bytes(
            b"\"run-9999999999999999999999999999999999999999999999999999999999999999\"",
        )
        .unwrap()
    }

    #[test]
    fn success_round_trips_canonical_json() {
        let result = ReplayResult::success(
            sample_fixture_id(),
            sample_executable(),
            sample_run_id(),
            sample_context(),
        )
        .unwrap();
        let json = result.to_canonical_json().unwrap();
        let restored = ReplayResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
    }

    #[test]
    fn no_verdict_round_trips_canonical_json() {
        let result = ReplayResult::no_verdict(
            sample_fixture_id(),
            sample_executable(),
            ReplayNoVerdict::ExecutableNotReviewed,
            sample_context(),
        )
        .unwrap();
        let json = result.to_canonical_json().unwrap();
        let restored = ReplayResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
    }

    #[test]
    fn no_verdict_with_admission_category_round_trips() {
        let result = ReplayResult::no_verdict(
            sample_fixture_id(),
            sample_executable(),
            ReplayNoVerdict::FixtureUnadmitted {
                category: FixtureAdmissionCategory::MalformedProvenance,
            },
            sample_context(),
        )
        .unwrap();
        let json = result.to_canonical_json().unwrap();
        let restored = ReplayResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
    }

    #[test]
    fn carrier_rejects_unknown_fields() {
        let result = ReplayResult::no_verdict(
            sample_fixture_id(),
            sample_executable(),
            ReplayNoVerdict::ExecutableNotReviewed,
            sample_context(),
        )
        .unwrap();
        let mut json = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
        // Inject a verdict-shaped field; deny_unknown_fields must reject it.
        json = json.replace(
            "\"schema_version\"",
            "\"verdict\":\"pass\",\"schema_version\"",
        );
        assert!(ReplayResult::from_canonical_json(json.as_bytes()).is_err());
    }

    #[test]
    fn carrier_does_not_expose_verdict_language() {
        let result = ReplayResult::success(
            sample_fixture_id(),
            sample_executable(),
            sample_run_id(),
            sample_context(),
        )
        .unwrap();
        let json = result.to_canonical_json().unwrap();
        let text = std::str::from_utf8(&json).unwrap();
        assert!(text.contains("\"success\""));
        for forbidden in [
            "verdict",
            "threshold",
            "policy",
            "\"pass\"",
            "\"fail\"",
            "equivalent",
        ] {
            assert!(
                !text.contains(forbidden),
                "carrier must not expose {forbidden}"
            );
        }
    }

    #[test]
    fn run_id_is_exposed_for_equality_comparison() {
        let success = ReplaySuccess {
            fixture_id: sample_fixture_id(),
            reviewed_executable: sample_executable(),
            run_id: sample_run_id(),
            context: sample_context(),
        };
        let outcome = ReplayOutcome::Success(success.clone());
        let other = ReplayOutcome::Success(success);
        assert_eq!(outcome, other);
    }
}
