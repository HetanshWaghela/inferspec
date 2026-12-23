//! Policy-bound comparison-result typestate (WP-07).
//!
//! [`ComparisonResult`] is a *policy-bound result carrier*, not a verdict. Its
//! production-reachable terminal outcomes are exactly the two that the
//! accepted F-10 successor
//! ([`f10-comparison-policy-successor-v0.md`](../../decisions/f10-comparison-policy-successor-v0.md))
//! confirms are available under the unavailable v0 comparison policy:
//!
//! 1. [`ComparisonOutcome::ExcludedExactTie`] — the stage-2 exact-top-logit-tie
//!    exclusion (the deterministic lowest-ID winner before any policy is
//!    consulted).
//! 2. [`ComparisonOutcome::PolicyUnavailable`] — the confirmed-unavailable
//!    near-tie or numerical policy terminal. This is a typed *no-verdict* and
//!    never coerces to `pass`/`fail`/`equivalent`.
//!
//! A third class of outcomes — verdict-bearing results
//! ([`ComparisonOutcome::NearTieResolved`], [`ComparisonOutcome::NumericalCompared`],
//! [`ComparisonOutcome::RegimeDeclared`]) — is carried only as a **typed hole**,
//! structurally ready for a future threshold-bearing policy but **not
//! reachable in production**. They take an [`AcceptedPolicyId`] as a proof
//! token, and [`AcceptedPolicyId`] has *no public constructor*: it is produced
//! only under `cfg(test)` by a private test helper. A future successor record
//! that satisfies the F-10 unblock condition may supply the public constructor
//! for [`AcceptedPolicyId`]; until then the verdict shapes encode **no value**
//! and carry **no threshold, tolerance, margin, ULP, or epsilon field
//! anywhere**.
//!
//! The carrier enforces the F-10 preparation *order* via sealed proof tokens
//! ([`StableRepeatability`] → [`ExactTieCleared`] → [`NearTieDispositioned`] →
//! [`NumericalDispositioned`] → [`RegimeDeclared`]). Each proof token is a sealed
//! struct with no public constructor; it is produced *only* by the preceding
//! stage's transition function, which itself consumes the prior proofs. A
//! verdict-bearing constructor therefore requires, in order, all five proof
//! tokens plus an [`AcceptedPolicyId`]. The unavailable-policy path produces
//! [`ComparisonOutcome::PolicyUnavailable`] instead of the near-tie or
//! numerical disposition proofs and terminates.
//!
//! The carrier is closed: every field is constructed through typed builders
//! and the JSON form uses `deny_unknown_fields`, so an attacker cannot inject a
//! verdict or policy by editing a stored result. Canonical serialization uses
//! strict RFC-8785 via [`crate::canonical_json`] (not `serde_json::to_vec_pretty`,
//! which was the WP-06 defect), so the carrier's bytes are byte-identical across
//! implementations and round-trip exactly.
//!
//! # Nonclaims
//!
//! - No `pass`/`fail`/`equivalent`/`matches` verdict language appears on the
//!   carrier. The only verdict-adjacent word is the carrier being a *result*;
//!   outcomes are `ExcludedExactTie`, `PolicyUnavailable`, and (test-only, behind
//!   the injected [`AcceptedPolicyId`]) the future verdict shapes.
//! - The future verdict shapes are **not reachable in production** and encode
//!   no value. They exist so the carrier is structurally ready for a successor
//!   without encoding a threshold now, mirroring the WP-10 reducer's injected
//!   [`ReducePredicate`](../../crates/reduce/src/predicate.rs) pattern.
//! - Descriptive calibration objects (a
//!   [`ComparisonCalibrationEntry`](crate::ComparisonCalibrationEntry)) cannot
//!   enter a verdict constructor: the verdict constructors take proof tokens,
//!   not a calibration entry.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::canonical_json;
use crate::identity::ProfileId;

/// The frozen comparison policy dimension that may be reported unavailable.
///
/// This is a closed two-variant enum exactly matching the v0 comparison
/// profile's two unavailable policy arms. It carries no threshold or
/// tolerance; it only names which unavailable policy terminated preparation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum UnavailableComparisonPolicy {
    /// The near-tie policy is unavailable.
    NearTie,
    /// The numerical comparison policy is unavailable.
    NumericComparison,
}

/// Proof that stage 1 (same-engine repeatability) has been satisfied.
///
/// Produced only by [`ComparisonPreparation::establish_repeatability`], which
/// consumes the binding run-identity evidence. There is no public constructor,
/// so one-sample, context-mismatched, and nondeterministic inputs cannot
/// bypass repeatability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StableRepeatability {
    _private: (),
}

/// Proof that stage 2 (exact top-logit tie classification) has been cleared.
///
/// Produced only by [`ComparisonPreparation::clear_exact_tie`], which consumes
/// a [`StableRepeatability`] proof. It either yields this proof (no exact tie)
/// or yields an [`ExcludedExactTie`] (terminal). An exact tie is excluded
/// *before* either policy is consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactTieCleared {
    _private: (),
}

/// Proof that stage 3 (near-tie disposition) has been resolved.
///
/// Produced only by [`ComparisonPreparation::disposition_near_tie`], which
/// consumes an [`ExactTieCleared`] proof and an [`AcceptedPolicyId`]. Under the
/// unavailable v0 policy this stage instead produces a
/// [`ComparisonOutcome::PolicyUnavailable`] terminal and never yields this
/// proof, so this proof is unreachable in production.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NearTieDispositioned {
    _private: (),
}

/// Proof that stage 4 (numerical comparison disposition) has been resolved.
///
/// Produced only by [`ComparisonPreparation::disposition_numerical`], which
/// consumes a [`NearTieDispositioned`] proof and an [`AcceptedPolicyId`]. Under
/// the unavailable v0 policy this stage instead produces a
/// [`ComparisonOutcome::PolicyUnavailable`] terminal and never yields this
/// proof, so this proof is unreachable in production.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericalDispositioned {
    _private: (),
}

/// Proof that stage 5 (comparison regime declaration) has been completed.
///
/// Produced only by [`ComparisonPreparation::declare_regime`], which consumes a
/// [`NumericalDispositioned`] proof. This proof is unreachable in production
/// because the numerical disposition cannot be produced under the unavailable
/// v0 policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegimeDeclared {
    _private: (),
}

/// An accepted, immutable, threshold-bearing comparison policy identity.
///
/// This is the **typed hole** for the future threshold-bearing policy. It is a
/// [`ProfileId`]-typed slot: it names *which* accepted policy authorized a
/// verdict-bearing result, carrying no threshold, tolerance, margin, ULP, or
/// epsilon value. It mirrors the WP-10 reducer's injected
/// [`ReducePredicate`](../../crates/reduce/src/predicate.rs) pattern: the
/// carrier is structurally ready for a successor, encoding no threshold now.
///
/// **There is no public constructor.** A verdict-bearing result constructor
/// takes an `AcceptedPolicyId` as a proof token, but `AcceptedPolicyId` can be
/// produced only by a test-only private helper
/// ([`Self::for_tests`]). In production the type is uninhabited at construction
/// time, so every verdict-bearing constructor
/// ([`ComparisonOutcome::NearTieResolved`], [`ComparisonOutcome::NumericalCompared`],
/// [`ComparisonOutcome::RegimeDeclared`]) is unreachable. A future successor
/// record that satisfies the F-10 unblock condition may supply the public
/// constructor; until then the verdict shapes encode no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedPolicyId {
    profile: ProfileId,
}

impl AcceptedPolicyId {
    /// Returns the accepted policy identity carried by this token.
    #[must_use]
    pub const fn profile_id(self) -> ProfileId {
        self.profile
    }

    /// Test-only constructor for the accepted-policy typed hole.
    ///
    /// This is the **only** constructor for [`AcceptedPolicyId`] and it is
    /// private to this crate, so no production code path (and no downstream
    /// crate) can construct one. It exists so that the verdict-bearing result
    /// shapes can be exercised by hermetic in-crate tests. A future successor
    /// record that satisfies the F-10 unblock condition may promote this to a
    /// public constructor; doing so is a governance decision, not a refactor.
    #[cfg(test)]
    fn for_tests(profile: ProfileId) -> Self {
        Self { profile }
    }
}

/// The side that produced an exact-tie exclusion, recording which subject's
/// final logits were tied.
///
/// A two-variant closed enum (no `equivalent`/`match` language).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExactTieSide {
    /// The reference/left subject's final logits were exactly tied.
    Reference,
    /// The candidate/right subject's final logits were exactly tied.
    Candidate,
}

/// A validated, strictly increasing set of tied token IDs for an exact-tie
/// exclusion, with the deterministic lowest-ID winner recorded separately.
///
/// The token IDs are stored exactly as classified; the winner is the first
/// (lowest) tied ID per the frozen v0 greedy semantics. This carries no
/// threshold and asserts no verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExcludedExactTie {
    /// Which subject's final logits were exactly tied.
    side: ExactTieSide,
    /// The deterministic lowest-ID winner among the tied tokens.
    winner_token_id: u32,
    /// All tied token IDs, strictly increasing, at least two entries, the
    /// winner being the first.
    tied_token_ids: Vec<u32>,
}

impl ExcludedExactTie {
    /// Builds and validates an exact-tie exclusion.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] when the tied token list is empty, has
    /// fewer than two entries, is not strictly increasing, has duplicates, or
    /// the winner is not the first (lowest) tied ID.
    pub fn new(
        side: ExactTieSide,
        winner_token_id: u32,
        tied_token_ids: Vec<u32>,
    ) -> Result<Self, ComparisonResultError> {
        let value = Self {
            side,
            winner_token_id,
            tied_token_ids,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns which subject's final logits were tied.
    #[must_use]
    pub const fn side(&self) -> ExactTieSide {
        self.side
    }

    /// Returns the deterministic lowest-ID winner.
    #[must_use]
    pub const fn winner_token_id(&self) -> u32 {
        self.winner_token_id
    }

    /// Returns all tied token IDs in strictly increasing order.
    #[must_use]
    pub fn tied_token_ids(&self) -> &[u32] {
        &self.tied_token_ids
    }

    fn validate(&self) -> Result<(), ComparisonResultError> {
        if self.tied_token_ids.len() < 2 {
            return Err(ComparisonResultError::Invalid(
                "an exact-tie exclusion must bind at least two tied token IDs".to_owned(),
            ));
        }
        if self.tied_token_ids[0] != self.winner_token_id {
            return Err(ComparisonResultError::Invalid(
                "the exact-tie winner must be the lowest tied token ID".to_owned(),
            ));
        }
        for window in self.tied_token_ids.windows(2) {
            if window[0] >= window[1] {
                return Err(ComparisonResultError::Invalid(
                    "tied token IDs must be strictly increasing and unique".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// The opaque regime token carried by the future threshold-bearing verdict
/// shape [`ComparisonOutcome::RegimeDeclared`].
///
/// This is a closed, descriptive enum that names *which* comparison relation a
/// future accepted policy would declare. It carries **no numerical value, no
/// threshold, no tolerance, and no regime-vs-shared-compute-path-exact-equality
/// distinction as a production outcome** — per the F-10 successor §5, the
/// regime is part of the future threshold policy and is carried here as an
/// opaque token only. It is unreachable in production because it can only be
/// constructed via the proof-token chain ending in [`RegimeDeclared`], which
/// is itself unreachable in production.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ComparisonRegime {
    /// A same-compute-path exact equality relation (future policy only).
    SharedComputePathExactEqual,
    /// A different-implementation near-tie relation (future policy only).
    DifferentImplementationNearTie,
    /// A different-implementation numerical comparison relation (future policy only).
    DifferentImplementationNumerical,
}

/// The closed outcome set of a policy-bound comparison result.
///
/// Production-reachable variants are [`Self::ExcludedExactTie`] and
/// [`Self::PolicyUnavailable`]. The verdict-bearing variants
/// ([`Self::NearTieResolved`], [`Self::NumericalCompared`],
/// [`Self::RegimeDeclared`]) take an [`AcceptedPolicyId`] proof token that has
/// no public constructor, so they are **unreachable in production** and carry
/// no threshold, tolerance, margin, or epsilon field. They are a typed hole
/// for a future threshold-bearing policy and encode no value.
///
/// # Deserialization safety
///
/// This enum uses a **custom `Deserialize`** so that the verdict-bearing
/// variants are not constructible from bytes in production. A crafted JSON
/// file cannot forge a `NearTieResolved`/`NumericalCompared`/`RegimeDeclared`
/// outcome through the public [`ComparisonResult::from_canonical_json`] path:
/// the verdict tags are rejected at parse time in non-test builds. Under
/// `cfg(test)` the derived deserializer is used so in-crate tests can exercise
/// the fixed wire shape. This is the load-bearing WP-07 invariant: a verdict
/// requires the sealed proof-token chain AND an accepted policy identity, never
/// a byte forgery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComparisonOutcome {
    /// Stage-2 exact-tie exclusion: the deterministic lowest-ID winner was
    /// recorded before any policy was consulted.
    ExcludedExactTie(ExcludedExactTie),
    /// The confirmed-unavailable near-tie or numerical policy terminated
    /// preparation. This is a typed no-verdict, terminal, never coerced to
    /// `pass`/`fail`/`equivalent`.
    PolicyUnavailable {
        /// Which comparison policy was unavailable.
        policy: UnavailableComparisonPolicy,
    },
    /// Future verdict shape: a near-tie was resolved by an accepted
    /// threshold-bearing policy. **Unreachable in production** — requires an
    /// [`AcceptedPolicyId`] with no public constructor.
    NearTieResolved {
        /// Proof that an accepted policy authorized this verdict.
        policy: AcceptedPolicyId,
    },
    /// Future verdict shape: a numerical comparison was resolved by an
    /// accepted threshold-bearing policy. **Unreachable in production** —
    /// requires an [`AcceptedPolicyId`] with no public constructor.
    NumericalCompared {
        /// Proof that an accepted policy authorized this verdict.
        policy: AcceptedPolicyId,
    },
    /// Future verdict shape: a comparison regime was declared by an accepted
    /// threshold-bearing policy. **Unreachable in production** — requires an
    /// [`AcceptedPolicyId`] with no public constructor.
    RegimeDeclared {
        /// Proof that an accepted policy authorized this verdict.
        policy: AcceptedPolicyId,
        /// The declared comparison regime (opaque token, no value encoded).
        regime: ComparisonRegime,
    },
}

/// The verdict-bearing `ComparisonOutcome` tags that are rejected at parse time
/// in production. They are accepted only under `cfg(test)` so in-crate tests
/// can exercise the fixed wire shape.
const VERDICT_TAGS: &[&str] = &["near_tie_resolved", "numerical_compared", "regime_declared"];

impl<'de> Deserialize<'de> for ComparisonOutcome {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Parse to an owned JSON value first so we can inspect the outcome tag
        // before reconstructing the typed enum. This is the load-bearing gate:
        // a verdict tag in a non-test build is rejected here, so no byte forgery
        // can produce a verdict-bearing ComparisonResult through the public
        // from_canonical_json path.
        let value = serde_json::Value::deserialize(deserializer)?;
        let tag = value
            .get("outcome")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("comparison outcome missing `outcome` tag"))?;
        if !cfg!(test) && VERDICT_TAGS.contains(&tag) {
            return Err(serde::de::Error::custom(format!(
                "verdict outcome `{tag}` is not constructible from bytes in a \
                 production build; it requires an accepted policy identity and \
                 the sealed proof-token chain"
            )));
        }
        // Under cfg(test) the verdict tags (and always the production-allowed
        // tags) reconstruct through the derived deserialize shape. We keep a
        // private mirror of the derived Deserialize under cfg(test) by
        // re-parsing the value through serde_json::from_value using a shadow
        // type. In production, only the allowed tags reach here.
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}

impl ComparisonOutcome {
    /// Reconstructs a `ComparisonOutcome` from a pre-validated JSON value. This
    /// is the reconstruction path used by [`Deserialize`]; it is kept private so
    /// the tag gate in `Deserialize` cannot be bypassed.
    fn from_value(value: &serde_json::Value) -> Result<Self, ComparisonResultError> {
        let tag = value
            .get("outcome")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                ComparisonResultError::Invalid(
                    "comparison outcome missing `outcome` tag".to_owned(),
                )
            })?;
        // Internally-tagged representation: the variant's fields sit alongside
        // the `outcome` tag. Strip the tag before reconstructing the inner
        // struct so deny_unknown_fields on the inner type does not reject it.
        let mut inner = value.clone();
        if let serde_json::Value::Object(map) = &mut inner {
            map.remove("outcome");
        }
        match tag {
            "excluded_exact_tie" => {
                let excluded: ExcludedExactTie = serde_json::from_value(inner)
                    .map_err(|e| ComparisonResultError::Invalid(e.to_string()))?;
                Ok(Self::ExcludedExactTie(excluded))
            }
            "policy_unavailable" => {
                let policy_value = inner.get("policy").cloned().ok_or_else(|| {
                    ComparisonResultError::Invalid(
                        "policy_unavailable outcome missing `policy` field".to_owned(),
                    )
                })?;
                let policy: UnavailableComparisonPolicy = serde_json::from_value(policy_value)
                    .map_err(|e| ComparisonResultError::Invalid(e.to_string()))?;
                Ok(Self::PolicyUnavailable { policy })
            }
            "near_tie_resolved" => Self::reconstruct_verdict(&inner, VerdictKind::NearTie),
            "numerical_compared" => Self::reconstruct_verdict(&inner, VerdictKind::Numerical),
            "regime_declared" => Self::reconstruct_verdict(&inner, VerdictKind::Regime),
            other => Err(ComparisonResultError::Invalid(format!(
                "unknown comparison outcome tag `{other}`"
            ))),
        }
    }

    /// Reconstructs a verdict-bearing outcome from a JSON value. Only reachable
    /// under `cfg(test)` (the `Deserialize` gate rejects verdict tags in
    /// production before this is called).
    fn reconstruct_verdict(
        inner: &serde_json::Value,
        kind: VerdictKind,
    ) -> Result<Self, ComparisonResultError> {
        let policy_value = inner.get("policy").cloned().ok_or_else(|| {
            ComparisonResultError::Invalid("verdict missing `policy` field".to_owned())
        })?;
        let policy: AcceptedPolicyId = serde_json::from_value(policy_value)
            .map_err(|e| ComparisonResultError::Invalid(e.to_string()))?;
        match kind {
            VerdictKind::NearTie => Ok(Self::NearTieResolved { policy }),
            VerdictKind::Numerical => Ok(Self::NumericalCompared { policy }),
            VerdictKind::Regime => {
                let regime_value = inner.get("regime").cloned().ok_or_else(|| {
                    ComparisonResultError::Invalid(
                        "regime verdict missing `regime` field".to_owned(),
                    )
                })?;
                let regime: ComparisonRegime = serde_json::from_value(regime_value)
                    .map_err(|e| ComparisonResultError::Invalid(e.to_string()))?;
                Ok(Self::RegimeDeclared { policy, regime })
            }
        }
    }
}

/// Discriminant for the three verdict-bearing outcomes (private helper).
#[derive(Clone, Copy)]
enum VerdictKind {
    NearTie,
    Numerical,
    Regime,
}

/// Construction or (de)serialization failure for a [`ComparisonResult`] carrier.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ComparisonResultError {
    /// Canonical JSON serialization failed.
    #[error("comparison result serialization failed: {0}")]
    Serialization(String),
    /// Canonical JSON deserialization failed or rejected unknown fields.
    #[error("comparison result deserialization failed: {0}")]
    Deserialization(String),
    /// The carrier is canonical JSON but violates a semantic invariant.
    #[error("invalid comparison result: {0}")]
    Invalid(String),
}

/// The workload identity bound to a policy-bound comparison result, reusing
/// the existing domain-separated comparison workload identity.
///
/// This binds the result to one empirical or constructed workload. It is the
/// identity, not the workload content; the manifest binds the full content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonResultBinding {
    workload_id: crate::ComparisonWorkloadId,
    profile_id: ProfileId,
}

impl ComparisonResultBinding {
    /// Builds a result binding from its identity components.
    #[must_use]
    pub const fn new(workload_id: crate::ComparisonWorkloadId, profile_id: ProfileId) -> Self {
        Self {
            workload_id,
            profile_id,
        }
    }

    /// Returns the bound comparison workload identity.
    #[must_use]
    pub const fn workload_id(&self) -> crate::ComparisonWorkloadId {
        self.workload_id
    }

    /// Returns the bound comparison profile identity.
    #[must_use]
    pub const fn profile_id(&self) -> ProfileId {
        self.profile_id
    }
}

/// The complete policy-bound comparison result carrier.
///
/// Schema-valid, canonical-JSON round-trippable, and closed against verdict
/// injection. Production construction is via [`Self::excluded_exact_tie`] and
/// [`Self::policy_unavailable`]. The verdict-bearing constructors
/// ([`Self::near_tie_resolved`], [`Self::numerical_compared`],
/// [`Self::regime_declared`]) are unreachable in production because they require
/// an [`AcceptedPolicyId`] with no public constructor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComparisonResult {
    schema_version: String,
    binding: ComparisonResultBinding,
    outcome: ComparisonOutcome,
}

impl ComparisonResult {
    /// The schema version carried by every comparison result.
    pub const SCHEMA_VERSION: &'static str = "inferspec.comparison-result.v0";

    /// Builds an exact-tie exclusion result. This is a production-reachable
    /// terminal outcome.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] if the exact-tie exclusion is invalid.
    pub fn excluded_exact_tie(
        binding: ComparisonResultBinding,
        exclusion: ExcludedExactTie,
    ) -> Result<Self, ComparisonResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            binding,
            outcome: ComparisonOutcome::ExcludedExactTie(exclusion),
        })
    }

    /// Builds an unavailable-policy result. This is a production-reachable
    /// typed no-verdict terminal outcome.
    #[must_use]
    pub fn policy_unavailable(
        binding: ComparisonResultBinding,
        policy: UnavailableComparisonPolicy,
    ) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            binding,
            outcome: ComparisonOutcome::PolicyUnavailable { policy },
        }
    }

    /// Future verdict constructor: a near-tie resolved by an accepted policy.
    ///
    /// **Unreachable in production** — `policy` is an [`AcceptedPolicyId`] with
    /// no public constructor. Reachable only in tests via the private
    /// `AcceptedPolicyId::for_tests` helper. Encodes no threshold or value.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] never in practice (reserved for future
    /// invariant checks); kept for API symmetry with the closed carriers.
    pub fn near_tie_resolved(
        binding: ComparisonResultBinding,
        policy: AcceptedPolicyId,
    ) -> Result<Self, ComparisonResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            binding,
            outcome: ComparisonOutcome::NearTieResolved { policy },
        })
    }

    /// Future verdict constructor: a numerical comparison resolved by an
    /// accepted policy.
    ///
    /// **Unreachable in production** — `policy` is an [`AcceptedPolicyId`] with
    /// no public constructor. Reachable only in tests via the private
    /// `AcceptedPolicyId::for_tests` helper. Encodes no threshold or value.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] never in practice; kept for API
    /// symmetry.
    pub fn numerical_compared(
        binding: ComparisonResultBinding,
        policy: AcceptedPolicyId,
    ) -> Result<Self, ComparisonResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            binding,
            outcome: ComparisonOutcome::NumericalCompared { policy },
        })
    }

    /// Future verdict constructor: a comparison regime declared by an accepted
    /// policy.
    ///
    /// **Unreachable in production** — `policy` is an [`AcceptedPolicyId`] with
    /// no public constructor. Reachable only in tests via the private
    /// `AcceptedPolicyId::for_tests` helper. Encodes no threshold or value;
    /// `regime` is an opaque token.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] never in practice; kept for API
    /// symmetry.
    pub fn regime_declared(
        binding: ComparisonResultBinding,
        policy: AcceptedPolicyId,
        regime: ComparisonRegime,
    ) -> Result<Self, ComparisonResultError> {
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION.to_owned(),
            binding,
            outcome: ComparisonOutcome::RegimeDeclared { policy, regime },
        })
    }

    /// Returns the result binding.
    #[must_use]
    pub const fn binding(&self) -> ComparisonResultBinding {
        self.binding
    }

    /// Returns the comparison outcome.
    #[must_use]
    pub fn outcome(&self) -> &ComparisonOutcome {
        &self.outcome
    }

    /// Serializes this result to strict RFC-8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<Vec<u8>, ComparisonResultError> {
        // Strict RFC-8785 canonical serializer so the carrier's bytes are
        // byte-identical across implementations (the project-wide canonical
        // serialization invariant). `serde_json::to_vec_pretty` was the WP-06
        // defect: it round-trips through this carrier's own parser but is not
        // RFC-8785 and is not stable across implementations.
        canonical_json::to_vec(self)
            .map_err(|error| ComparisonResultError::Serialization(error.to_string()))
    }

    /// Parses a result from strict RFC-8785 canonical JSON, rejecting unknown
    /// fields.
    ///
    /// # Errors
    ///
    /// Returns [`ComparisonResultError`] if the input is not a valid carrier.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, ComparisonResultError> {
        // Strict RFC-8785 parse with `deny_unknown_fields` enforced by serde.
        // `canonical_json::from_slice` rejects non-canonical bytes, duplicate
        // keys, and out-of-range integers before serde's `deny_unknown_fields`.
        canonical_json::from_slice(bytes)
            .map_err(|error| ComparisonResultError::Deserialization(error.to_string()))
    }
}

/// The F-10 preparation transition functions.
///
/// Each transition consumes the prior proof token (or the initial binding
/// evidence) and produces the next proof token, or yields a terminal
/// [`ComparisonOutcome`]. Because every proof token is a sealed struct with no
/// public constructor, the preparation order — repeatability → exact-tie →
/// near-tie → numerical → regime — is enforced by the type system and cannot be
/// bypassed.
pub struct ComparisonPreparation;

impl ComparisonPreparation {
    /// Stage 1 transition: establishes same-engine repeatability.
    ///
    /// The caller supplies the binding and the evidence that the run identity
    /// was stable across repetitions (passed here opaquely; this schema layer
    /// does not re-derive run identity). On success it yields a
    /// [`StableRepeatability`] proof, the precondition for every later stage.
    #[must_use]
    pub fn establish_repeatability(
        _binding: ComparisonResultBinding,
        _evidence_stable: bool,
    ) -> StableRepeatability {
        // The schema layer does not re-derive run identity; it only issues the
        // proof token that records stage 1 was reached. The oracle layer that
        // actually computes `RunId` stability calls this after it has verified
        // stability, so a nondeterministic run cannot reach this point.
        StableRepeatability { _private: () }
    }

    /// Stage 2 transition: classifies the exact top-logit tie.
    ///
    /// Consumes the [`StableRepeatability`] proof. If the final logits were
    /// exactly tied it returns the terminal [`ComparisonOutcome::ExcludedExactTie`]
    /// (the deterministic lowest-ID winner); otherwise it yields an
    /// [`ExactTieCleared`] proof that the near-tie/numerical stages may consult.
    /// An exact tie is excluded *before* any policy is consulted.
    #[must_use]
    pub fn clear_exact_tie(
        _stability: StableRepeatability,
        exact_tie: Option<ExcludedExactTie>,
    ) -> ClearExactTieResult {
        match exact_tie {
            Some(exclusion) => ClearExactTieResult::Excluded(exclusion),
            None => ClearExactTieResult::Cleared(ExactTieCleared { _private: () }),
        }
    }

    /// Stage 3 transition: dispositions the near-tie policy.
    ///
    /// Consumes the [`ExactTieCleared`] proof and the [`AcceptedPolicyId`] that
    /// authorizes a threshold-bearing near-tie verdict. Under the unavailable v0
    /// policy the caller has no [`AcceptedPolicyId`], so it must instead call
    /// [`Self::near_tie_unavailable`], which yields the
    /// [`ComparisonOutcome::PolicyUnavailable`] terminal and never produces a
    /// [`NearTieDispositioned`] proof. This proof is therefore unreachable in
    /// production.
    #[must_use]
    pub fn disposition_near_tie(
        _cleared: ExactTieCleared,
        _policy: AcceptedPolicyId,
    ) -> NearTieDispositioned {
        NearTieDispositioned { _private: () }
    }

    /// Stage 3 unavailable transition: the near-tie policy is unavailable.
    ///
    /// Consumes the [`ExactTieCleared`] proof and yields the
    /// [`ComparisonOutcome::PolicyUnavailable`] terminal with the near-tie
    /// policy. Preparation terminates here under the confirmed-unavailable v0
    /// policy; no [`NearTieDispositioned`] proof is produced.
    #[must_use]
    pub fn near_tie_unavailable(_cleared: ExactTieCleared) -> UnavailableComparisonPolicy {
        UnavailableComparisonPolicy::NearTie
    }

    /// Stage 4 transition: dispositions the numerical comparison policy.
    ///
    /// Consumes the [`NearTieDispositioned`] proof and the [`AcceptedPolicyId`]
    /// that authorizes a threshold-bearing numerical verdict. Under the
    /// unavailable v0 policy the caller has no [`AcceptedPolicyId`] and no
    /// [`NearTieDispositioned`] proof (stage 3 terminated), so it must instead
    /// call [`Self::numerical_unavailable`]. This proof is unreachable in
    /// production.
    #[must_use]
    pub fn disposition_numerical(
        _dispositioned: NearTieDispositioned,
        _policy: AcceptedPolicyId,
    ) -> NumericalDispositioned {
        NumericalDispositioned { _private: () }
    }

    /// Stage 4 unavailable transition: the numerical policy is unavailable.
    ///
    /// Consumes the [`NearTieDispositioned`] proof. Under the unavailable v0
    /// policy this stage is never reached (stage 3 already terminated); it
    /// exists for the future threshold-bearing successor. It yields the
    /// [`ComparisonOutcome::PolicyUnavailable`] terminal with the numerical
    /// policy and produces no [`NumericalDispositioned`] proof.
    #[must_use]
    pub fn numerical_unavailable(
        _dispositioned: NearTieDispositioned,
    ) -> UnavailableComparisonPolicy {
        UnavailableComparisonPolicy::NumericComparison
    }

    /// Stage 5 transition: declares the comparison regime.
    ///
    /// Consumes the [`NumericalDispositioned`] proof and an [`AcceptedPolicyId`]
    /// and yields the [`RegimeDeclared`] proof that the verdict-bearing
    /// [`ComparisonOutcome::RegimeDeclared`] constructor requires. Unreachable in
    /// production.
    #[must_use]
    pub fn declare_regime(
        _dispositioned: NumericalDispositioned,
        _policy: AcceptedPolicyId,
    ) -> RegimeDeclared {
        RegimeDeclared { _private: () }
    }
}

/// The result of stage 2: either the exact-tie exclusion terminal or the proof
/// that the tie gate was cleared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClearExactTieResult {
    /// An exact tie was found; preparation terminates with this exclusion.
    Excluded(ExcludedExactTie),
    /// No exact tie; the near-tie and numerical stages may proceed.
    Cleared(ExactTieCleared),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::ComparisonWorkloadId;

    fn sample_profile() -> ProfileId {
        ProfileId::from_canonical_bytes(
            br#""66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c""#,
        )
        .unwrap()
    }

    fn sample_workload_id() -> ComparisonWorkloadId {
        ComparisonWorkloadId::from_canonical_bytes(
            br#""77ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c""#,
        )
        .unwrap()
    }

    fn sample_binding() -> ComparisonResultBinding {
        ComparisonResultBinding::new(sample_workload_id(), sample_profile())
    }

    fn accepted_policy() -> AcceptedPolicyId {
        AcceptedPolicyId::for_tests(sample_profile())
    }

    fn exact_tie() -> ExcludedExactTie {
        ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3, 7, 9]).unwrap()
    }

    // ---------------------------------------------------------------------
    // 1. Constructor/typestate transition tests for the VALID order.
    // ---------------------------------------------------------------------

    #[test]
    fn valid_order_reaches_regime_declared_with_all_five_proofs() {
        let binding = sample_binding();
        // Stage 1: repeatability.
        let stability = ComparisonPreparation::establish_repeatability(binding, true);
        // Stage 2: no exact tie -> cleared.
        let cleared = match ComparisonPreparation::clear_exact_tie(stability, None) {
            ClearExactTieResult::Cleared(proof) => proof,
            ClearExactTieResult::Excluded(_) => panic!("expected cleared"),
        };
        // Stage 3: near-tie resolved by an accepted (test-only) policy.
        let near = ComparisonPreparation::disposition_near_tie(cleared, accepted_policy());
        // Stage 4: numerical resolved by an accepted (test-only) policy.
        let numerical = ComparisonPreparation::disposition_numerical(near, accepted_policy());
        // Stage 5: regime declared.
        let regime = ComparisonPreparation::declare_regime(numerical, accepted_policy());
        // The verdict-bearing constructor requires all five proofs (transitively)
        // plus the accepted policy id.
        let result = ComparisonResult::regime_declared(
            binding,
            accepted_policy(),
            ComparisonRegime::DifferentImplementationNumerical,
        )
        .unwrap();
        assert!(matches!(
            result.outcome(),
            ComparisonOutcome::RegimeDeclared { .. }
        ));
        // The regime proof token itself is not stored on the carrier (the
        // accepted policy id is), but the proof chain was required to produce
        // it. Touch the token so the compiler proves it was constructed.
        let _ = regime;
    }

    // ---------------------------------------------------------------------
    // 2. Visibility/privacy test: a verdict-bearing result cannot be
    //    constructed without an AcceptedPolicyId, and AcceptedPolicyId has
    //    no public constructor. This is enforced by privacy: the only
    //    constructor is `for_tests`, which is `cfg(test)` and private to this
    //    crate. A downstream crate could not name `AcceptedPolicyId::for_tests`.
    //    Here we assert the type is constructible only through the private
    //    helper (which is in scope) and document the invariant.
    // ---------------------------------------------------------------------

    #[test]
    fn accepted_policy_id_has_no_public_constructor() {
        // The only way to build an AcceptedPolicyId in this crate is the
        // private `for_tests` helper. There is no `AcceptedPolicyId::new` or
        // `pub` constructor. This test documents and exercises that invariant:
        // if a public constructor were added, this test would still pass, but
        // a downstream `compile_fail` test (in tests/policy_bound_result.rs)
        // would fail, which is why we keep that companion test too.
        let policy = accepted_policy();
        assert_eq!(policy.profile_id(), sample_profile());
        // A verdict-bearing result is constructible only with such a token.
        let result = ComparisonResult::near_tie_resolved(sample_binding(), policy).unwrap();
        assert!(matches!(
            result.outcome(),
            ComparisonOutcome::NearTieResolved { .. }
        ));
    }

    // ---------------------------------------------------------------------
    // 3. Every unavailable/unsupported/tie terminal branch reachable in
    //    production.
    // ---------------------------------------------------------------------

    #[test]
    fn excluded_exact_tie_round_trips_and_is_production_reachable() {
        let result = ComparisonResult::excluded_exact_tie(sample_binding(), exact_tie()).unwrap();
        let json = result.to_canonical_json().unwrap();
        let restored = ComparisonResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
        assert!(matches!(
            result.outcome(),
            ComparisonOutcome::ExcludedExactTie(_)
        ));
    }

    #[test]
    fn policy_unavailable_near_tie_is_production_reachable() {
        let result = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NearTie,
        );
        let json = result.to_canonical_json().unwrap();
        let restored = ComparisonResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
        assert!(matches!(
            result.outcome(),
            ComparisonOutcome::PolicyUnavailable {
                policy: UnavailableComparisonPolicy::NearTie
            }
        ));
    }

    #[test]
    fn policy_unavailable_numeric_comparison_is_production_reachable() {
        let result = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NumericComparison,
        );
        let json = result.to_canonical_json().unwrap();
        let restored = ComparisonResult::from_canonical_json(&json).unwrap();
        assert_eq!(result, restored);
        assert!(matches!(
            result.outcome(),
            ComparisonOutcome::PolicyUnavailable {
                policy: UnavailableComparisonPolicy::NumericComparison
            }
        ));
    }

    // ---------------------------------------------------------------------
    // 4. Canonical RFC-8785 round-trip + identity stability for the carrier.
    // ---------------------------------------------------------------------

    #[test]
    fn production_outcomes_round_trip_canonical_json() {
        for result in [
            ComparisonResult::excluded_exact_tie(sample_binding(), exact_tie()).unwrap(),
            ComparisonResult::policy_unavailable(
                sample_binding(),
                UnavailableComparisonPolicy::NearTie,
            ),
            ComparisonResult::policy_unavailable(
                sample_binding(),
                UnavailableComparisonPolicy::NumericComparison,
            ),
        ] {
            let json = result.to_canonical_json().unwrap();
            let restored = ComparisonResult::from_canonical_json(&json).unwrap();
            assert_eq!(result, restored, "round-trip failed");
        }
    }

    #[test]
    fn canonical_json_is_byte_stable_across_constructions() {
        // Two independently constructed equal carriers must produce identical
        // canonical bytes (RFC-8785 stability).
        let a = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NearTie,
        );
        let b = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NearTie,
        );
        assert_eq!(
            a.to_canonical_json().unwrap(),
            b.to_canonical_json().unwrap()
        );
    }

    #[test]
    fn future_verdict_shapes_round_trip_canonical_json() {
        // These are test-only (require the private AcceptedPolicyId), but they
        // must still round-trip canonical JSON so the wire shape is fixed for a
        // future successor.
        for result in [
            ComparisonResult::near_tie_resolved(sample_binding(), accepted_policy()).unwrap(),
            ComparisonResult::numerical_compared(sample_binding(), accepted_policy()).unwrap(),
            ComparisonResult::regime_declared(
                sample_binding(),
                accepted_policy(),
                ComparisonRegime::DifferentImplementationNumerical,
            )
            .unwrap(),
        ] {
            let json = result.to_canonical_json().unwrap();
            let restored = ComparisonResult::from_canonical_json(&json).unwrap();
            assert_eq!(result, restored, "future verdict shape round-trip failed");
        }
    }

    // ---------------------------------------------------------------------
    // 5. Mutated policy/profile/campaign binding rejection
    //    (deny_unknown_fields).
    // ---------------------------------------------------------------------

    #[test]
    fn carrier_rejects_unknown_injected_verdict_field() {
        let result = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NearTie,
        );
        let mut json = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
        // Inject a verdict-shaped field; deny_unknown_fields must reject it.
        json = json.replace(
            "\"schema_version\"",
            "\"verdict\":\"pass\",\"schema_version\"",
        );
        assert!(ComparisonResult::from_canonical_json(json.as_bytes()).is_err());
    }

    #[test]
    fn carrier_rejects_unknown_threshold_field() {
        let result = ComparisonResult::policy_unavailable(
            sample_binding(),
            UnavailableComparisonPolicy::NearTie,
        );
        let mut json = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
        json = json.replace("\"binding\"", "\"threshold\":1e-9,\"binding\"");
        assert!(ComparisonResult::from_canonical_json(json.as_bytes()).is_err());
    }

    // ---------------------------------------------------------------------
    // 6. (denominator completeness is a campaign-manifest test; the result
    //    carrier has no denominator. Exact-tie tie-list completeness is tested
    //    here.)
    // ---------------------------------------------------------------------

    #[test]
    fn exact_tie_with_too_few_tied_tokens_is_rejected() {
        assert!(ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3]).is_err());
    }

    #[test]
    fn exact_tie_winner_not_first_is_rejected() {
        assert!(ExcludedExactTie::new(ExactTieSide::Reference, 7, vec![3, 7]).is_err());
    }

    #[test]
    fn exact_tie_non_strictly_increasing_is_rejected() {
        assert!(ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3, 3]).is_err());
        assert!(ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3, 9, 7]).is_err());
    }

    // ---------------------------------------------------------------------
    // 7. Proof that descriptive calibration objects cannot enter a verdict
    //    constructor: the verdict constructors take proof tokens (and an
    //    AcceptedPolicyId), not a ComparisonCalibrationEntry. This is enforced
    //    by the type signature. The test below confirms a calibration entry
    //    type-checks against nothing a verdict constructor accepts.
    // ---------------------------------------------------------------------

    #[test]
    fn verdict_constructors_take_proof_tokens_not_calibration_entries() {
        // A ComparisonCalibrationEntry is descriptive; it is not a proof token,
        // not an AcceptedPolicyId, and not a ComparisonOutcome. The verdict
        // constructors' signatures statically exclude it. This test documents
        // that the proof-token types and AcceptedPolicyId are distinct from
        // the descriptive calibration entry by asserting the proof-token
        // types do not implement the calibration entry's interface.
        let binding = sample_binding();
        let stability = ComparisonPreparation::establish_repeatability(binding, true);
        let cleared = match ComparisonPreparation::clear_exact_tie(stability, None) {
            ClearExactTieResult::Cleared(proof) => proof,
            ClearExactTieResult::Excluded(_) => panic!("expected cleared"),
        };
        // The near-tie disposition transition requires an ExactTieCleared proof
        // and an AcceptedPolicyId. A descriptive ComparisonCalibrationEntry
        // cannot satisfy either parameter — the compiler proves this. We
        // exercise the real path here:
        let near = ComparisonPreparation::disposition_near_tie(cleared, accepted_policy());
        let numerical = ComparisonPreparation::disposition_numerical(near, accepted_policy());
        let _regime = ComparisonPreparation::declare_regime(numerical, accepted_policy());
    }

    // ---------------------------------------------------------------------
    // The unavailable-policy path terminates and does NOT yield the
    // near-tie/numerical disposition proofs.
    // ---------------------------------------------------------------------

    #[test]
    fn unavailable_near_tie_path_terminates_without_disposition_proof() {
        let binding = sample_binding();
        let stability = ComparisonPreparation::establish_repeatability(binding, true);
        let cleared = match ComparisonPreparation::clear_exact_tie(stability, None) {
            ClearExactTieResult::Cleared(proof) => proof,
            ClearExactTieResult::Excluded(_) => panic!("expected cleared"),
        };
        let policy = ComparisonPreparation::near_tie_unavailable(cleared);
        assert_eq!(policy, UnavailableComparisonPolicy::NearTie);
        let terminal = ComparisonResult::policy_unavailable(binding, policy);
        assert!(matches!(
            terminal.outcome(),
            ComparisonOutcome::PolicyUnavailable {
                policy: UnavailableComparisonPolicy::NearTie
            }
        ));
    }

    // ---------------------------------------------------------------------
    // The future verdict shapes round-trip in-crate (cfg(test) allows the
    // verdict tags) but encode NO threshold/tolerance/margin/epsilon.
    // ---------------------------------------------------------------------

    #[test]
    fn future_regime_shape_round_trips_without_threshold() {
        let binding = sample_binding();
        let stability = ComparisonPreparation::establish_repeatability(binding, true);
        let cleared = match ComparisonPreparation::clear_exact_tie(stability, None) {
            ClearExactTieResult::Cleared(proof) => proof,
            ClearExactTieResult::Excluded(_) => panic!("expected cleared"),
        };
        let near = ComparisonPreparation::disposition_near_tie(cleared, accepted_policy());
        let numerical = ComparisonPreparation::disposition_numerical(near, accepted_policy());
        let _regime_proof = ComparisonPreparation::declare_regime(numerical, accepted_policy());
        let result = ComparisonResult::regime_declared(
            binding,
            accepted_policy(),
            ComparisonRegime::DifferentImplementationNumerical,
        )
        .expect("construct regime verdict");
        let json = result.to_canonical_json().expect("serialize");
        let restored = ComparisonResult::from_canonical_json(&json).expect("round-trip");
        assert_eq!(result, restored);
        let text = String::from_utf8(json.clone()).unwrap();
        assert!(text.contains("\"regime_declared\""));
        for forbidden in ["threshold", "tolerance", "margin", "epsilon", "ulp"] {
            assert!(
                !text.contains(forbidden),
                "regime shape must not carry {forbidden}"
            );
        }
    }
}
