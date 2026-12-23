//! The injected predicate contract and its typed outcomes.

/// A reduction predicate. The real predicate (policy-authorized failure
/// identity, stock reproduction, dispatch-class preservation — `plan.md` W4.1
/// criteria 2–4) is supplied by the accepted W4.0 target decision; this trait
/// lets the reducer's algorithmic core be built and hermetically tested before
/// that decision lands.
///
/// The predicate MUST be deterministic: two `evaluate` calls on equal candidates
/// MUST return equal outcomes. The reducer relies on this for cache correctness
/// and trace replay. A predicate that depends on wall time, global state, or
/// uninitialized memory is out of contract.
///
/// The predicate MUST NOT return a verdict. `Interesting` means "this candidate
/// reproduces the target fault", NOT "this candidate passes" or "this run is
/// equivalent". Verdict language is absent from this contract by design.
pub trait ReducePredicate {
    /// Returns the stable, comparable version tag. Two predicates with equal
    /// `version()` MUST be observationally equivalent; a bumped version MUST
    /// invalidate every cached outcome of the prior version.
    fn version(&self) -> PredicateVersion;

    /// Evaluates a candidate. This is the *only* oracle call the reducer makes
    /// per candidate (modulo reconfirmation). The reducer never calls this with
    /// a structurally invalid candidate: validity is criterion 1, checked by
    /// the generator's `case_spec()` before the predicate is consulted, so a
    /// predicate never sees an invalid candidate.
    fn evaluate(&self, candidate: &crate::Candidate) -> PredicateOutcome;
}

/// A stable, comparable predicate version tag.
///
/// This is a short canonical string (UTF-8, no NULs), NOT a semantic version and
/// NOT a hash. The reducer treats it opaquely: equal bytes mean equal
/// predicates, different bytes mean incompatible caches. A predicate author is
/// responsible for bumping the version when the predicate's observable behavior
/// changes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PredicateVersion(String);

impl PredicateVersion {
    /// Constructs a version tag from a canonical string, rejecting NULs (which
    /// would collide with the identity domain-separator byte).
    ///
    /// # Panics
    ///
    /// Panics if `tag` contains a NUL byte, which would corrupt the
    /// candidate-identity domain separator.
    #[must_use]
    pub fn new(tag: &str) -> Self {
        assert!(
            !tag.contains('\0'),
            "predicate version tag must not contain a NUL byte"
        );
        Self(tag.to_owned())
    }

    /// Returns the canonical bytes of the version tag.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

/// The typed outcome of a predicate evaluation.
///
/// This is a three-valued no-verdict-aware result: `Interesting`, `NotInteresting`,
/// or `Unresolved`. `Unresolved` is a typed no-verdict that the reducer never
/// coerces into `Interesting` or `NotInteresting`; it propagates as a
/// [`crate::ReductionError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PredicateOutcome {
    /// The candidate reproduces the target fault (W4.1 criterion 2), confirmed
    /// by the supplied evidence. The reducer accepts the candidate only after a
    /// fixed-point reconfirmation loop (criterion 5) re-confirms it.
    Interesting(ConfirmationEvidence),
    /// The candidate does not reproduce the target fault. The reducer rejects
    /// this transform and tries the next.
    NotInteresting,
    /// The predicate could not reach a determination. This is a typed no-verdict:
    /// the reducer treats it as a hard stop for the affected branch, never as a
    /// tacit `Interesting` or `NotInteresting`. The reason is typed so the
    /// reducer's caller can distinguish environmental failure from a genuine
    /// exhaustion of the reduction budget.
    Unresolved(UnresolvedReason),
}

/// Evidence that a candidate is `Interesting`, supplied by the predicate. The
/// reducer carries this through the trace verbatim; it does not interpret or
/// reduce the evidence. It exists so the W4.2 trace records what the predicate
/// confirmed at each step, supporting later replay audits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfirmationEvidence {
    /// A short canonical description of what the predicate confirmed, opaque
    /// to the reducer. The reducer never asserts on this string; it is
    /// descriptive, never a verdict.
    description: String,
}

impl ConfirmationEvidence {
    /// Constructs confirmation evidence.
    #[must_use]
    pub fn new(description: String) -> Self {
        Self { description }
    }

    /// Returns the descriptive confirmation text.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }
}

/// A typed no-verdict reason for `Unresolved` outcomes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnresolvedReason {
    /// The candidate's fixture could not be reproduced (the generator returned
    /// a consumption error that reconstruction could not repair).
    FixtureUnreproducible,
    /// The predicate's environment was unavailable (e.g. an adapter subprocess
    /// the real W4.0 predicate will consult). Typed so the reducer stops rather
    /// than retrying in a tight loop.
    EnvironmentUnavailable,
    /// The reduction budget was exhausted mid-evaluation.
    BudgetExhausted,
}
