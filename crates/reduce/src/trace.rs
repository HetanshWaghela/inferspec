//! Append-only deterministic trace with exact replay.

use crate::cache::CacheKey;
use crate::candidate::Candidate;
use crate::predicate::PredicateOutcome;

/// An append-only, deterministic record of one reduction step. The trace is the
/// W4.2 artifact: replaying it (via [`TraceReplay`]) reproduces the final
/// candidate exactly, so a reduction result is auditable without re-running the
/// predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEntry {
    /// The transform that produced the candidate tried at this step.
    pub transform: Transform,
    /// The candidate before the transform was applied (the parent).
    pub before: Candidate,
    /// The candidate the transform produced (the child tried against the
    /// predicate). `None` if the transform could not construct a candidate
    /// (e.g. reconstruction underflow that could not be repaired).
    pub after: Option<Candidate>,
    /// The predicate outcome for the child. `None` if no candidate was tried.
    pub outcome: Option<PredicateOutcome>,
    /// Whether the outcome came from the cache (no oracle call) or the
    /// predicate (one oracle call).
    pub cache_hit: bool,
    /// The cache key under which the outcome was stored, for replay auditing.
    pub key: Option<CacheKey>,
}

/// A named reduction transform. The transform order is fixed and deterministic;
/// the names support trace readability and replay auditing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Transform {
    /// ddmin granularity-doubling: the sequence was split into `granularity`
    /// parts and one part was removed.
    DdminRemove { granularity: usize, part: usize },
    /// Dependency-aware suffix reconstruction after shrinking early choices.
    ReconstructSuffix,
    /// Fixed-point reconfirmation: the accepted candidate was re-evaluated
    /// `attempt` of `total` fresh times.
    Reconfirm { attempt: usize, total: usize },
}

/// An append-only trace.
#[derive(Debug, Default, Clone)]
pub struct Trace {
    entries: Vec<TraceEntry>,
}

impl Trace {
    /// Constructs an empty trace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a step.
    pub fn push(&mut self, entry: TraceEntry) {
        self.entries.push(entry);
    }

    /// Returns the recorded entries.
    #[must_use]
    pub fn entries(&self) -> &[TraceEntry] {
        &self.entries
    }

    /// Returns the number of recorded steps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the trace is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A replay of a trace. Replay reconstructs the final accepted candidate by
/// walking the entries in order and returning the `after` candidate of the last
/// `Interesting` step. This is exact because the trace is append-only and the
/// transform order is deterministic.
///
/// Replay does NOT call the predicate; it trusts the recorded outcomes. A
/// replay that needs to *verify* the outcomes would re-invoke the predicate,
/// which is a separate (W4.3) concern.
#[derive(Debug)]
pub struct TraceReplay<'a> {
    trace: &'a Trace,
}

impl<'a> TraceReplay<'a> {
    /// Constructs a replay over a trace.
    #[must_use]
    pub fn new(trace: &'a Trace) -> Self {
        Self { trace }
    }

    /// Returns the final accepted candidate, or `None` if no `Interesting`
    /// outcome was recorded.
    #[must_use]
    pub fn final_candidate(&self) -> Option<&Candidate> {
        self.trace
            .entries
            .iter()
            .rev()
            .find_map(|e| match (&e.outcome, &e.after) {
                (Some(PredicateOutcome::Interesting(_)), Some(c)) => Some(c),
                _ => None,
            })
    }
}
