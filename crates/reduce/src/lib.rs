//! Hermetic, predicate-injective, validity-preserving reducer (W4 skeleton).
//!
//! This crate implements the *algorithmic core* of the W4.1 reduction
//! pipeline — the deterministic transform order, the content-identity cache,
//! the append-only trace, and the fixed-point reconfirmation loop — against an
//! *injected* [`ReducePredicate`]. The real predicate (the policy-authorized
//! failure identity, stock reproduction, and dispatch-class preservation of
//! `plan.md` W4.1 criteria 2–4) is supplied later by the accepted W4.0 target
//! decision; the autonomous core here implements the hermetic criteria 1
//! (structural validity), 5 (repeatability), and 6 (strictly smaller), and the
//! cache/trace/reconfirmation mechanics of W4.2.
//!
//! # Nonclaims
//!
//! This crate never claims a global minimum, arbitrary-fixture reduction, a
//! statistical predicate, an LLM-based reduction, or cross-fault
//! substitution. Its output is a [`Candidate`] and a [`Trace`], **never** a
//! pass/fail verdict. An `Unresolved` outcome is a typed no-verdict, never
//! coerced to `Interesting` or `NotInteresting`.
//!
//! # Design
//!
//! The minimizer is **ddmin** (delta-debugging minimization): a precedented
//! algorithm named in `decisions/prior-art-numerics-tooling.md` (R1 COMPLETE).
//! It is chosen over HDD because the reducer's substrate is a *flat*
//! `Vec<u64>` choice sequence (see `inferspec_gen`), which ddmin shrinks
//! monotonically without the grammar-derivation machinery HDD requires.
//! Dependency-aware reconstruction regenerates a valid suffix after shrinking
//! early choices, so `ChoiceReplayError::ChoiceUnderflow` is never interpreted
//! as `NotInteresting`.

mod cache;
mod candidate;
mod minimize;
mod predicate;
mod trace;

pub use cache::{CacheKey, OutcomeCache};
pub use candidate::{Candidate, CandidateIdentity, StructuralSize};
pub use minimize::{Reducer, ReducerConfig, ReductionError};
pub use predicate::{
    ConfirmationEvidence, PredicateOutcome, PredicateVersion, ReducePredicate, UnresolvedReason,
};
pub use trace::{Trace, TraceEntry, TraceReplay};
