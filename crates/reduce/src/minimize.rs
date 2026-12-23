//! The ddmin-based reducer with dependency-aware reconstruction, caching,
//! tracing, and fixed-point reconfirmation.

use inferspec_gen::{ChoiceReplayError, GeneratedFixture};

use crate::cache::{CacheKey, OutcomeCache};
use crate::candidate::Candidate;
use crate::predicate::{PredicateOutcome, PredicateVersion, ReducePredicate, UnresolvedReason};
use crate::trace::{Trace, TraceEntry, Transform};

/// A reduction error. Every error is a typed stop; the reducer never invents a
/// tolerance, threshold, or identity to recover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReductionError {
    /// The predicate returned an unresolved no-verdict that stops the
    /// reduction. Carries the typed reason.
    Unresolved(UnresolvedReason),
    /// The initial candidate was not `Interesting`, so there is nothing to
    /// reduce. This is a logic error in the caller, not an environmental fault.
    InitialNotInteresting,
}

/// Reducer configuration. Bounds are hard stops; the reducer never exceeds them.
#[derive(Debug, Clone, Copy)]
pub struct ReducerConfig {
    /// The maximum number of predicate evaluations before the reducer stops.
    max_evaluations: usize,
    /// The number of fresh full reconfirmations at the fixed point. `plan.md`
    /// specifies 3; the reducer requires at least 1.
    reconfirmations: usize,
}

impl ReducerConfig {
    /// Constructs a config, validating the reconfirmation count.
    ///
    /// # Panics
    ///
    /// Panics if `reconfirmations` is zero, which would admit an unconfirmed
    /// candidate.
    #[must_use]
    pub fn new(max_evaluations: usize, reconfirmations: usize) -> Self {
        assert!(
            reconfirmations >= 1,
            "reconfirmations must be at least 1 (plan.md W4.1 criterion 5)"
        );
        Self {
            max_evaluations,
            reconfirmations,
        }
    }

    /// Constructs the default config: `10_000` evaluations, `3` reconfirmations.
    ///
    /// This is the canonical default; prefer `ReducerConfig::default()` (the
    /// `Default` impl) at call sites.
    #[must_use]
    pub fn canonical_default() -> Self {
        Self::new(10_000, 3)
    }
}

impl Default for ReducerConfig {
    fn default() -> Self {
        Self::new(10_000, 3)
    }
}

/// The ddmin reducer. Single-threaded (parallel deferred per `plan.md` W4.1
/// performance controls).
#[derive(Debug)]
pub struct Reducer<'p, P: ReducePredicate> {
    predicate: &'p P,
    config: ReducerConfig,
    cache: OutcomeCache,
    trace: Trace,
    evaluations: usize,
    /// The canonical seeded choice sequence for the current reduction's
    /// `origin_seed`, cached so `remove_part` does not regenerate it on every
    /// call. `None` until the first `remove_part`/`reduce` call.
    canonical: Option<(u64, Vec<u64>)>,
}

/// The outcome of a reduction: the reduced candidate, the trace, and the
/// diagnostic counts. Never a verdict.
#[derive(Debug, Clone)]
pub struct ReductionResult {
    /// The reduced candidate. Equal to the input if no transform reduced it.
    pub candidate: Candidate,
    /// The full append-only trace (W4.2).
    pub trace: Trace,
    /// The number of predicate evaluations performed (cache misses).
    pub evaluations: usize,
    /// The number of cache hits.
    pub cache_hits: usize,
}

impl<'p, P: ReducePredicate> Reducer<'p, P> {
    /// Constructs a reducer over a predicate with the given config.
    #[must_use]
    pub fn new(predicate: &'p P, config: ReducerConfig) -> Self {
        Self {
            predicate,
            config,
            cache: OutcomeCache::new(),
            trace: Trace::new(),
            evaluations: 0,
            canonical: None,
        }
    }

    /// Reduces a candidate. The candidate must be initially `Interesting`; if
    /// not, returns [`ReductionError::InitialNotInteresting`].
    ///
    /// # Algorithm
    ///
    /// ddmin with granularity doubling. At each granularity `g`, the choice
    /// sequence is split into `g` contiguous parts and each part is removed in
    /// turn; if a removal yields an `Interesting` candidate, it is accepted and
    /// `g` is reset to 2 (restart). If no removal at granularity `g` succeeds,
    /// `g` is doubled. The reducer stops when `g` exceeds the sequence length
    /// (fixed point), then reconfirms.
    ///
    /// # Errors
    ///
    /// Returns [`ReductionError::InitialNotInteresting`] if the initial
    /// candidate is not `Interesting`, or if reconfirmation flips the accepted
    /// candidate to `NotInteresting`. Returns [`ReductionError::Unresolved`]
    /// if the predicate returns an unresolved no-verdict that stops the
    /// reduction; the reducer never coerces an `Unresolved` into a verdict.
    pub fn reduce(&mut self, initial: Candidate) -> Result<ReductionResult, ReductionError> {
        // The initial candidate must be Interesting.
        let (initial_outcome, _) = self.evaluate(&initial);
        let initial_evidence = match initial_outcome {
            PredicateOutcome::Interesting(e) => e,
            PredicateOutcome::NotInteresting => return Err(ReductionError::InitialNotInteresting),
            PredicateOutcome::Unresolved(r) => return Err(ReductionError::Unresolved(r)),
        };
        let _ = initial_evidence;

        let mut current = initial;
        let origin_seed = current.origin_seed();
        let version = self.predicate.version();
        let mut cache_hits = 0usize;

        let mut granularity = 2usize;
        loop {
            let len = current.choices().len();
            if len == 0 || granularity > len {
                // Fixed point: no transform at this granularity reduced it.
                break;
            }
            let accepted = self.try_granularity(
                &mut current,
                granularity,
                origin_seed,
                &version,
                &mut cache_hits,
            );
            if accepted {
                granularity = 2;
            } else {
                granularity *= 2;
            }
            if self.evaluations >= self.config.max_evaluations {
                break;
            }
        }

        // Fixed-point reconfirmation. Reconfirmation bypasses the cache: each
        // reconfirmation is a FRESH predicate evaluation (W4.1 criterion 5), so
        // a non-repeatable predicate is caught even though the candidate is
        // unchanged. The fresh outcome is still stored in the cache for future
        // hit reuse.
        for attempt in 0..self.config.reconfirmations {
            let outcome = self.evaluate_fresh(&current);
            self.trace.push(TraceEntry {
                transform: Transform::Reconfirm {
                    attempt,
                    total: self.config.reconfirmations,
                },
                before: current.clone(),
                after: Some(current.clone()),
                outcome: Some(outcome.clone()),
                cache_hit: false,
                key: Some(CacheKey::new(version.clone(), current.identity(&version))),
            });
            match outcome {
                PredicateOutcome::Interesting(_) => {}
                PredicateOutcome::NotInteresting => {
                    return Err(ReductionError::InitialNotInteresting);
                }
                PredicateOutcome::Unresolved(r) => return Err(ReductionError::Unresolved(r)),
            }
        }

        Ok(ReductionResult {
            candidate: current,
            trace: std::mem::take(&mut self.trace),
            evaluations: self.evaluations,
            cache_hits,
        })
    }

    /// Tries every part removal at the given `granularity` against `current`.
    /// On the first STRICTLY smaller `Interesting` child, accepts it (updates
    /// `*current`), records the trace entries, and returns `true`. Returns
    /// `false` if no part yielded an accepted reduction. Trace entries for
    /// rejected/failed parts are also recorded. The predicate's `Unresolved`
    /// outcomes are recorded in the trace as `NotInteresting` (the reducer never
    /// coerces a verdict, but an unresolved candidate cannot be accepted as a
    /// reduction).
    fn try_granularity(
        &mut self,
        current: &mut Candidate,
        granularity: usize,
        origin_seed: u64,
        version: &PredicateVersion,
        cache_hits: &mut usize,
    ) -> bool {
        let len = current.choices().len();
        let part_len = len.div_ceil(granularity);
        for part in 0..granularity {
            let start = part * part_len;
            if start >= len {
                // This part's start is past the sequence end (happens when
                // `part_len * granularity > len` due to div_ceil rounding).
                // No choices to remove; skip.
                break;
            }
            let end = ((part + 1) * part_len).min(len);
            let child = self.remove_part(current, start, end, origin_seed, version);
            match child {
                Some(child) => {
                    let (outcome, hit) = self.evaluate(&child);
                    if hit {
                        *cache_hits += 1;
                    }
                    match outcome {
                        PredicateOutcome::Interesting(evidence) => {
                            // Criterion 6: only accept a STRICTLY smaller child.
                            // This also breaks the reconstruction loop: if
                            // reconstruction refilled the suffix to the original
                            // length, the child is not strictly smaller and is
                            // rejected, so ddmin advances granularity instead of
                            // looping.
                            self.trace.push(TraceEntry {
                                transform: Transform::DdminRemove { granularity, part },
                                before: current.clone(),
                                after: Some(child.clone()),
                                outcome: Some(PredicateOutcome::Interesting(evidence)),
                                cache_hit: hit,
                                key: Some(CacheKey::new(version.clone(), child.identity(version))),
                            });
                            if child.size() < current.size() {
                                *current = child;
                                return true;
                            }
                            // Not strictly smaller: fall through to the next part.
                        }
                        PredicateOutcome::NotInteresting | PredicateOutcome::Unresolved(_) => {
                            self.trace.push(TraceEntry {
                                transform: Transform::DdminRemove { granularity, part },
                                before: current.clone(),
                                after: Some(child.clone()),
                                outcome: Some(PredicateOutcome::NotInteresting),
                                cache_hit: hit,
                                key: Some(CacheKey::new(version.clone(), child.identity(version))),
                            });
                        }
                    }
                }
                None => {
                    self.trace.push(TraceEntry {
                        transform: Transform::DdminRemove { granularity, part },
                        before: current.clone(),
                        after: None,
                        outcome: None,
                        cache_hit: false,
                        key: None,
                    });
                }
            }
        }
        false
    }

    /// Evaluates a candidate, consulting the cache first. Returns the outcome
    /// and whether it was a cache hit.
    fn evaluate(&mut self, candidate: &Candidate) -> (PredicateOutcome, bool) {
        let version = self.predicate.version();
        let key = CacheKey::new(version.clone(), candidate.identity(&version));
        if let Some(cached) = self.cache.get(&key) {
            return (cached.clone(), true);
        }
        self.evaluations += 1;
        let outcome = self.predicate.evaluate(candidate);
        self.cache.insert(key, outcome.clone());
        (outcome, false)
    }

    /// Evaluates a candidate with a FRESH predicate call, bypassing the cache.
    /// Used for fixed-point reconfirmation (W4.1 criterion 5): a non-repeatable
    /// predicate must be caught even when the candidate is unchanged. The fresh
    /// outcome is stored in the cache for future hit reuse.
    fn evaluate_fresh(&mut self, candidate: &Candidate) -> PredicateOutcome {
        let version = self.predicate.version();
        let key = CacheKey::new(version.clone(), candidate.identity(&version));
        self.evaluations += 1;
        let outcome = self.predicate.evaluate(candidate);
        self.cache.insert(key, outcome.clone());
        outcome
    }

    /// Removes the choices in `[start, end)` from `current` and reconstructs a
    /// valid suffix, returning the child candidate if reconstruction succeeds.
    ///
    /// Reconstruction validates at most a small constant number of times per
    /// call (never an inner loop): the trimmed sequence is tried as-is, then
    /// with a canonical-suffix fill. This is structural reconstruction that
    /// restores exact consumption without inventing a fault or identity.
    fn remove_part(
        &mut self,
        current: &Candidate,
        start: usize,
        end: usize,
        origin_seed: u64,
        _version: &PredicateVersion,
    ) -> Option<Candidate> {
        let mut choices: Vec<u64> = current.choices().to_vec();
        choices.drain(start..end);

        // Attempt 1: the trimmed sequence consumes exactly as-is. This is the
        // common case for suffix removals (the prefix is intact).
        if Self::try_generate(origin_seed, &choices).is_ok() {
            return Some(Candidate::from_choices(origin_seed, choices));
        }

        // Attempt 2: the trimmed prefix underflows (needs a suffix). Fill the
        // suffix from the canonical seeded stream up to the original length and
        // validate once. The canonical stream is cached on the reducer so this
        // does not regenerate per call.
        let canonical = self.canonical_for(origin_seed);
        let n = canonical.len();
        let mut filled = choices.clone();
        let fill_needed = n.saturating_sub(filled.len()).min(canonical.len());
        if fill_needed > 0 {
            filled.extend_from_slice(&canonical[..fill_needed]);
        }
        match Self::try_generate(origin_seed, &filled) {
            Ok(_fixture) => Some(Candidate::from_choices(origin_seed, filled)),
            Err(ChoiceReplayError::TrailingChoices { .. }) => {
                // The shifted prefix wants FEWER choices than we now have. Trim
                // one from the end and validate once more (bounded: at most one
                // extra generation). If still bad, this transform is not a valid
                // reduction product; return None and let ddmin advance.
                filled.pop();
                if Self::try_generate(origin_seed, &filled).is_ok() {
                    return Some(Candidate::from_choices(origin_seed, filled));
                }
                None
            }
            Err(ChoiceReplayError::ChoiceUnderflow { .. }) => {
                // The shifted prefix wants MORE than `n` choices. Append one
                // canonical value (cycled) and validate once more. If still
                // underflowing, return None.
                if n > 0 {
                    filled.push(canonical[filled.len() % n]);
                    if Self::try_generate(origin_seed, &filled).is_ok() {
                        return Some(Candidate::from_choices(origin_seed, filled));
                    }
                }
                None
            }
        }
    }

    /// Returns the canonical seeded choice sequence for `origin_seed`, cached
    /// on the reducer so it is generated at most once per reduction.
    fn canonical_for(&mut self, origin_seed: u64) -> Vec<u64> {
        if let Some((seed, seq)) = &self.canonical
            && *seed == origin_seed
        {
            return seq.clone();
        }
        let seq = inferspec_gen::Generator::new()
            .generate(origin_seed)
            .choice_sequence()
            .to_vec();
        self.canonical = Some((origin_seed, seq.clone()));
        seq
    }

    /// Attempts to generate a fixture from a choice sequence, returning the
    /// consumption error if any.
    fn try_generate(
        origin_seed: u64,
        choices: &[u64],
    ) -> Result<GeneratedFixture, ChoiceReplayError> {
        inferspec_gen::Generator::new().generate_from_choices(origin_seed, choices)
    }
}
