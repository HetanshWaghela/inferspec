//! Content-identity outcome cache, version-separated.

use std::collections::HashMap;

use crate::candidate::CandidateIdentity;
use crate::predicate::{PredicateOutcome, PredicateVersion};

/// The cache key: (predicate version, candidate identity). Version separation
/// is structural: a bumped predicate version produces keys that never collide
/// with prior-version keys, so stale outcomes are unreachable, not wrong.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    version: PredicateVersion,
    identity: CandidateIdentity,
}

impl CacheKey {
    /// Constructs a cache key from a predicate version and a candidate identity.
    #[must_use]
    pub fn new(version: PredicateVersion, identity: CandidateIdentity) -> Self {
        Self { version, identity }
    }
}

/// A content-identity outcome cache. The reducer consults this before calling
/// the predicate; a hit returns the cached outcome without an oracle call. The
/// cache is in-process and bounded by the reduction session; it is not
/// persisted (persistence is a later W4.3 concern).
#[derive(Debug, Default)]
pub struct OutcomeCache {
    map: HashMap<CacheKey, PredicateOutcome>,
}

impl OutcomeCache {
    /// Constructs an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up a cached outcome. Returns `None` on a miss.
    #[must_use]
    pub fn get(&self, key: &CacheKey) -> Option<&PredicateOutcome> {
        self.map.get(key)
    }

    /// Inserts an outcome. Overwrites any prior entry for the same key (a
    /// deterministic predicate never inserts conflicting outcomes for one key,
    /// so this is a no-op for equal outcomes).
    pub fn insert(&mut self, key: CacheKey, outcome: PredicateOutcome) {
        self.map.insert(key, outcome);
    }

    /// Returns the number of cached outcomes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}
