//! The reducible candidate: a flat choice sequence plus its derived identity.

use inferspec_schema::BlobDigest;

use crate::predicate::PredicateVersion;

/// A reduction candidate carrying the exact ordered choice sequence and the
/// non-authoritative origin metadata the reducer never uses as a predicate
/// input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The origin seed, retained as non-authoritative metadata only. The
    /// reducer's predicate is a function of the candidate's *choices*, never
    /// of this seed; a reduced candidate reproducing the same choices from a
    /// different seed is equivalent for reduction purposes.
    origin_seed: u64,
    /// The exact ordered flat choice sequence consumed by the generator.
    choices: Vec<u64>,
    /// The structural size vector `(choice_count, byte_size)`.
    size: StructuralSize,
}

impl Candidate {
    /// Constructs a candidate from a choice sequence, deriving its structural
    /// size. The origin seed is metadata.
    #[must_use]
    pub fn from_choices(origin_seed: u64, choices: Vec<u64>) -> Self {
        let size = StructuralSize::of(&choices);
        Self {
            origin_seed,
            choices,
            size,
        }
    }

    /// Returns the non-authoritative origin seed.
    #[must_use]
    pub const fn origin_seed(&self) -> u64 {
        self.origin_seed
    }

    /// Returns the exact ordered choice sequence.
    #[must_use]
    pub fn choices(&self) -> &[u64] {
        &self.choices
    }

    /// Returns the structural size vector.
    #[must_use]
    pub const fn size(&self) -> StructuralSize {
        self.size
    }

    /// Returns the content identity of this candidate under a predicate
    /// version. The identity is a domain-separated BLAKE3 digest over the
    /// canonical (predicate-version, choice-sequence) tuple, so two candidates
    /// with the same choices under the same predicate version share one
    /// identity, and a predicate-version bump correctly separates cache slots.
    #[must_use]
    pub fn identity(&self, predicate_version: &PredicateVersion) -> CandidateIdentity {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(predicate_version.as_bytes());
        bytes.push(0u8);
        for choice in &self.choices {
            bytes.extend_from_slice(&choice.to_le_bytes());
        }
        CandidateIdentity(BlobDigest::digest(&bytes))
    }
}

/// The structural size tuple a strictly-smaller reduction must decrease.
///
/// Ordering is lexicographic by `(choice_count, byte_size)`: a candidate is
/// strictly smaller iff it has fewer choices, or equal choices and fewer
/// canonical bytes. This matches `plan.md` W4.1 criterion 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct StructuralSize {
    choice_count: usize,
    byte_size: usize,
}

impl StructuralSize {
    /// Computes the structural size of a choice sequence. The byte size is the
    /// canonical serialization length of the sequence (8 bytes per `u64`,
    /// little-endian), a stable lower bound on the generated fixture's byte
    /// footprint that does not require materializing the fixture.
    #[must_use]
    pub fn of(choices: &[u64]) -> Self {
        Self {
            choice_count: choices.len(),
            byte_size: core::mem::size_of_val(choices),
        }
    }

    /// Returns the choice count.
    #[must_use]
    pub const fn choice_count(self) -> usize {
        self.choice_count
    }

    /// Returns the canonical byte size.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        self.byte_size
    }
}

/// A content-identity key for a candidate under a predicate version.
///
/// This is a domain-separated BLAKE3 digest; it is NOT a fixture identity, NOT
/// a run identity, and NOT a verdict. It exists solely to key the outcome
/// cache so the reducer skips redundant oracle calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CandidateIdentity(BlobDigest);

impl CandidateIdentity {
    /// Returns the raw digest bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}
