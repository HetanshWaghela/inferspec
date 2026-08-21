//! Source-controlled probe-protocol vocabularies for auditable proofs.
//!
//! A probe protocol converts one fixed, reviewed procedure into a single
//! opaque digest over a canonical classification. This module owns the v0
//! FMA-contraction classification vocabulary shared by the reviewed registry
//! and the launcher-side probe runner. It never invokes a compiler, spawns a
//! process, reads a path, or grants execution authority; the canonical byte
//! recipe below is the only coupling point, and it must stay reproducible by
//! the collector's own canonical serializer.
//!
//! Canonical digest recipe (RFC 8785 over plain ASCII strings, therefore
//! byte-identical to sorted compact JSON):
//!
//! ```json
//! {"classes":{"chained_products":"contracted","explicit_mul_add":"not_contracted","fused_expression":"contracted","mixed_products":"contracted","square_then_add":"not_contracted"},"protocol":"fma-contraction-v0"}
//! ```

use std::collections::BTreeMap;

use inferspec_schema::BlobDigest;
use inferspec_schema::canonical_json;
use serde::Serialize;
use thiserror::Error;

/// The reviewed FMA-contraction classification protocol identifier.
pub const FMA_PROBE_PROTOCOL_V0: &str = "fma-contraction-v0";

/// One fixed FMA probe expression class in canonical order.
///
/// The order and membership of this inventory are part of the reviewed
/// evidence: adding, removing, or reordering a class is a new protocol
/// revision, never a silent extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FmaProbeClass {
    /// The reviewed `mul_add` intrinsic anchor.
    ExplicitMulAdd,
    /// The plain `a * b + c` expression.
    FusedExpression,
    /// The sum of two products.
    MixedProducts,
    /// The squared-operand sum.
    SquareThenAdd,
    /// The chained product-and-sum sequence.
    ChainedProducts,
}

impl FmaProbeClass {
    /// All classes in their frozen canonical order.
    pub const ALL: [Self; 5] = [
        Self::ExplicitMulAdd,
        Self::FusedExpression,
        Self::MixedProducts,
        Self::SquareThenAdd,
        Self::ChainedProducts,
    ];

    /// Returns the canonical class label used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ExplicitMulAdd => "explicit_mul_add",
            Self::FusedExpression => "fused_expression",
            Self::MixedProducts => "mixed_products",
            Self::SquareThenAdd => "square_then_add",
            Self::ChainedProducts => "chained_products",
        }
    }
}

/// How one probe expression class was classified under the pinned lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FmaContractionClass {
    /// The pinned compilation emitted at least one fused multiply-add for the
    /// class expressions.
    Contracted,
    /// The pinned compilation kept multiplication and addition separate.
    NotContracted,
}

impl FmaContractionClass {
    /// Returns the canonical classification token used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Contracted => "contracted",
            Self::NotContracted => "not_contracted",
        }
    }
}

/// Failure while assembling a canonical probe classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum ProbeError {
    /// One expression class was supplied more than once.
    #[error("probe classification was supplied more than once: {class}")]
    DuplicateClass {
        /// The duplicated fixed class label.
        class: &'static str,
    },
    /// One expression class was never supplied.
    #[error("probe classification is absent: {class}")]
    MissingClass {
        /// The absent fixed class label.
        class: &'static str,
    },
    /// The canonical classification record could not be serialized.
    #[error("probe classification could not be canonicalized")]
    Canonicalization,
}

/// Ordered builder for the canonical FMA-contraction classification vector.
///
/// The finished digest covers exactly the fixed class inventory; partial or
/// duplicated observations can never produce evidence. The resulting digest is
/// the only value admitted into attestations or reports; raw diagnostics stay
/// in the transient local procedure.
#[derive(Debug, Clone)]
pub struct FmaContractionProbeV0 {
    classifications: [Option<FmaContractionClass>; FmaProbeClass::ALL.len()],
}

impl Default for FmaContractionProbeV0 {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Serialize)]
struct FmaProbeRecordV0<'a> {
    protocol: &'static str,
    classes: BTreeMap<&'a str, &'a str>,
}

impl FmaContractionProbeV0 {
    /// Begins an empty classification vector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            classifications: [None; FmaProbeClass::ALL.len()],
        }
    }

    /// Records the classification of one fixed expression class.
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::DuplicateClass`] when the class was already
    /// recorded.
    pub fn record(
        &mut self,
        class: FmaProbeClass,
        classification: FmaContractionClass,
    ) -> Result<(), ProbeError> {
        let slot = &mut self.classifications[class.index()];
        if slot.replace(classification).is_some() {
            return Err(ProbeError::DuplicateClass {
                class: class.label(),
            });
        }
        Ok(())
    }

    /// Finishes the complete classification vector into its single opaque
    /// digest.
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::MissingClass`] for any unobserved class and
    /// [`ProbeError::Canonicalization`] when the canonical record cannot be
    /// serialized.
    pub fn finish(self) -> Result<BlobDigest, ProbeError> {
        let mut classes = BTreeMap::new();
        for class in FmaProbeClass::ALL {
            let observed = self.classifications[class.index()].ok_or(ProbeError::MissingClass {
                class: class.label(),
            })?;
            classes.insert(class.label(), observed.label());
        }
        let record = FmaProbeRecordV0 {
            protocol: FMA_PROBE_PROTOCOL_V0,
            classes,
        };
        let bytes = canonical_json::to_vec(&record).map_err(|_| ProbeError::Canonicalization)?;
        Ok(BlobDigest::digest(&bytes))
    }
}

impl FmaProbeClass {
    /// Returns this class's fixed position in the canonical inventory.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ExplicitMulAdd => 0,
            Self::FusedExpression => 1,
            Self::MixedProducts => 2,
            Self::SquareThenAdd => 3,
            Self::ChainedProducts => 4,
        }
    }

    /// Resolves a canonical class label back to its fixed class.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.label() == label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_vectors_finish_deterministically() {
        let mut first = FmaContractionProbeV0::new();
        let mut second = FmaContractionProbeV0::new();
        for class in FmaProbeClass::ALL {
            first
                .record(class, FmaContractionClass::Contracted)
                .expect("first recording");
            second
                .record(class, FmaContractionClass::Contracted)
                .expect("second recording");
        }
        let first_digest = first.finish().expect("complete vector");
        let second_digest = second.finish().expect("complete vector");
        assert_eq!(first_digest, second_digest);

        let mut divergent = FmaContractionProbeV0::new();
        for class in FmaProbeClass::ALL {
            let classification = if class == FmaProbeClass::FusedExpression {
                FmaContractionClass::NotContracted
            } else {
                FmaContractionClass::Contracted
            };
            divergent
                .record(class, classification)
                .expect("divergent recording");
        }
        assert_ne!(divergent.finish().expect("divergent vector"), first_digest);
    }

    #[test]
    fn duplicates_and_missing_classes_fail_closed() {
        let mut probe = FmaContractionProbeV0::new();
        probe
            .record(
                FmaProbeClass::FusedExpression,
                FmaContractionClass::Contracted,
            )
            .expect("first recording");
        assert_eq!(
            probe.record(
                FmaProbeClass::FusedExpression,
                FmaContractionClass::Contracted
            ),
            Err(ProbeError::DuplicateClass {
                class: "fused_expression"
            })
        );
        assert_eq!(
            probe.finish(),
            Err(ProbeError::MissingClass {
                class: "explicit_mul_add"
            })
        );

        let empty = FmaContractionProbeV0::new();
        assert_eq!(
            empty.finish(),
            Err(ProbeError::MissingClass {
                class: "explicit_mul_add"
            })
        );
    }

    #[test]
    fn digest_recipe_is_the_documented_canonical_bytes() {
        let mut probe = FmaContractionProbeV0::new();
        probe
            .record(
                FmaProbeClass::ExplicitMulAdd,
                FmaContractionClass::NotContracted,
            )
            .expect("anchor");
        probe
            .record(
                FmaProbeClass::FusedExpression,
                FmaContractionClass::Contracted,
            )
            .expect("fused");
        probe
            .record(
                FmaProbeClass::MixedProducts,
                FmaContractionClass::Contracted,
            )
            .expect("mixed");
        probe
            .record(
                FmaProbeClass::SquareThenAdd,
                FmaContractionClass::NotContracted,
            )
            .expect("square");
        probe
            .record(
                FmaProbeClass::ChainedProducts,
                FmaContractionClass::Contracted,
            )
            .expect("chained");
        let expected = BlobDigest::digest(
            br#"{"classes":{"chained_products":"contracted","explicit_mul_add":"not_contracted","fused_expression":"contracted","mixed_products":"contracted","square_then_add":"not_contracted"},"protocol":"fma-contraction-v0"}"#,
        );
        assert_eq!(probe.finish().expect("complete"), expected);
    }

    #[test]
    fn class_labels_round_trip_through_the_fixed_inventory() {
        for class in FmaProbeClass::ALL {
            assert_eq!(FmaProbeClass::from_label(class.label()), Some(class));
            assert_eq!(FmaProbeClass::ALL[class.index()], class);
        }
        assert_eq!(FmaProbeClass::from_label("unknown_class"), None);
    }
}
