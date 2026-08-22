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

/// The reviewed fast-math absence assertion protocol identifier.
pub const FAST_MATH_PROBE_PROTOCOL_V0: &str = "fast-math-absence-v0";

/// One fixed fast-math absence probe artifact in canonical order.
///
/// The probe asserts that no reassociation or approximation fast-math
/// attribute appears on the pinned compilation of each reviewed artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FastMathProbeArtifact {
    /// The FMA-contraction probe expression set itself.
    FmaContractionSource,
}

impl FastMathProbeArtifact {
    /// All artifacts in their frozen canonical order.
    pub const ALL: [Self; 1] = [Self::FmaContractionSource];

    /// Returns the canonical artifact label used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FmaContractionSource => "fma_contraction_source",
        }
    }

    /// Returns this artifact's fixed position in the canonical inventory.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::FmaContractionSource => 0,
        }
    }
}

/// How the absence assertion resolved for one probe artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastMathAbsenceAssertion {
    /// The pinned compilation carried no fast-math reassociation attributes.
    Absent,
    /// A fast-math reassociation attribute was observed.
    Present,
}

impl FastMathAbsenceAssertion {
    /// Returns the canonical assertion token used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Present => "present",
        }
    }
}

/// Ordered builder for the canonical fast-math absence assertion vector.
#[derive(Debug, Clone)]
pub struct FastMathAbsenceProbeV0 {
    assertions: [Option<FastMathAbsenceAssertion>; FastMathProbeArtifact::ALL.len()],
}

impl Default for FastMathAbsenceProbeV0 {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Serialize)]
struct FastMathProbeRecordV0<'a> {
    protocol: &'static str,
    artifacts: BTreeMap<&'a str, &'a str>,
}

impl FastMathAbsenceProbeV0 {
    /// Begins an empty assertion vector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            assertions: [None; FastMathProbeArtifact::ALL.len()],
        }
    }

    /// Records the absence assertion for one fixed probe artifact.
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::DuplicateClass`] when the artifact was already
    /// recorded.
    pub fn record(
        &mut self,
        artifact: FastMathProbeArtifact,
        assertion: FastMathAbsenceAssertion,
    ) -> Result<(), ProbeError> {
        let slot = &mut self.assertions[artifact.index()];
        if slot.replace(assertion).is_some() {
            return Err(ProbeError::DuplicateClass {
                class: artifact.label(),
            });
        }
        Ok(())
    }

    /// Finishes the complete assertion vector into its single opaque digest.
    ///
    /// # Errors
    ///
    /// Returns [`ProbeError::MissingClass`] for any unobserved artifact and
    /// [`ProbeError::Canonicalization`] when the canonical record cannot be
    /// serialized.
    pub fn finish(self) -> Result<BlobDigest, ProbeError> {
        let mut artifacts = BTreeMap::new();
        for artifact in FastMathProbeArtifact::ALL {
            let observed = self.assertions[artifact.index()].ok_or(ProbeError::MissingClass {
                class: artifact.label(),
            })?;
            artifacts.insert(artifact.label(), observed.label());
        }
        let record = FastMathProbeRecordV0 {
            protocol: FAST_MATH_PROBE_PROTOCOL_V0,
            artifacts,
        };
        let bytes = canonical_json::to_vec(&record).map_err(|_| ProbeError::Canonicalization)?;
        Ok(BlobDigest::digest(&bytes))
    }
}

/// The reviewed capability-vector dispatch protocol identifier.
pub const CAPABILITY_VECTOR_PROBE_PROTOCOL_V0: &str = "capability-vector-dispatch-v0";

/// One stable OS capability-surface key in canonical order.
///
/// Membership is part of the reviewed evidence: adding a key is a new
/// protocol revision. The absent/present split keeps hosts without a key
/// representable instead of unrecordable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CapabilityVectorKey {
    /// `hw.optional.neon`.
    Neon,
    /// `hw.optional.arm.FEAT_FP16`.
    FeatFp16,
    /// `hw.optional.arm.FEAT_AES`.
    FeatAes,
    /// `hw.optional.arm.FEAT_PMULL`.
    FeatPmull,
    /// `hw.optional.arm.FEAT_SHA1`.
    FeatSha1,
    /// `hw.optional.arm.FEAT_SHA256`.
    FeatSha256,
    /// `hw.optional.arm.FEAT_SHA3`.
    FeatSha3,
    /// `hw.optional.arm.FEAT_SHA512`.
    FeatSha512,
    /// `hw.optional.arm.FEAT_BF16`.
    FeatBf16,
    /// `hw.optional.arm.FEAT_I8MM`.
    FeatI8mm,
    /// `hw.optional.armv8_1_atomics` (LLVM `FEAT_LSE`).
    Armv81Atomics,
}

impl CapabilityVectorKey {
    /// All keys in their frozen canonical order.
    pub const ALL: [Self; 11] = [
        Self::Neon,
        Self::FeatFp16,
        Self::FeatAes,
        Self::FeatPmull,
        Self::FeatSha1,
        Self::FeatSha256,
        Self::FeatSha3,
        Self::FeatSha512,
        Self::FeatBf16,
        Self::FeatI8mm,
        Self::Armv81Atomics,
    ];

    /// Returns the stable OS sysctl identifier for this key.
    #[must_use]
    pub const fn sysctl_name(self) -> &'static str {
        match self {
            Self::Neon => "hw.optional.neon",
            Self::FeatFp16 => "hw.optional.arm.FEAT_FP16",
            Self::FeatAes => "hw.optional.arm.FEAT_AES",
            Self::FeatPmull => "hw.optional.arm.FEAT_PMULL",
            Self::FeatSha1 => "hw.optional.arm.FEAT_SHA1",
            Self::FeatSha256 => "hw.optional.arm.FEAT_SHA256",
            Self::FeatSha3 => "hw.optional.arm.FEAT_SHA3",
            Self::FeatSha512 => "hw.optional.arm.FEAT_SHA512",
            Self::FeatBf16 => "hw.optional.arm.FEAT_BF16",
            Self::FeatI8mm => "hw.optional.arm.FEAT_I8MM",
            Self::Armv81Atomics => "hw.optional.armv8_1_atomics",
        }
    }

    /// Returns this key's fixed position in the canonical inventory.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Neon => 0,
            Self::FeatFp16 => 1,
            Self::FeatAes => 2,
            Self::FeatPmull => 3,
            Self::FeatSha1 => 4,
            Self::FeatSha256 => 5,
            Self::FeatSha3 => 6,
            Self::FeatSha512 => 7,
            Self::FeatBf16 => 8,
            Self::FeatI8mm => 9,
            Self::Armv81Atomics => 10,
        }
    }
}

/// The observed value of one capability-surface key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilityObservation {
    /// The key exists and reports exactly `1`.
    Present,
    /// The key is missing from the OS surface or does not report `1`.
    NotPresent,
}

impl CapabilityObservation {
    /// Returns the canonical observation token used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Present => "present",
            Self::NotPresent => "not_present",
        }
    }

    /// Classifies a raw sysctl reading into a closed observation.
    ///
    /// A missing key (`None`) is an honest surface fact, not a failure;
    /// anything other than exactly `1` records as not present.
    #[must_use]
    pub fn from_sysctl_reading(reading: Option<&str>) -> Self {
        match reading.map(str::trim) {
            Some("1") => Self::Present,
            _ => Self::NotPresent,
        }
    }
}

/// The declared backend identity bound into the capability vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredBackendIdentity {
    /// The scalar-only reference adapter backend.
    ReferenceScalarBackend,
    /// The Candle CPU attested backend on Apple silicon.
    CandleCpuAppleAarch64Backend,
}

impl DeclaredBackendIdentity {
    /// Returns the canonical backend token used in the digest recipe.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ReferenceScalarBackend => "reference_scalar_backend",
            Self::CandleCpuAppleAarch64Backend => "candle_cpu_apple_aarch64_backend",
        }
    }

    /// Resolves a canonical backend label back to its identity.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        let all = [
            Self::ReferenceScalarBackend,
            Self::CandleCpuAppleAarch64Backend,
        ];
        all.into_iter().find(|identity| identity.label() == label)
    }
}

/// Failure while assembling a capability-vector dispatch classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CapabilityProbeError {
    /// One capability key was supplied more than once.
    #[error("capability observation was supplied more than once: {key}")]
    DuplicateKey {
        /// The duplicated stable OS key name.
        key: &'static str,
    },
    /// One capability key was never supplied.
    #[error("capability observation is absent: {key}")]
    MissingKey {
        /// The absent stable OS key name.
        key: &'static str,
    },
    /// The canonical capability record could not be serialized.
    #[error("capability vector could not be canonicalized")]
    Canonicalization,
}

#[derive(Serialize)]
struct CapabilityVectorRecordV0<'a> {
    protocol: &'static str,
    backend: &'a str,
    capabilities: BTreeMap<&'a str, &'a str>,
}

/// Ordered builder for the canonical capability-vector dispatch digest.
#[derive(Debug, Clone)]
pub struct CapabilityVectorDispatchProbeV0 {
    observations: [Option<CapabilityObservation>; CapabilityVectorKey::ALL.len()],
    backend: Option<DeclaredBackendIdentity>,
}

impl Default for CapabilityVectorDispatchProbeV0 {
    fn default() -> Self {
        Self::new()
    }
}

impl CapabilityVectorDispatchProbeV0 {
    /// Begins an empty capability vector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            observations: [None; CapabilityVectorKey::ALL.len()],
            backend: None,
        }
    }

    /// Declares the reviewed backend identity exactly once.
    ///
    /// # Errors
    ///
    /// Returns [`CapabilityProbeError::DuplicateKey`] with the sentinel key
    /// name when a backend was already declared.
    pub fn declare_backend(
        &mut self,
        backend: DeclaredBackendIdentity,
    ) -> Result<(), CapabilityProbeError> {
        if self.backend.replace(backend).is_some() {
            return Err(CapabilityProbeError::DuplicateKey { key: "backend" });
        }
        Ok(())
    }

    /// Records the observation for one fixed capability key.
    ///
    /// # Errors
    ///
    /// Returns [`CapabilityProbeError::DuplicateKey`] when the key was
    /// already recorded.
    pub fn record_observation(
        &mut self,
        key: CapabilityVectorKey,
        observation: CapabilityObservation,
    ) -> Result<(), CapabilityProbeError> {
        let slot = &mut self.observations[key.index()];
        if slot.replace(observation).is_some() {
            return Err(CapabilityProbeError::DuplicateKey {
                key: key.sysctl_name(),
            });
        }
        Ok(())
    }

    /// Finishes the complete capability vector into its single opaque digest.
    ///
    /// # Errors
    ///
    /// Returns [`CapabilityProbeError::MissingKey`] for any undeclared
    /// backend or unobserved key and
    /// [`CapabilityProbeError::Canonicalization`] when the canonical record
    /// cannot be serialized.
    pub fn finish(self) -> Result<BlobDigest, CapabilityProbeError> {
        let backend = self
            .backend
            .ok_or(CapabilityProbeError::MissingKey { key: "backend" })?;
        let mut capabilities = BTreeMap::new();
        for key in CapabilityVectorKey::ALL {
            let observed =
                self.observations[key.index()].ok_or(CapabilityProbeError::MissingKey {
                    key: key.sysctl_name(),
                })?;
            capabilities.insert(key.sysctl_name(), observed.label());
        }
        let record = CapabilityVectorRecordV0 {
            protocol: CAPABILITY_VECTOR_PROBE_PROTOCOL_V0,
            backend: backend.label(),
            capabilities,
        };
        let bytes =
            canonical_json::to_vec(&record).map_err(|_| CapabilityProbeError::Canonicalization)?;
        Ok(BlobDigest::digest(&bytes))
    }
}

/// The reviewed Rust-compiler identity protocol identifier.
pub const RUST_COMPILER_IDENTITY_PROTOCOL_V0: &str = "rustc-version-host-v0";

#[derive(Serialize)]
struct RustCompilerIdentityRecordV0<'a> {
    protocol: &'static str,
    version: &'a str,
    host: &'a str,
}

/// Digests the canonical pinned-compiler identity from `rustc -Vv` output.
///
/// The reviewed expectation binds the exact compiler version line and host
/// triple — what "same compiler" means under a pinned channel — rather than
/// the machine-local rustup-managed binary bytes. The version line is the
/// full `rustc -V` form including the commit hash, so any toolchain update
/// changes the identity and forces a reviewed registry commit.
///
/// # Errors
///
/// Returns [`ProbeError::Canonicalization`] when the canonical record cannot
/// be serialized.
pub fn rust_compiler_identity_v0(
    version_line: &str,
    host_triple: &str,
) -> Result<BlobDigest, ProbeError> {
    let record = RustCompilerIdentityRecordV0 {
        protocol: RUST_COMPILER_IDENTITY_PROTOCOL_V0,
        version: version_line.trim(),
        host: host_triple.trim(),
    };
    let bytes = canonical_json::to_vec(&record).map_err(|_| ProbeError::Canonicalization)?;
    Ok(BlobDigest::digest(&bytes))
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

    #[test]
    fn fast_math_absence_vectors_finish_deterministically() {
        let mut first = FastMathAbsenceProbeV0::new();
        let mut second = FastMathAbsenceProbeV0::new();
        for artifact in FastMathProbeArtifact::ALL {
            first
                .record(artifact, FastMathAbsenceAssertion::Absent)
                .expect("first assertion");
            second
                .record(artifact, FastMathAbsenceAssertion::Absent)
                .expect("second assertion");
        }
        let first_digest = first.finish().expect("complete assertions");
        let second_digest = second.finish().expect("complete assertions");
        assert_eq!(first_digest, second_digest);

        let mut present = FastMathAbsenceProbeV0::new();
        for artifact in FastMathProbeArtifact::ALL {
            present
                .record(
                    artifact,
                    if artifact == FastMathProbeArtifact::FmaContractionSource {
                        FastMathAbsenceAssertion::Present
                    } else {
                        FastMathAbsenceAssertion::Absent
                    },
                )
                .expect("present assertion");
        }
        assert_ne!(
            present.finish().expect("divergent assertions"),
            first_digest
        );
    }

    #[test]
    fn fast_math_absence_partial_and_duplicate_inputs_fail_closed() {
        let mut probe = FastMathAbsenceProbeV0::new();
        probe
            .record(
                FastMathProbeArtifact::FmaContractionSource,
                FastMathAbsenceAssertion::Absent,
            )
            .expect("first assertion");
        assert_eq!(
            probe.record(
                FastMathProbeArtifact::FmaContractionSource,
                FastMathAbsenceAssertion::Absent
            ),
            Err(ProbeError::DuplicateClass {
                class: "fma_contraction_source"
            })
        );
        let empty = FastMathAbsenceProbeV0::new();
        assert_eq!(
            empty.finish(),
            Err(ProbeError::MissingClass {
                class: "fma_contraction_source"
            })
        );
    }

    #[test]
    fn capability_vectors_bind_backend_and_observations_deterministically() {
        let observed = |probe: &mut CapabilityVectorDispatchProbeV0| {
            probe
                .declare_backend(DeclaredBackendIdentity::CandleCpuAppleAarch64Backend)
                .expect("one backend declaration");
            for key in CapabilityVectorKey::ALL {
                let observation = if key == CapabilityVectorKey::FeatI8mm {
                    CapabilityObservation::NotPresent
                } else {
                    CapabilityObservation::Present
                };
                probe
                    .record_observation(key, observation)
                    .expect("one observation");
            }
        };
        let mut first = CapabilityVectorDispatchProbeV0::new();
        let mut second = CapabilityVectorDispatchProbeV0::new();
        observed(&mut first);
        observed(&mut second);
        let first_digest = first.finish().expect("complete vector");
        let second_digest = second.finish().expect("complete vector");
        assert_eq!(first_digest, second_digest);
        let baseline = first_digest;

        let mut flipped = CapabilityVectorDispatchProbeV0::new();
        flipped
            .declare_backend(DeclaredBackendIdentity::CandleCpuAppleAarch64Backend)
            .expect("backend declaration");
        for key in CapabilityVectorKey::ALL {
            let observation = if key == CapabilityVectorKey::Neon {
                CapabilityObservation::NotPresent
            } else {
                CapabilityObservation::Present
            };
            flipped
                .record_observation(key, observation)
                .expect("flipped observation");
        }
        assert_ne!(
            flipped.finish().expect("flipped vector"),
            baseline,
            "a single flipped key must change the digest"
        );

        let mut other_backend = CapabilityVectorDispatchProbeV0::new();
        other_backend
            .declare_backend(DeclaredBackendIdentity::ReferenceScalarBackend)
            .expect("other backend");
        for key in CapabilityVectorKey::ALL {
            other_backend
                .record_observation(key, CapabilityObservation::Present)
                .expect("observation");
        }
        let mut same_observations = CapabilityVectorDispatchProbeV0::new();
        same_observations
            .declare_backend(DeclaredBackendIdentity::CandleCpuAppleAarch64Backend)
            .expect("same observations backend");
        for key in CapabilityVectorKey::ALL {
            same_observations
                .record_observation(key, CapabilityObservation::Present)
                .expect("observation");
        }
        assert_ne!(
            other_backend.finish().expect("other-backend vector"),
            same_observations.finish().expect("candle-backend vector"),
            "the declared backend must be part of the identity"
        );
    }

    #[test]
    fn capability_vector_missing_or_duplicate_input_fails_closed() {
        let probe = CapabilityVectorDispatchProbeV0::new();
        assert_eq!(
            probe.finish(),
            Err(CapabilityProbeError::MissingKey { key: "backend" })
        );
        let mut probe = CapabilityVectorDispatchProbeV0::new();
        probe
            .declare_backend(DeclaredBackendIdentity::ReferenceScalarBackend)
            .expect("backend");
        assert_eq!(
            probe.finish(),
            Err(CapabilityProbeError::MissingKey {
                key: "hw.optional.neon",
            })
        );
        let mut probe = CapabilityVectorDispatchProbeV0::new();
        probe
            .declare_backend(DeclaredBackendIdentity::ReferenceScalarBackend)
            .expect("backend");
        probe
            .record_observation(CapabilityVectorKey::Neon, CapabilityObservation::Present)
            .expect("first neon observation");
        assert_eq!(
            probe.record_observation(CapabilityVectorKey::Neon, CapabilityObservation::NotPresent),
            Err(CapabilityProbeError::DuplicateKey {
                key: "hw.optional.neon"
            })
        );
    }

    #[test]
    fn sysctl_readings_classify_into_closed_observations() {
        assert_eq!(
            CapabilityObservation::from_sysctl_reading(Some("1\n")),
            CapabilityObservation::Present
        );
        assert_eq!(
            CapabilityObservation::from_sysctl_reading(Some(" 1")),
            CapabilityObservation::Present
        );
        for reading in [Some("0"), Some(""), Some("\n"), Some("2"), None] {
            assert_eq!(
                CapabilityObservation::from_sysctl_reading(reading),
                CapabilityObservation::NotPresent,
                "reading {reading:?} is not an exact presence"
            );
        }
    }

    #[test]
    fn capability_key_names_are_stable_os_identifiers() {
        assert_eq!(CapabilityVectorKey::ALL.len(), 11);
        assert_eq!(CapabilityVectorKey::Neon.sysctl_name(), "hw.optional.neon");
        assert_eq!(
            CapabilityVectorKey::Armv81Atomics.sysctl_name(),
            "hw.optional.armv8_1_atomics"
        );
        for (index, key) in CapabilityVectorKey::ALL.into_iter().enumerate() {
            assert_eq!(key.index(), index);
        }
        assert!(DeclaredBackendIdentity::from_label("reference_scalar_backend").is_some());
        assert!(DeclaredBackendIdentity::from_label("nonsense").is_none());
    }

    #[test]
    fn rust_compiler_identity_recipe_is_the_documented_canonical_bytes() {
        let identity = rust_compiler_identity_v0(
            "rustc 1.94.0 (4a4ef493e 2026-03-02)",
            "aarch64-apple-darwin",
        )
        .expect("pinned toolchain identity canonicalizes");
        // Independently computed over the exact documented canonical bytes.
        let expected = BlobDigest::digest(
            br#"{"host":"aarch64-apple-darwin","protocol":"rustc-version-host-v0","version":"rustc 1.94.0 (4a4ef493e 2026-03-02)"}"#,
        );
        assert_eq!(identity, expected);
        assert_eq!(
            identity.to_string(),
            "af7d322e6c7c1eabbfd90accc757bec57a88e106ed6a2971a75e6f864ab65afb"
        );

        // Surrounding whitespace is trimmed; content differences are not.
        assert_eq!(
            rust_compiler_identity_v0(
                "  rustc 1.94.0 (4a4ef493e 2026-03-02)\n",
                " aarch64-apple-darwin ",
            )
            .expect("trimmed identity canonicalizes"),
            identity
        );
        let other_version = rust_compiler_identity_v0(
            "rustc 1.95.0 (0000000000 2026-06-01)",
            "aarch64-apple-darwin",
        )
        .expect("other version canonicalizes");
        assert_ne!(other_version, identity);
        let other_host =
            rust_compiler_identity_v0("rustc 1.94.0 (4a4ef493e 2026-03-02)", "x86_64-apple-darwin")
                .expect("other host canonicalizes");
        assert_ne!(other_host, identity);
    }
}
