//! Reviewed execution identities and local build-attestation admission for
//! `InferSpec`.
//!
//! This crate is deliberately above, and independent from, the F-08 runner.
//! It never selects an executable, reads a user-provided path, launches a
//! process, or treats an attestation as execution authority.  It only records
//! canonical opaque identities and decides whether they satisfy a
//! source-controlled reviewed profile.
//!
//! Fixture provenance is owned by `inferspec-fixture`.  Callers supply the
//! exact digest of that already-verified canonical execution-requirements
//! document to [`BuildAttestation`]; this crate neither reparses nor
//! reserializes that contract.

mod admission;
mod attestation;
mod capture;
mod probe;
mod profile;

pub use admission::{
    AdmissionNoVerdict, AdmissionResult, AttestationMalformedReason, EvidenceSide,
    MatchedAttestation, admit, admit_fixture,
};
pub use attestation::{
    AttestationError, AttestedFact, BuildAttestation, ClosureComponent, ClosureComponentKind,
    ClosureManifest, ClosureManifestFormat, ClosureStatus, EvidenceState, Fact,
    NonApplicabilityBasis, UnavailableReason,
};
pub use capture::{CaptureError, ReviewedClosure, ReviewedClosureBuilder, capture_attestation};
pub use inferspec_schema::ReviewedProfileId;
pub use probe::{
    CAPABILITY_VECTOR_PROBE_PROTOCOL_V0, CapabilityObservation, CapabilityProbeError,
    CapabilityVectorDispatchProbeV0, CapabilityVectorKey, DeclaredBackendIdentity,
    FAST_MATH_PROBE_PROTOCOL_V0, FMA_PROBE_PROTOCOL_V0, FastMathAbsenceAssertion,
    FastMathAbsenceProbeV0, FastMathProbeArtifact, FmaContractionClass, FmaContractionProbeV0,
    FmaProbeClass, ProbeError, RUST_COMPILER_IDENTITY_PROTOCOL_V0, rust_compiler_identity_v0,
};
pub use profile::{
    CandidateAvailability, RegistryError, ReviewedExecutionProfile, reviewed_profile,
};
