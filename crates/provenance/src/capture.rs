//! Production issuance of sealed local build attestations.
//!
//! Sealing happens only inside the process that performs a genuine controlled
//! capture. A caller supplies opaque observed identities for exactly the facts
//! its reviewed profile marks as inherently local observations; every other
//! required fact is derived from the source-controlled profile itself, so
//! caller data can never relax a reviewed pin. Retained canonical bytes are
//! data only: parsing them back yields an unsealed record that admission
//! always rejects as an unsealed capture.
//!
//! This module never selects an executable, reads a path, launches a process,
//! or grants execution authority. A profile whose recursive closure contract
//! has not been source-controlled cannot be captured at all; manufacturing
//! closure members without one would fabricate evidence.

use std::collections::BTreeMap;

use inferspec_schema::BlobDigest;
use thiserror::Error;

use crate::admission::match_closure;
use crate::attestation::{
    AttestationBuildError, BuildAttestation, ClosureComponent, ClosureComponentKind,
    ClosureManifest, ClosureManifestFormat, ClosureStatus, EvidenceState,
};
use crate::profile::{RegistryError, reviewed_profile};
use crate::{Fact, ReviewedProfileId};

/// Failure while issuing a sealed local build attestation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CaptureError {
    /// The identifier is not in the source-controlled reviewed registry.
    #[error("reviewed execution profile is unsupported")]
    UnsupportedProfile,
    /// The identifier names a deliberately paused engine.
    #[error("reviewed execution profile remains paused")]
    PausedProfile,
    /// The source-controlled requirements could not be canonicalized.
    #[error("reviewed execution requirements are unavailable")]
    RequirementsUnavailable,
    /// The profile has no reviewed recursive closure contract yet, so no
    /// honest closure manifest can exist for it.
    #[error("reviewed closure contract is unavailable for this profile")]
    ClosureContractUnavailable,
    /// A fact the profile requires as a fresh observation was not supplied.
    #[error("controlled build observation is absent: {fact}")]
    MissingObservation {
        /// Required freshly observed fact.
        fact: Fact,
    },
    /// A value was supplied for a fact the profile pins exactly; caller data
    /// may not override a reviewed identity.
    #[error("unexpected observation for a profile-pinned fact: {fact}")]
    UnexpectedObservation {
        /// Profile-pinned fact that must not carry caller data.
        fact: Fact,
    },
    /// The supplied closure does not satisfy the reviewed contract.
    #[error("observed closure does not satisfy the reviewed contract")]
    ClosureContractViolation,
    /// One required fact was supplied more than once by the reviewed builder.
    #[error("controlled build fact was supplied more than once: {fact}")]
    DuplicateFact {
        /// Duplicated required fact.
        fact: Fact,
    },
    /// One required fact was never supplied to the controlled builder.
    #[error("controlled build fact is absent: {fact}")]
    MissingFact {
        /// Absent required fact.
        fact: Fact,
    },
    /// No closure component was supplied to the reviewed builder.
    #[error("controlled build closure is absent")]
    MissingClosureComponent,
    /// The closure has more members than its canonical ordinal can represent.
    #[error("controlled build closure exceeds the supported ordinal range")]
    ClosureTooLarge,
}

impl From<AttestationBuildError> for CaptureError {
    fn from(error: AttestationBuildError) -> Self {
        match error {
            AttestationBuildError::DuplicateFact { fact } => Self::DuplicateFact { fact },
            AttestationBuildError::MissingFact { fact } => Self::MissingFact { fact },
            AttestationBuildError::DuplicateClosureFormat
            | AttestationBuildError::MissingClosureFormat => Self::ClosureContractViolation,
            AttestationBuildError::MissingClosureComponent => Self::MissingClosureComponent,
            AttestationBuildError::ClosureTooLarge => Self::ClosureTooLarge,
        }
    }
}

/// One observed recursive closure assembled through the reviewed path.
///
/// It carries opaque component identities in canonical traversal order and no
/// pathname, loader command, URL, credential, or environment value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewedClosure {
    format: ClosureManifestFormat,
    components: Vec<(ClosureComponentKind, BlobDigest, ClosureStatus)>,
}

impl ReviewedClosure {
    /// Returns the reviewed traversal format.
    #[must_use]
    pub const fn format(&self) -> ClosureManifestFormat {
        self.format
    }

    /// Returns the number of observed components.
    #[must_use]
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// Returns whether any component was observed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    fn manifest(&self) -> ClosureManifest {
        let components = self
            .components
            .iter()
            .enumerate()
            .map(|(ordinal, (kind, identity, status))| {
                ClosureComponent::new(
                    u32::try_from(ordinal)
                        .expect("component count fits the canonical ordinal range"),
                    *kind,
                    EvidenceState::recorded(*identity),
                    *status,
                )
            })
            .collect();
        ClosureManifest::new(self.format, components)
    }
}

/// Reviewed construction path for one observed recursive closure.
///
/// It exists so production callers can assemble observed traversal evidence
/// without gaining arbitrary constructors for the underlying attestation
/// types. Ordinals are assigned in push order and are part of the canonical
/// evidence.
#[derive(Debug)]
pub struct ReviewedClosureBuilder {
    format: ClosureManifestFormat,
    components: Vec<(ClosureComponentKind, BlobDigest, ClosureStatus)>,
}

impl ReviewedClosureBuilder {
    /// Begins one observed traversal in the reviewed format.
    #[must_use]
    pub fn new(format: ClosureManifestFormat) -> Self {
        Self {
            format,
            components: Vec::new(),
        }
    }

    /// Appends one resolved component with its opaque observed identity.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::ClosureTooLarge`] when the canonical ordinal
    /// range is exhausted.
    pub fn component(
        &mut self,
        kind: ClosureComponentKind,
        identity: BlobDigest,
        status: ClosureStatus,
    ) -> Result<&mut Self, CaptureError> {
        if self.components.len() == u32::MAX as usize {
            return Err(CaptureError::ClosureTooLarge);
        }
        self.components.push((kind, identity, status));
        Ok(self)
    }

    /// Finishes the observed traversal without granting any authority.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::MissingClosureComponent`] when no component was
    /// recorded.
    pub fn finish(&self) -> Result<ReviewedClosure, CaptureError> {
        if self.components.is_empty() {
            return Err(CaptureError::MissingClosureComponent);
        }
        Ok(ReviewedClosure {
            format: self.format,
            components: self.components.clone(),
        })
    }
}

/// Issues one sealed local build attestation for a reviewed profile.
///
/// Every fact the profile pins with a source-controlled exact expectation is
/// derived from the registry; the caller supplies opaque identities only for
/// the facts marked as inherently local observations and the recursively
/// ordered closure it actually resolved. The returned object is sealed for
/// in-process admission only; serializing it produces ordinary retained data
/// that can never pass admission after reparse.
///
/// # Errors
///
/// Returns a typed [`CaptureError`] for unsupported or paused profiles,
/// missing reviewed closure contracts, missing or unexpected observations,
/// contract-violating closures, and incomplete fact inventories.
pub fn capture_attestation(
    profile_id: &ReviewedProfileId,
    observed: &BTreeMap<Fact, BlobDigest>,
    closure: &ReviewedClosure,
) -> Result<BuildAttestation, CaptureError> {
    let profile = match reviewed_profile(profile_id) {
        Ok(profile) => profile,
        Err(RegistryError::Unsupported { .. }) => return Err(CaptureError::UnsupportedProfile),
        Err(RegistryError::Paused { .. }) => return Err(CaptureError::PausedProfile),
    };
    let requirements_digest = profile
        .expected_requirements_digest()
        .map_err(|_| CaptureError::RequirementsUnavailable)?;
    let contract = profile
        .closure_contract()
        .ok_or(CaptureError::ClosureContractUnavailable)?;
    let manifest = closure.manifest();
    match_closure(manifest.components(), manifest.format(), &contract)
        .map_err(|_| CaptureError::ClosureContractViolation)?;

    let mut builder = crate::attestation::ControlledBuildAttestationBuilder::new(
        profile.id().clone(),
        requirements_digest,
    );
    builder.set_closure_format(closure.format)?;
    for (kind, identity, status) in &closure.components {
        builder.push_closure_component(*kind, *identity, *status)?;
    }
    for fact in Fact::ALL {
        match profile.expected_fact(fact) {
            crate::profile::FactExpectation::MustBeRecorded => {
                let digest = observed
                    .get(&fact)
                    .ok_or(CaptureError::MissingObservation { fact })?;
                builder.record_fact(fact, *digest)?;
            }
            crate::profile::FactExpectation::Exact(state) => {
                if observed.contains_key(&fact) {
                    return Err(CaptureError::UnexpectedObservation { fact });
                }
                match state {
                    EvidenceState::Recorded { digest } => builder.record_fact(fact, digest)?,
                    EvidenceState::NotApplicable { basis } => {
                        builder.mark_fact_not_applicable(fact, basis)?;
                    }
                    EvidenceState::Unavailable { reason } => {
                        builder.mark_fact_unavailable(fact, reason)?;
                    }
                }
            }
        }
    }
    let attestation = builder.finish()?;
    debug_assert_eq!(attestation.requirements_digest(), requirements_digest);
    Ok(attestation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::synthetic_profile;
    use crate::{AdmissionNoVerdict, AdmissionResult, AttestationMalformedReason, admit};
    use inferspec_schema::{ExecutionProvenance, canonical_json};

    fn digest(label: &str) -> BlobDigest {
        BlobDigest::digest(label.as_bytes())
    }

    fn synthetic_closure() -> ReviewedClosure {
        let mut builder = ReviewedClosureBuilder::new(ClosureManifestFormat::SyntheticV0);
        builder
            .component(
                ClosureComponentKind::Executable,
                digest("observed-closure-0"),
                ClosureStatus::RegularNonSymlink,
            )
            .expect("first test component")
            .component(
                ClosureComponentKind::DynamicLoader,
                digest("observed-closure-1"),
                ClosureStatus::RegularNonSymlink,
            )
            .expect("second test component");
        builder.finish().expect("complete test closure")
    }

    fn synthetic_observations() -> BTreeMap<Fact, BlobDigest> {
        BTreeMap::from([
            (Fact::Executable, digest("observed-executable")),
            (Fact::RuntimeDispatch, digest("observed-runtime-dispatch")),
        ])
    }

    fn synthetic_provenance() -> ExecutionProvenance {
        let profile = synthetic_profile();
        let generation = serde_json::to_value(profile.expected_generator())
            .expect("source-controlled generator identity serializes");
        let required = serde_json::to_value(profile.expected_requirements())
            .expect("profile requirements serialize");
        let value = serde_json::json!({
            "schema": "inferspec.execution-provenance",
            "version": 0,
            "generation": generation,
            "reviewed_profile": profile.id().as_str(),
            "required": required,
            "advisory": {"labels": {"fixture_purpose": "capture_test"}}
        });
        let bytes = canonical_json::to_vec(&value).expect("canonical test provenance");
        ExecutionProvenance::from_canonical_json(&bytes).expect("valid strict test provenance")
    }

    #[test]
    fn captured_synthetic_attestation_admits_end_to_end() {
        let profile = synthetic_profile();
        let attestation = capture_attestation(
            profile.id(),
            &synthetic_observations(),
            &synthetic_closure(),
        )
        .expect("synthetic profile completes capture");
        assert_eq!(attestation.profile(), profile.id());

        let provenance = synthetic_provenance();
        let admitted: AdmissionResult = admit(&provenance, &attestation);
        let matched = admitted.expect("captured evidence admits against its fixture contract");
        assert_eq!(matched.profile_id(), profile.id().as_str());
        assert_eq!(
            matched.requirements_digest(),
            profile
                .expected_requirements_digest()
                .expect("canonical synthetic requirements")
        );
    }

    #[test]
    fn real_profiles_reject_a_synthetic_format_closure() {
        // Both reviewed contracts are AppleDyldV0 four-slot traversals; a
        // synthetic-format closure cannot satisfy either.
        for profile_id in ["reference.scalar.v0", "candle.apple-aarch64.v0"] {
            let id = ReviewedProfileId::parse(profile_id).expect("bounded real profile identifier");
            let error = capture_attestation(&id, &synthetic_observations(), &synthetic_closure())
                .expect_err("synthetic closure violates the reviewed real contract");
            assert_eq!(error, CaptureError::ClosureContractViolation);
        }
    }

    #[test]
    fn real_reference_capture_rejects_a_wrong_format_closure() {
        let reference = ReviewedProfileId::parse("reference.scalar.v0")
            .expect("bounded reference profile identifier");
        // The reviewed reference contract is AppleDyldV0 with a four-member
        // traversal; a synthetic-format closure cannot satisfy it.
        let error =
            capture_attestation(&reference, &synthetic_observations(), &synthetic_closure())
                .expect_err("synthetic closure violates the reviewed reference contract");
        assert_eq!(error, CaptureError::ClosureContractViolation);
    }

    #[test]
    fn paused_and_unknown_profiles_are_typed_rejections() {
        let paused = ReviewedProfileId::parse("llama-cpp.paused.v0")
            .expect("bounded paused profile identifier");
        assert_eq!(
            capture_attestation(&paused, &synthetic_observations(), &synthetic_closure())
                .expect_err("paused profiles never capture"),
            CaptureError::PausedProfile
        );

        let unknown = ReviewedProfileId::parse("unknown.profile.v0")
            .expect("bounded unknown profile identifier");
        assert_eq!(
            capture_attestation(&unknown, &synthetic_observations(), &synthetic_closure())
                .expect_err("unknown profiles never capture"),
            CaptureError::UnsupportedProfile
        );
    }

    #[test]
    fn missing_and_unexpected_observations_fail_closed() {
        let profile = synthetic_profile();

        let mut partial = synthetic_observations();
        partial.remove(&Fact::RuntimeDispatch);
        assert_eq!(
            capture_attestation(profile.id(), &partial, &synthetic_closure())
                .expect_err("missing local observation"),
            CaptureError::MissingObservation {
                fact: Fact::RuntimeDispatch
            }
        );

        let mut extra = synthetic_observations();
        extra.insert(Fact::Backend, digest("caller-supplied-backend"));
        assert_eq!(
            capture_attestation(profile.id(), &extra, &synthetic_closure())
                .expect_err("pinned facts reject caller data"),
            CaptureError::UnexpectedObservation {
                fact: Fact::Backend
            }
        );
    }

    #[test]
    fn contract_violating_closures_are_rejected() {
        let profile = synthetic_profile();
        let mut builder = ReviewedClosureBuilder::new(ClosureManifestFormat::AppleDyldV0);
        builder
            .component(
                ClosureComponentKind::OrdinaryLibrary,
                digest("wrong-format-and-kind"),
                ClosureStatus::RegularNonSymlink,
            )
            .expect("single wrong component");
        let closure = builder.finish().expect("non-empty wrong closure");
        assert_eq!(
            capture_attestation(profile.id(), &synthetic_observations(), &closure)
                .expect_err("closure must satisfy the reviewed contract"),
            CaptureError::ClosureContractViolation
        );
    }

    #[test]
    fn retained_bytes_never_keep_the_seal() {
        let profile = synthetic_profile();
        let attestation = capture_attestation(
            profile.id(),
            &synthetic_observations(),
            &synthetic_closure(),
        )
        .expect("sealed capture");
        assert!(attestation.was_controlled_capture());

        let bytes = attestation.canonical_bytes().expect("canonical bytes");
        let retained = BuildAttestation::parse_retained_evidence(&bytes).expect("retained parse");
        assert!(!retained.was_controlled_capture());
        assert_eq!(
            retained.canonical_bytes().expect("stable canonical bytes"),
            bytes
        );
        let provenance = synthetic_provenance();
        assert!(matches!(
            admit(&provenance, &retained),
            Err(AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::UnsealedCapture
            })
        ));
    }

    #[test]
    fn empty_closures_are_rejected_by_the_reviewed_builder() {
        let builder = ReviewedClosureBuilder::new(ClosureManifestFormat::SyntheticV0);
        assert_eq!(
            builder.finish().expect_err("empty closure"),
            CaptureError::MissingClosureComponent
        );
    }

    #[test]
    fn captures_are_deterministic_and_derive_pinned_facts_from_the_profile() {
        // The synthetic profile pins every non-local fact as an exact recorded
        // identity; capturing twice must produce identical canonical bytes.
        let first = capture_attestation(
            synthetic_profile().id(),
            &synthetic_observations(),
            &synthetic_closure(),
        )
        .expect("first capture");
        let second = capture_attestation(
            synthetic_profile().id(),
            &synthetic_observations(),
            &synthetic_closure(),
        )
        .expect("second capture");
        assert_eq!(
            first.canonical_bytes().expect("first bytes"),
            second.canonical_bytes().expect("second bytes")
        );
        // Recorded states on pinned facts prove derivation came from the
        // profile, not from caller data.
        let backend = first
            .facts()
            .iter()
            .find(|fact| fact.fact() == Fact::Backend)
            .expect("backend fact present");
        assert!(matches!(backend.state(), EvidenceState::Recorded { .. }));
    }
}
