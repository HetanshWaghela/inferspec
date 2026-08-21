//! Fail-closed matching of fixture requirements to local build evidence.

use inferspec_fixture::FixtureBundle;
use inferspec_schema::BlobDigest;
use inferspec_schema::execution_provenance::ExecutionProvenance;
use thiserror::Error;

#[cfg(test)]
use crate::attestation::ControlledBuildAttestationBuilder;
use crate::profile::{FactExpectation, ProfileClosureContract, ProfileContractError};
use crate::{
    AttestedFact, BuildAttestation, ClosureComponentKind, ClosureStatus, EvidenceState, Fact,
    RegistryError, ReviewedExecutionProfile, UnavailableReason, reviewed_profile,
};

/// The successful match of a local attestation to one reviewed profile.
///
/// This is evidence matching only. It is explicitly not an executable handle,
/// launch authority, replay result, comparison verdict, or repeatability proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedAttestation {
    profile_id: String,
    requirements_digest: BlobDigest,
    attestation_digest: BlobDigest,
}

impl MatchedAttestation {
    /// Returns the bounded profile identifier selected from fixture provenance.
    #[must_use]
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// Returns the canonical schema-owned required-contract digest that matched.
    #[must_use]
    pub const fn requirements_digest(&self) -> BlobDigest {
        self.requirements_digest
    }

    /// Returns the digest of the exact canonical local attestation bytes.
    #[must_use]
    pub const fn attestation_digest(&self) -> BlobDigest {
        self.attestation_digest
    }
}

/// Typed result of build-attestation matching.
pub type AdmissionResult = Result<MatchedAttestation, AdmissionNoVerdict>;

/// A fail-closed reason that provenance cannot produce a trusted admission.
///
/// Values intentionally name only a closed field/category and opaque digests;
/// they never expose executable paths, commands, URLs, credentials, or raw
/// ambient values.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AdmissionNoVerdict {
    /// Fixture provenance bytes did not meet the schema-owned strict contract.
    #[error("fixture execution provenance is malformed or unsupported")]
    MalformedProvenance,
    /// The bounded profile name has no reviewed registry entry.
    #[error("fixture names an unsupported reviewed profile: {profile}")]
    UnsupportedProfile {
        /// Bounded non-authoritative profile identifier.
        profile: String,
    },
    /// The named profile is deliberately paused.
    #[error("fixture names a paused reviewed profile: {profile}")]
    PausedProfile {
        /// Bounded non-authoritative profile identifier.
        profile: String,
    },
    /// The attestation itself is not the reviewed canonical v0 shape.
    #[error("local build attestation is malformed: {reason}")]
    MalformedAttestation {
        /// Closed structural reason category.
        reason: AttestationMalformedReason,
    },
    /// The attestation selected a different source-controlled profile.
    #[error("local build attestation profile does not match fixture provenance")]
    ProfileMismatch,
    /// The fixture's canonical required-contract digest differs from local
    /// evidence. This is not a field-by-field schema comparison.
    #[error("local build attestation requirements digest does not match fixture provenance")]
    RequirementsDigestMismatch {
        /// Opaque BLAKE3 digest of canonical schema-owned requirements expected
        /// from fixture provenance.
        expected: BlobDigest,
        /// Opaque BLAKE3 digest observed in the local attestation.
        actual: BlobDigest,
    },
    /// Strict fixture requirements differ from the source-controlled expected
    /// requirements for the reviewed profile. An attestation may not redefine
    /// this profile contract by echoing caller requirements.
    #[error("fixture required contract does not match the reviewed profile")]
    ProfileRequirementsMismatch {
        /// Opaque digest of the source-controlled profile requirement object.
        expected: BlobDigest,
        /// Opaque digest of the strict fixture requirement object.
        actual: BlobDigest,
    },
    /// The source-controlled profile's checked-in requirements cannot be
    /// canonically validated. Caller data is never used as a fallback.
    #[error("reviewed profile requirements are unavailable")]
    ProfileRequirementsUnavailable,
    /// The fixture's generator identity is not the profile's exact
    /// source-controlled generator identity.
    #[error("fixture generator identity does not match the reviewed profile")]
    GeneratorIdentityMismatch {
        /// Opaque digest of the exact reviewed generator identity record.
        expected: BlobDigest,
        /// Opaque digest of the fixture generator identity record.
        actual: BlobDigest,
    },
    /// An expected or observed required fact is unavailable. Two unavailable
    /// values never match.
    #[error("required local fact is unavailable: {fact}")]
    RequiredFactUnavailable {
        /// The required fact that failed closed.
        fact: Fact,
        /// Whether the source-controlled contract or observed evidence was
        /// unavailable.
        side: EvidenceSide,
        /// Closed non-secret unavailable category.
        reason: UnavailableReason,
    },
    /// A recorded fact did not equal its source-controlled opaque identity.
    #[error("recorded local fact does not match: {fact}")]
    FactDigestMismatch {
        /// The mismatching required fact.
        fact: Fact,
        /// Expected opaque identity.
        expected: BlobDigest,
        /// Observed opaque identity.
        actual: BlobDigest,
    },
    /// A recorded/not-applicable state differs from the reviewed contract.
    #[error("local fact state does not match: {fact}")]
    FactStateMismatch {
        /// The mismatching required fact.
        fact: Fact,
    },
    /// A local-only fact must be freshly observed as a digest.
    #[error("required local fact was not freshly recorded: {fact}")]
    FactMustBeRecorded {
        /// The local fact that lacks a fresh observed identity.
        fact: Fact,
    },
    /// The profile requires a closure proof that is not available.
    #[error("required native/runtime/loader closure is unavailable")]
    ClosureUnavailable {
        /// Closed non-secret reason category.
        reason: UnavailableReason,
    },
    /// A reviewed closure format differs from the observed traversal format.
    #[error("closure manifest format does not match the reviewed profile")]
    ClosureFormatMismatch,
    /// A reviewed closure component is absent.
    #[error("closure component is missing at ordinal {ordinal}")]
    ClosureMissing {
        /// Stable recursive closure ordinal.
        ordinal: u32,
    },
    /// A closure component was a symbolic link.
    #[error("closure component is a symbolic link at ordinal {ordinal}")]
    ClosureSymlink {
        /// Stable recursive closure ordinal.
        ordinal: u32,
    },
    /// A closure component cannot be verified as a regular file.
    #[error("closure component is unverifiable at ordinal {ordinal}")]
    ClosureUnverifiable {
        /// Stable recursive closure ordinal.
        ordinal: u32,
    },
    /// The observed closure component role differs from the reviewed manifest.
    #[error("closure component role does not match at ordinal {ordinal}")]
    ClosureKindMismatch {
        /// Stable recursive closure ordinal.
        ordinal: u32,
        /// Expected source-controlled component role.
        expected: ClosureComponentKind,
        /// Actual observed component role.
        actual: ClosureComponentKind,
    },
    /// A closure component's identity was unavailable.
    #[error("closure component identity is unavailable at ordinal {ordinal}")]
    ClosureComponentUnavailable {
        /// Stable recursive closure ordinal.
        ordinal: u32,
        /// Closed non-secret unavailable category.
        reason: UnavailableReason,
    },
    /// A closure member must be freshly observed as a digest.
    #[error("closure component was not freshly recorded at ordinal {ordinal}")]
    ClosureComponentMustBeRecorded {
        /// Stable recursive closure ordinal.
        ordinal: u32,
    },
}

/// Which side made a required local fact unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceSide {
    /// The source-controlled reviewed profile lacks accepted proof.
    Profile,
    /// The fresh local controlled build did not establish the fact.
    Attestation,
}

/// A closed structural reason why local evidence cannot be admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestationMalformedReason {
    /// The schema/version header was not the local attestation v0 header.
    Schema,
    /// Facts were missing, duplicated, or not in the frozen canonical order.
    FactInventory,
    /// Closure members were not in their frozen recursive order.
    ClosureOrder,
    /// The record was parsed for inspection rather than issued by the
    /// source-controlled controlled-capture path.
    UnsealedCapture,
}

/// Matches canonical schema-owned fixture provenance to local build evidence.
///
/// The provenance must already have been parsed with
/// [`ExecutionProvenance::from_canonical_json`]. A structurally valid legacy
/// fixture is therefore not implicitly admitted: callers must first obtain its
/// typed execution provenance from `FixtureBundle` and map a parse failure to
/// [`AdmissionNoVerdict::MalformedProvenance`].
///
/// # Errors
///
/// Returns a typed no-verdict for every unsupported, unavailable, malformed,
/// mismatched, or closure-ineligible condition. A success is matching evidence
/// only and grants no process-launch authority.
pub fn admit(provenance: &ExecutionProvenance, attestation: &BuildAttestation) -> AdmissionResult {
    let profile = reviewed_profile(provenance.reviewed_profile_id()).map_err(map_registry_error)?;
    let fixture_requirements_digest = provenance
        .requirements_digest()
        .map_err(|_| AdmissionNoVerdict::MalformedProvenance)?;
    let profile_requirements_digest = profile
        .expected_requirements_digest()
        .map_err(map_profile_contract_error)?;
    if profile_requirements_digest != fixture_requirements_digest {
        return Err(AdmissionNoVerdict::ProfileRequirementsMismatch {
            expected: profile_requirements_digest,
            actual: fixture_requirements_digest,
        });
    }
    ensure_generator_matches(&profile, provenance)?;
    admit_profile(&profile, profile_requirements_digest, attestation)
}

/// Begins a source-profile-bound controlled local evidence capture.
///
/// It resolves the fixture's bounded profile through the source-controlled
/// registry and verifies the fixture required-contract digest before returning
/// a builder. It does not execute, build, spawn, open a path, or grant any
/// execution authority.
///
/// # Errors
///
/// Returns a typed no-verdict for malformed provenance, paused/unsupported
/// profile, or a requirement-contract mismatch. The caller cannot provide an
/// arbitrary profile identifier or requirements digest to this API.
#[cfg(test)]
pub(crate) fn begin_controlled_build_attestation(
    provenance: &ExecutionProvenance,
) -> Result<ControlledBuildAttestationBuilder, AdmissionNoVerdict> {
    let profile = reviewed_profile(provenance.reviewed_profile_id()).map_err(map_registry_error)?;
    let fixture_requirements_digest = provenance
        .requirements_digest()
        .map_err(|_| AdmissionNoVerdict::MalformedProvenance)?;
    let profile_requirements_digest = profile
        .expected_requirements_digest()
        .map_err(map_profile_contract_error)?;
    if profile_requirements_digest != fixture_requirements_digest {
        return Err(AdmissionNoVerdict::ProfileRequirementsMismatch {
            expected: profile_requirements_digest,
            actual: fixture_requirements_digest,
        });
    }
    ensure_generator_matches(&profile, provenance)?;
    Ok(ControlledBuildAttestationBuilder::new(
        profile.id().clone(),
        profile_requirements_digest,
    ))
}

/// Re-verifies a fixture's structural bundle and then matches its strict v0
/// execution provenance to local build evidence.
///
/// This is intentionally not a launcher: opening or matching a bundle does not
/// select a program, inspect a path, or grant execution authority. In
/// particular, legacy structural bundles remain valid [`FixtureBundle`] data
/// but return [`AdmissionNoVerdict::MalformedProvenance`] here because they do
/// not carry the strict W1.1b execution-provenance contract.
///
/// # Errors
///
/// Returns a typed no-verdict if the fixture's verified provenance cannot be
/// parsed as the strict v0 contract, or for any later admission mismatch.
pub fn admit_fixture(bundle: &FixtureBundle, attestation: &BuildAttestation) -> AdmissionResult {
    let provenance = bundle
        .execution_provenance()
        .map_err(|_| AdmissionNoVerdict::MalformedProvenance)?;
    admit(&provenance, attestation)
}

fn map_registry_error(error: RegistryError) -> AdmissionNoVerdict {
    match error {
        RegistryError::Unsupported { profile } => AdmissionNoVerdict::UnsupportedProfile {
            profile: profile.to_string(),
        },
        RegistryError::Paused { profile } => AdmissionNoVerdict::PausedProfile {
            profile: profile.to_string(),
        },
    }
}

fn map_profile_contract_error(_error: ProfileContractError) -> AdmissionNoVerdict {
    AdmissionNoVerdict::ProfileRequirementsUnavailable
}

fn ensure_generator_matches(
    profile: &ReviewedExecutionProfile,
    provenance: &ExecutionProvenance,
) -> Result<(), AdmissionNoVerdict> {
    let expected = profile.expected_generator();
    if provenance.generation() == &expected {
        return Ok(());
    }
    Err(AdmissionNoVerdict::GeneratorIdentityMismatch {
        expected: generator_identity_digest(&expected)?,
        actual: generator_identity_digest(provenance.generation())?,
    })
}

fn generator_identity_digest(
    identity: &inferspec_schema::GenerationIdentity,
) -> Result<BlobDigest, AdmissionNoVerdict> {
    let bytes = inferspec_schema::canonical_json::to_vec(identity)
        .map_err(|_| AdmissionNoVerdict::MalformedProvenance)?;
    Ok(BlobDigest::digest(&bytes))
}

fn admit_profile(
    profile: &ReviewedExecutionProfile,
    profile_requirements_digest: BlobDigest,
    attestation: &BuildAttestation,
) -> AdmissionResult {
    validate_attestation_shape(attestation)?;
    if attestation.profile() != profile.id() {
        return Err(AdmissionNoVerdict::ProfileMismatch);
    }
    if attestation.requirements_digest() != profile_requirements_digest {
        return Err(AdmissionNoVerdict::RequirementsDigestMismatch {
            expected: profile_requirements_digest,
            actual: attestation.requirements_digest(),
        });
    }

    let closure_contract =
        profile
            .closure_contract()
            .ok_or(AdmissionNoVerdict::ClosureUnavailable {
                reason: UnavailableReason::AuditNotAccepted,
            })?;
    match_closure(
        attestation.closure().components(),
        attestation.closure().format(),
        &closure_contract,
    )?;
    for attested in attestation.facts() {
        match_state(attested, profile.expected_fact(attested.fact()))?;
    }

    let attestation_digest =
        attestation
            .digest()
            .map_err(|_| AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::Schema,
            })?;
    Ok(MatchedAttestation {
        profile_id: profile.id().to_string(),
        requirements_digest: profile_requirements_digest,
        attestation_digest,
    })
}

fn validate_attestation_shape(attestation: &BuildAttestation) -> Result<(), AdmissionNoVerdict> {
    if !attestation.schema_is_current() {
        return Err(AdmissionNoVerdict::MalformedAttestation {
            reason: AttestationMalformedReason::Schema,
        });
    }
    if !attestation.was_controlled_capture() {
        return Err(AdmissionNoVerdict::MalformedAttestation {
            reason: AttestationMalformedReason::UnsealedCapture,
        });
    }
    let expected_facts = Fact::ALL;
    if attestation.facts().len() != expected_facts.len()
        || attestation
            .facts()
            .iter()
            .zip(expected_facts)
            .any(|(actual, expected)| actual.fact() != expected)
    {
        return Err(AdmissionNoVerdict::MalformedAttestation {
            reason: AttestationMalformedReason::FactInventory,
        });
    }
    for (index, component) in attestation.closure().components().iter().enumerate() {
        let expected_ordinal =
            u32::try_from(index).map_err(|_| AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::ClosureOrder,
            })?;
        if component.ordinal() != expected_ordinal {
            return Err(AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::ClosureOrder,
            });
        }
    }
    Ok(())
}

fn match_state(
    attested: &AttestedFact,
    expected: FactExpectation,
) -> Result<(), AdmissionNoVerdict> {
    let fact = attested.fact();
    match expected {
        FactExpectation::MustBeRecorded => match attested.state() {
            EvidenceState::Recorded { .. } => Ok(()),
            EvidenceState::Unavailable { reason } => {
                Err(AdmissionNoVerdict::RequiredFactUnavailable {
                    fact,
                    side: EvidenceSide::Attestation,
                    reason,
                })
            }
            EvidenceState::NotApplicable { .. } => {
                Err(AdmissionNoVerdict::FactMustBeRecorded { fact })
            }
        },
        FactExpectation::Exact(expected) => match (expected, attested.state()) {
            (EvidenceState::Unavailable { reason }, _) => {
                Err(AdmissionNoVerdict::RequiredFactUnavailable {
                    fact,
                    side: EvidenceSide::Profile,
                    reason,
                })
            }
            (_, EvidenceState::Unavailable { reason }) => {
                Err(AdmissionNoVerdict::RequiredFactUnavailable {
                    fact,
                    side: EvidenceSide::Attestation,
                    reason,
                })
            }
            (
                EvidenceState::Recorded { digest: expected },
                EvidenceState::Recorded { digest: actual },
            ) if expected == actual => Ok(()),
            (
                EvidenceState::Recorded { digest: expected },
                EvidenceState::Recorded { digest: actual },
            ) => Err(AdmissionNoVerdict::FactDigestMismatch {
                fact,
                expected,
                actual,
            }),
            (
                EvidenceState::NotApplicable { basis: expected },
                EvidenceState::NotApplicable { basis: actual },
            ) if expected == actual => Ok(()),
            _ => Err(AdmissionNoVerdict::FactStateMismatch { fact }),
        },
    }
}

pub(crate) fn match_closure(
    components: &[crate::ClosureComponent],
    observed_format: crate::ClosureManifestFormat,
    expected: &ProfileClosureContract,
) -> Result<(), AdmissionNoVerdict> {
    if observed_format != expected.format() {
        return Err(AdmissionNoVerdict::ClosureFormatMismatch);
    }
    if components.len() < expected.components().len() {
        return Err(AdmissionNoVerdict::ClosureMissing {
            ordinal: u32::try_from(components.len()).map_err(|_| {
                AdmissionNoVerdict::MalformedAttestation {
                    reason: AttestationMalformedReason::ClosureOrder,
                }
            })?,
        });
    }
    if components.len() > expected.components().len() {
        return Err(AdmissionNoVerdict::ClosureUnavailable {
            reason: UnavailableReason::ClosureUnresolvable,
        });
    }
    for (component, expected_component) in components.iter().zip(expected.components()) {
        match component.status() {
            ClosureStatus::RegularNonSymlink => {}
            ClosureStatus::Missing => {
                return Err(AdmissionNoVerdict::ClosureMissing {
                    ordinal: component.ordinal(),
                });
            }
            ClosureStatus::Symlink => {
                return Err(AdmissionNoVerdict::ClosureSymlink {
                    ordinal: component.ordinal(),
                });
            }
            ClosureStatus::Unverifiable => {
                return Err(AdmissionNoVerdict::ClosureUnverifiable {
                    ordinal: component.ordinal(),
                });
            }
        }
        if component.kind() != expected_component.kind() {
            return Err(AdmissionNoVerdict::ClosureKindMismatch {
                ordinal: component.ordinal(),
                expected: expected_component.kind(),
                actual: component.kind(),
            });
        }
        match component.identity() {
            EvidenceState::Unavailable { reason } => {
                return Err(AdmissionNoVerdict::ClosureComponentUnavailable {
                    ordinal: component.ordinal(),
                    reason,
                });
            }
            EvidenceState::NotApplicable { .. } => {
                return Err(AdmissionNoVerdict::ClosureComponentMustBeRecorded {
                    ordinal: component.ordinal(),
                });
            }
            EvidenceState::Recorded { .. } => {}
        }
    }
    Ok(())
}

impl std::fmt::Display for AttestationMalformedReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Schema => "unsupported schema",
            Self::FactInventory => "invalid fact inventory",
            Self::ClosureOrder => "invalid recursive closure order",
            Self::UnsealedCapture => "unsealed retained attestation",
        })
    }
}

#[cfg(test)]
mod track2_tests {
    use std::fs;

    use super::*;
    use crate::attestation::AttestationBuildError;
    use crate::profile::synthetic_profile;
    use crate::{ClosureComponent, ClosureManifest, ClosureManifestFormat, EvidenceState};
    use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
    use inferspec_schema::{ExecutionProvenance, canonical_json};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    fn digest(label: &str) -> BlobDigest {
        BlobDigest::digest(label.as_bytes())
    }

    fn reference_profile() -> ReviewedExecutionProfile {
        let id = inferspec_schema::ReviewedProfileId::parse("reference.scalar.v0")
            .expect("source-controlled profile ID is valid");
        reviewed_profile(&id).expect("reference profile is reviewed")
    }

    fn provenance(profile: &ReviewedExecutionProfile, required: &Value) -> ExecutionProvenance {
        let generation = serde_json::to_value(profile.expected_generator())
            .expect("source-controlled generator identity serializes");
        let value = json!({
            "schema": "inferspec.execution-provenance",
            "version": 0,
            "generation": generation,
            "reviewed_profile": profile.id().as_str(),
            "required": required,
            "advisory": {"labels": {"fixture_purpose": "provenance_test"}}
        });
        let bytes = canonical_json::to_vec(&value).expect("canonical test provenance");
        ExecutionProvenance::from_canonical_json(&bytes).expect("valid strict test provenance")
    }

    fn expected_provenance(profile: &ReviewedExecutionProfile) -> ExecutionProvenance {
        let required = serde_json::to_value(profile.expected_requirements())
            .expect("profile requirements serialize");
        provenance(profile, &required)
    }

    fn bundle_for(provenance: &ExecutionProvenance) -> (TempDir, TempDir, FixtureBundle) {
        let source_root = tempfile::tempdir().expect("temporary source directory");
        let model = source_root.path().join("model.safetensors");
        let config = source_root.path().join("config.json");
        let tokenizer = source_root.path().join("tokenizer.json");
        let weights = source_root.path().join("weights.bin");
        fs::write(&model, [1_u8]).expect("model source");
        fs::write(&config, br#"{"model_type":"inferspec-v0"}"#).expect("config source");
        fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).expect("tokenizer source");
        fs::write(&weights, [2_u8]).expect("weight source");
        let sources = FixtureSources::new_with_execution_provenance(
            model,
            config,
            tokenizer,
            br#"{"kind":"prefill","schema":"inferspec.scenario","tokens":[1],"version":0}"#
                .to_vec(),
            weights,
            provenance,
        )
        .expect("strict fixture sources");
        let store_root = tempfile::tempdir().expect("temporary fixture store");
        let handle = FixtureStore::new(store_root.path())
            .expect("fixture store")
            .publish(&sources)
            .expect("fixture publication");
        let bundle = FixtureBundle::open(handle.path()).expect("fixture opening");
        (source_root, store_root, bundle)
    }

    fn echoed_attestation(
        profile: &ReviewedExecutionProfile,
        requirements_digest: BlobDigest,
    ) -> BuildAttestation {
        BuildAttestation::new(
            profile.id().clone(),
            requirements_digest,
            Vec::new(),
            ClosureManifest::new(ClosureManifestFormat::AppleDyldV0, Vec::new()),
        )
    }

    fn synthetic_components(profile: &ReviewedExecutionProfile) -> Vec<ClosureComponent> {
        profile
            .closure_contract()
            .expect("synthetic profile has an audited closure contract")
            .components()
            .iter()
            .enumerate()
            .map(|(ordinal, component)| {
                ClosureComponent::new(
                    u32::try_from(ordinal).expect("small test closure"),
                    component.kind(),
                    EvidenceState::recorded(digest(&format!("observed-closure-{ordinal}"))),
                    ClosureStatus::RegularNonSymlink,
                )
            })
            .collect()
    }

    fn synthetic_attestation(
        profile: &ReviewedExecutionProfile,
        components: Vec<ClosureComponent>,
    ) -> BuildAttestation {
        let facts = Fact::ALL
            .into_iter()
            .map(|fact| {
                let state = match profile.expected_fact(fact) {
                    FactExpectation::Exact(state) => state,
                    FactExpectation::MustBeRecorded => {
                        EvidenceState::recorded(digest(&format!("observed-{fact}")))
                    }
                };
                AttestedFact::new(fact, state)
            })
            .collect();
        BuildAttestation::new(
            profile.id().clone(),
            profile
                .expected_requirements_digest()
                .expect("synthetic requirements are canonical"),
            facts,
            ClosureManifest::new(
                profile
                    .closure_contract()
                    .expect("synthetic profile has an audited closure contract")
                    .format(),
                components,
            ),
        )
    }

    #[test]
    fn all_profile_required_groups_reject_valid_fixture_changes_even_when_echoed() {
        let profile = reference_profile();
        let base = serde_json::to_value(profile.expected_requirements())
            .expect("profile requirements serialize");
        let changes: [fn(&mut Value); 7] = [
            |required| required["batch_ubatch"]["value"]["batch_size"] = json!(2),
            |required| required["threads_affinity"]["value"]["prefill_threads"] = json!(2),
            |required| {
                required["rust_isa"]["value"]["compiler"]["identity"] =
                    json!("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210");
            },
            |required| required["native_build"]["reason"] = json!("not_observable"),
            |required| required["runtime_dispatch"]["reason"] = json!("not_observable"),
            |required| required["attention"]["value"]["effective"] = json!("flash"),
            |required| {
                required["sampling"]["value"]["decoding"] = json!({"kind": "seeded", "seed": 7});
            },
        ];
        for change in changes {
            let mut required = base.clone();
            change(&mut required);
            let provenance = provenance(&profile, &required);
            let attestation = echoed_attestation(
                &profile,
                provenance
                    .requirements_digest()
                    .expect("valid requirements"),
            );
            let (_source, _store, bundle) = bundle_for(&provenance);
            assert!(matches!(
                admit_fixture(&bundle, &attestation),
                Err(AdmissionNoVerdict::ProfileRequirementsMismatch { .. })
            ));
        }
    }

    #[test]
    fn profile_contract_mismatch_precedes_any_attestation_shape() {
        let profile = reference_profile();
        let mut required = serde_json::to_value(profile.expected_requirements())
            .expect("profile requirements serialize");
        required["batch_ubatch"]["value"]["batch_size"] = json!(2);
        let provenance = provenance(&profile, &required);
        assert!(matches!(
            admit(
                &provenance,
                &echoed_attestation(
                    &profile,
                    provenance
                        .requirements_digest()
                        .expect("valid requirements"),
                ),
            ),
            Err(AdmissionNoVerdict::ProfileRequirementsMismatch { .. })
        ));
    }

    #[test]
    fn source_controlled_generator_identity_rejects_a_typed_mismatch() {
        let profile = reference_profile();
        let expected = expected_provenance(&profile);
        let bytes = expected
            .canonical_json()
            .expect("expected provenance is canonical");
        let mut changed: Value = serde_json::from_slice(&bytes).expect("expected provenance JSON");
        changed["generation"]["identity"] =
            json!("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210");
        let changed = canonical_json::to_vec(&changed).expect("canonical changed provenance");
        let changed = ExecutionProvenance::from_canonical_json(&changed)
            .expect("generator identity remains syntactically valid");
        assert!(matches!(
            begin_controlled_build_attestation(&changed),
            Err(AdmissionNoVerdict::GeneratorIdentityMismatch { .. })
        ));
    }

    #[test]
    fn controlled_real_profile_capture_is_bound_and_honestly_unavailable() {
        let profile = reference_profile();
        let provenance = expected_provenance(&profile);
        let mut builder = begin_controlled_build_attestation(&provenance)
            .expect("profile-bound controlled builder");
        for fact in Fact::ALL {
            match profile.expected_fact(fact) {
                FactExpectation::Exact(EvidenceState::Recorded { digest }) => {
                    builder.record_fact(fact, digest)
                }
                FactExpectation::Exact(EvidenceState::NotApplicable { basis }) => {
                    builder.mark_fact_not_applicable(fact, basis)
                }
                FactExpectation::Exact(EvidenceState::Unavailable { reason }) => {
                    builder.mark_fact_unavailable(fact, reason)
                }
                FactExpectation::MustBeRecorded => {
                    builder.record_fact(fact, digest(&fact.to_string()))
                }
            }
            .expect("one fact per controlled capture");
        }
        // The real profile deliberately has no audited recursive closure, so
        // no syntactic executable/loader prefix can advance it to fact
        // matching.
        let attestation = builder.finish().expect_err("closure evidence is absent");
        assert!(matches!(
            attestation,
            AttestationBuildError::MissingClosureFormat
        ));
        let mut builder = begin_controlled_build_attestation(&provenance)
            .expect("profile-bound controlled builder");
        for fact in Fact::ALL {
            match profile.expected_fact(fact) {
                FactExpectation::Exact(EvidenceState::Recorded { digest }) => {
                    builder.record_fact(fact, digest)
                }
                FactExpectation::Exact(EvidenceState::NotApplicable { basis }) => {
                    builder.mark_fact_not_applicable(fact, basis)
                }
                FactExpectation::Exact(EvidenceState::Unavailable { reason }) => {
                    builder.mark_fact_unavailable(fact, reason)
                }
                FactExpectation::MustBeRecorded => {
                    builder.record_fact(fact, digest(&fact.to_string()))
                }
            }
            .expect("one fact per controlled capture");
        }
        builder
            .set_closure_format(ClosureManifestFormat::AppleDyldV0)
            .expect("one fake closure format");
        for kind in [
            ClosureComponentKind::Executable,
            ClosureComponentKind::DynamicLoader,
        ] {
            builder
                .push_closure_component(
                    kind,
                    digest(&format!("fake-{kind:?}")),
                    ClosureStatus::RegularNonSymlink,
                )
                .expect("one fake closure component");
        }
        let malformed = builder
            .finish()
            .expect("complete fake closure evidence serializes");
        assert!(matches!(
            admit(&provenance, &malformed),
            Err(AdmissionNoVerdict::ClosureUnavailable {
                reason: UnavailableReason::AuditNotAccepted,
            })
        ));
    }

    #[test]
    fn controlled_builder_reports_absent_evidence() {
        let profile = reference_profile();
        let provenance = expected_provenance(&profile);
        let builder = begin_controlled_build_attestation(&provenance)
            .expect("profile-bound controlled builder");
        assert_eq!(
            builder.finish(),
            Err(AttestationBuildError::MissingFact {
                fact: Fact::SourceTree,
            })
        );
    }

    #[test]
    fn production_closure_matching_accepts_and_rejects_synthetic_contracts() {
        let profile = synthetic_profile();
        let requirements = profile
            .expected_requirements_digest()
            .expect("synthetic requirements");
        assert!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, synthetic_components(&profile)),
            )
            .is_ok()
        );

        let mut changed = synthetic_components(&profile);
        changed[0] = ClosureComponent::new(
            0,
            ClosureComponentKind::Executable,
            EvidenceState::recorded(digest("changed")),
            ClosureStatus::RegularNonSymlink,
        );
        assert!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, changed),
            )
            .is_ok()
        );

        let mut symlink = synthetic_components(&profile);
        symlink[0] = ClosureComponent::new(
            0,
            ClosureComponentKind::Executable,
            symlink[0].identity(),
            ClosureStatus::Symlink,
        );
        assert!(matches!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, symlink),
            ),
            Err(AdmissionNoVerdict::ClosureSymlink { ordinal: 0 })
        ));

        let mut missing = synthetic_components(&profile);
        missing[0] = ClosureComponent::new(
            0,
            ClosureComponentKind::Executable,
            missing[0].identity(),
            ClosureStatus::Missing,
        );
        assert!(matches!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, missing),
            ),
            Err(AdmissionNoVerdict::ClosureMissing { ordinal: 0 })
        ));

        let mut unverified = synthetic_components(&profile);
        unverified[0] = ClosureComponent::new(
            0,
            ClosureComponentKind::Executable,
            unverified[0].identity(),
            ClosureStatus::Unverifiable,
        );
        assert!(matches!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, unverified),
            ),
            Err(AdmissionNoVerdict::ClosureUnverifiable { ordinal: 0 })
        ));

        let mut unordered = synthetic_components(&profile);
        unordered[0] = ClosureComponent::new(
            1,
            ClosureComponentKind::Executable,
            unordered[0].identity(),
            ClosureStatus::RegularNonSymlink,
        );
        assert!(matches!(
            admit_profile(
                &profile,
                requirements,
                &synthetic_attestation(&profile, unordered),
            ),
            Err(AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::ClosureOrder,
            })
        ));
    }

    #[test]
    fn retained_forged_must_be_recorded_data_cannot_match_a_future_profile() {
        let profile = synthetic_profile();
        let requirements = profile
            .expected_requirements_digest()
            .expect("synthetic requirements");
        let sealed = synthetic_attestation(&profile, synthetic_components(&profile));
        let bytes = sealed
            .canonical_bytes()
            .expect("controlled synthetic evidence serializes");
        let retained = BuildAttestation::parse_retained_evidence(&bytes)
            .expect("retained data remains strictly parseable for tests");

        // `synthetic.contract.v0` is deliberately the future-available control:
        // it has must-recorded executable and dispatch facts and no unavailable
        // FMA gate.  Re-parsed canonical data still cannot impersonate the
        // source-controlled capture object that issued it.
        assert!(matches!(
            admit_profile(&profile, requirements, &retained),
            Err(AdmissionNoVerdict::MalformedAttestation {
                reason: AttestationMalformedReason::UnsealedCapture,
            })
        ));
    }

    #[test]
    fn real_profiles_and_paused_llama_remain_honest() {
        let reference = reference_profile();
        let candle_id = inferspec_schema::ReviewedProfileId::parse("candle.apple-aarch64.v0")
            .expect("candle profile ID is valid");
        let candle = reviewed_profile(&candle_id).expect("candle profile is reviewed");
        assert_eq!(
            candle.build_lanes(),
            &[
                crate::profile::BuildLane::CandleTargetGenericPlusFp16,
                crate::profile::BuildLane::CandleHostSupportGeneric,
            ]
        );
        for profile in [reference, candle] {
            assert_eq!(
                profile.availability(),
                crate::CandidateAvailability::RequiredFactUnavailable {
                    fact: Fact::FmaContraction,
                    reason: UnavailableReason::AuditNotAccepted,
                }
            );
        }
        let llama = inferspec_schema::ReviewedProfileId::parse("llama-cpp.paused.v0")
            .expect("llama profile ID is valid");
        assert!(matches!(
            reviewed_profile(&llama),
            Err(RegistryError::Paused { .. })
        ));
    }
}
