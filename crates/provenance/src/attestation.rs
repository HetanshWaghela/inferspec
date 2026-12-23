//! Canonical local build-attestation data with no executable authority.

use std::fmt;

use inferspec_schema::BlobDigest;
use inferspec_schema::canonical_json::{self, CanonicalJsonError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ReviewedProfileId;

const ATTESTATION_SCHEMA: &str = "inferspec.local-build-attestation";
const ATTESTATION_VERSION: u32 = 0;

/// A closed reason why a required local fact is not established.
///
/// This is intentionally a reason category, not a captured command, path,
/// environment value, credential, or tool diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableReason {
    /// No accepted audit establishes the field's semantics.
    AuditNotAccepted,
    /// A required platform capability is absent or cannot be queried.
    CapabilityUnavailable,
    /// The reviewed controlled build did not produce the fact.
    ControlledBuildUnavailable,
    /// The component cannot be resolved as a finite closure.
    ClosureUnresolvable,
    /// The observed component was not a regular non-symlink file.
    NonRegularOrSymlink,
    /// A required tool or tool identity is unavailable.
    ReviewedToolUnavailable,
}

/// A closed reason why a field does not apply to one reviewed profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NonApplicabilityBasis {
    /// The reviewed profile has no native-code component for this fact.
    NoNativeComponent,
    /// The reviewed profile has no loader-managed component for this fact.
    NoDynamicLoaderComponent,
    /// The reviewed profile does not use sampling because it is greedy-only.
    GreedyOnly,
}

/// One required local fact represented without a raw value.
///
/// This is intentionally a read-only attestation detail. Production callers
/// cannot construct it by arranging arbitrary state values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvidenceState {
    /// An opaque identity was observed by the controlled build.
    Recorded {
        /// Digest of the exact reviewed value or canonical subrecord.
        digest: BlobDigest,
    },
    /// This pin does not apply for the closed stated basis.
    NotApplicable {
        /// Closed profile-specific basis.
        basis: NonApplicabilityBasis,
    },
    /// The fact could not be established and therefore cannot match.
    Unavailable {
        /// Closed non-secret reason category.
        reason: UnavailableReason,
    },
}

impl EvidenceState {
    pub(crate) const fn recorded(digest: BlobDigest) -> Self {
        Self::Recorded { digest }
    }

    pub(crate) const fn not_applicable(basis: NonApplicabilityBasis) -> Self {
        Self::NotApplicable { basis }
    }

    pub(crate) const fn unavailable(reason: UnavailableReason) -> Self {
        Self::Unavailable { reason }
    }
}

/// A required fact bound by a local build attestation.
///
/// Batch, ubatch, thread, seed, and greedy requirements remain represented by
/// the exact schema-owned requirements digest. The facts here bind the local
/// source/build/closure/dispatch plane without duplicating that fixture schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fact {
    /// Immutable reviewed source-tree identity.
    SourceTree,
    /// Immutable controlled build-recipe identity.
    BuildRecipe,
    /// Locked dependency, vendor, and submodule inventory identity.
    LockedInputs,
    /// Rust toolchain identity.
    RustToolchain,
    /// Rust compiler identity.
    RustCompiler,
    /// Native compiler and linker identity.
    NativeToolchain,
    /// Effective build flags and feature-graph identity.
    BuildFlags,
    /// Selected backend identity.
    Backend,
    /// Built adapter executable identity.
    Executable,
    /// Requested Rust ISA policy identity.
    RequestedRustIsa,
    /// Effective Rust ISA witness identity.
    EffectiveRustIsa,
    /// Native or C++ ISA policy identity.
    NativeIsa,
    /// Runtime capability and dispatch identity.
    RuntimeDispatch,
    /// FMA-contraction policy identity.
    FmaContraction,
    /// Fast-math policy identity.
    FastMath,
    /// Configured and effective attention-path identity.
    AttentionPath,
    /// Greedy/tie or seed/sampling policy identity.
    SamplingPolicy,
    /// Prefill/decode thread-policy identity.
    ThreadPolicy,
    /// Affinity-policy identity; current profiles use `not_pinned`.
    AffinityPolicy,
}

impl Fact {
    /// All facts in stable canonical order.
    pub const ALL: [Self; 19] = [
        Self::SourceTree,
        Self::BuildRecipe,
        Self::LockedInputs,
        Self::RustToolchain,
        Self::RustCompiler,
        Self::NativeToolchain,
        Self::BuildFlags,
        Self::Backend,
        Self::Executable,
        Self::RequestedRustIsa,
        Self::EffectiveRustIsa,
        Self::NativeIsa,
        Self::RuntimeDispatch,
        Self::FmaContraction,
        Self::FastMath,
        Self::AttentionPath,
        Self::SamplingPolicy,
        Self::ThreadPolicy,
        Self::AffinityPolicy,
    ];
}

/// One fact observed by a fresh local controlled build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AttestedFact {
    fact: Fact,
    state: EvidenceState,
}

impl AttestedFact {
    pub(crate) const fn new(fact: Fact, state: EvidenceState) -> Self {
        Self { fact, state }
    }

    /// Returns this fact's closed name.
    #[must_use]
    pub const fn fact(&self) -> Fact {
        self.fact
    }

    /// Returns this fact's evidence state.
    #[must_use]
    pub const fn state(&self) -> EvidenceState {
        self.state
    }
}

/// The role of one member of the recursively resolved loader closure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureComponentKind {
    /// The adapter executable itself.
    Executable,
    /// The platform dynamic loader.
    DynamicLoader,
    /// An ordinary required native library.
    OrdinaryLibrary,
    /// A weak library resolved for this reviewed profile.
    WeakLibrary,
    /// A re-exported library resolved for this reviewed profile.
    ReexportedLibrary,
    /// Another reviewed runtime component.
    RuntimeComponent,
}

/// The reviewed recursive closure-manifest format.
///
/// It identifies a closure traversal and loader-resolution rule, not a path,
/// command, operating-system version, or launch primitive. W1.2 must later
/// bind verified opened files to a private launch copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureManifestFormat {
    /// The reviewed Apple dyld recursive-resolution format.
    AppleDyldV0,
    /// A source-controlled synthetic format used only for contract testing.
    SyntheticV0,
}

/// The safe identity status of one resolved closure component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClosureStatus {
    /// The component was identified as a regular non-symlink file.
    RegularNonSymlink,
    /// The component was missing when the evidence was captured.
    Missing,
    /// The component was a symbolic link and is therefore not admitted.
    Symlink,
    /// The component could not be safely resolved or identified.
    Unverifiable,
    /// The component is resident in the booted dyld shared cache and was
    /// identified by its per-image UUID plus the cache aggregate identity
    /// (accepted `AppleDyldCacheV0` semantics).
    CacheResident,
}

/// One ordered member of a recursive native/runtime/dynamic-loader closure.
///
/// It contains no pathname or loader command. `ordinal` gives the canonical
/// reviewed traversal order, which makes reordering observable rather than an
/// implementation detail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClosureComponent {
    ordinal: u32,
    kind: ClosureComponentKind,
    identity: EvidenceState,
    status: ClosureStatus,
}

impl ClosureComponent {
    pub(crate) const fn new(
        ordinal: u32,
        kind: ClosureComponentKind,
        identity: EvidenceState,
        status: ClosureStatus,
    ) -> Self {
        Self {
            ordinal,
            kind,
            identity,
            status,
        }
    }

    /// Returns the stable recursive traversal ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// Returns the component role.
    #[must_use]
    pub const fn kind(&self) -> ClosureComponentKind {
        self.kind
    }

    /// Returns the component's opaque identity state.
    #[must_use]
    pub const fn identity(&self) -> EvidenceState {
        self.identity
    }

    /// Returns the component safety status.
    #[must_use]
    pub const fn status(&self) -> ClosureStatus {
        self.status
    }
}

/// One local closure manifest. It is not a fixture or replay bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClosureManifest {
    format: ClosureManifestFormat,
    components: Vec<ClosureComponent>,
}

impl ClosureManifest {
    pub(crate) fn new(format: ClosureManifestFormat, components: Vec<ClosureComponent>) -> Self {
        Self { format, components }
    }

    /// Returns the source-controlled closure traversal format.
    #[must_use]
    pub const fn format(&self) -> ClosureManifestFormat {
        self.format
    }

    /// Returns closure components in their observed order.
    #[must_use]
    pub fn components(&self) -> &[ClosureComponent] {
        &self.components
    }
}

/// A local canonical build attestation. It is not deserializable user input.
///
/// The constructor accepts only opaque identities and deliberately has no
/// executable path, command, URL, credentials, or environment value. A caller
/// that serializes these canonical bytes is still responsible for keeping them
/// in launcher-owned local build evidence; the bytes grant no authority.
///
/// ```compile_fail
/// use inferspec_provenance::BuildAttestation;
/// let forged = BuildAttestation::new();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BuildAttestation {
    schema: &'static str,
    schema_version: u32,
    profile: ReviewedProfileId,
    requirements_digest: BlobDigest,
    facts: Vec<AttestedFact>,
    closure: ClosureManifest,
    /// This marker is deliberately not serialized. Canonical bytes retained
    /// for inspection are data only; only a source-controlled capture path can
    /// produce an object that admission will consider.
    #[serde(skip)]
    capture: CaptureStatus,
}

/// Whether an attestation object was issued by the controlled capture path.
///
/// Persisted canonical bytes intentionally do not carry this authority. A
/// later replay implementation must re-establish it through a separately
/// accepted local-evidence import and launch-binding design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureStatus {
    /// The object was constructed by the source-controlled capture path.
    Controlled,
    /// The object was parsed only for test/retention inspection.
    RetainedUnsealed,
}

impl BuildAttestation {
    pub(crate) fn new(
        profile: ReviewedProfileId,
        requirements_digest: BlobDigest,
        facts: Vec<AttestedFact>,
        closure: ClosureManifest,
    ) -> Self {
        Self {
            schema: ATTESTATION_SCHEMA,
            schema_version: ATTESTATION_VERSION,
            profile,
            requirements_digest,
            facts,
            closure,
            capture: CaptureStatus::Controlled,
        }
    }

    /// Returns the selected source-controlled profile identifier.
    #[must_use]
    pub const fn profile(&self) -> &ReviewedProfileId {
        &self.profile
    }

    /// Returns the exact digest of the already-verified schema-owned fixture
    /// requirements document.
    #[must_use]
    pub const fn requirements_digest(&self) -> BlobDigest {
        self.requirements_digest
    }

    /// Returns local source/build facts in their observed order.
    #[must_use]
    pub fn facts(&self) -> &[AttestedFact] {
        &self.facts
    }

    /// Returns the local recursive closure manifest.
    #[must_use]
    pub const fn closure(&self) -> &ClosureManifest {
        &self.closure
    }

    /// Serializes this local evidence as strict RFC 8785 canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error only if the local record cannot be serialized as
    /// canonical JSON. Structural admission errors are intentionally reported
    /// by [`crate::admit`] as typed no-verdicts instead.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, AttestationError> {
        canonical_json::to_vec(self).map_err(AttestationError::CanonicalJson)
    }

    /// Parses an exact canonical local-attestation v0 record as retained
    /// evidence.
    ///
    /// This accepts data only after strict canonical parsing and validates the
    /// fixed ordered fact inventory. The returned object is deliberately
    /// unsealed and can never pass admission; sealing happens only inside the
    /// in-process controlled capture path. Retained records are audit data,
    /// not authority.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical, duplicate, reordered, unknown,
    /// missing, null, type-invalid, or structurally invalid records.
    pub fn parse_retained_evidence(bytes: &[u8]) -> Result<Self, AttestationError> {
        canonical_json::verify(bytes).map_err(AttestationError::CanonicalJson)?;
        let raw: RawBuildAttestation =
            canonical_json::from_slice(bytes).map_err(AttestationError::CanonicalJson)?;
        let value = Self {
            schema: ATTESTATION_SCHEMA,
            schema_version: ATTESTATION_VERSION,
            profile: raw.profile,
            requirements_digest: raw.requirements_digest,
            facts: raw
                .facts
                .into_iter()
                .map(|fact| AttestedFact::new(fact.fact, fact.state))
                .collect(),
            closure: ClosureManifest::new(
                raw.closure.format,
                raw.closure
                    .components
                    .into_iter()
                    .map(|component| {
                        ClosureComponent::new(
                            component.ordinal,
                            component.kind,
                            component.identity,
                            component.status,
                        )
                    })
                    .collect(),
            ),
            capture: CaptureStatus::RetainedUnsealed,
        };
        if raw.schema != ATTESTATION_SCHEMA || raw.schema_version != ATTESTATION_VERSION {
            return Err(AttestationError::Invalid("unsupported schema or version"));
        }
        value.validate_inventory()?;
        Ok(value)
    }

    /// Returns an ordinary BLAKE3 digest of this exact canonical local record.
    ///
    /// # Errors
    ///
    /// Propagates canonical serialization failure.
    pub fn digest(&self) -> Result<BlobDigest, AttestationError> {
        Ok(BlobDigest::digest(&self.canonical_bytes()?))
    }

    pub(crate) fn schema_is_current(&self) -> bool {
        self.schema == ATTESTATION_SCHEMA && self.schema_version == ATTESTATION_VERSION
    }

    pub(crate) const fn was_controlled_capture(&self) -> bool {
        matches!(self.capture, CaptureStatus::Controlled)
    }

    fn validate_inventory(&self) -> Result<(), AttestationError> {
        if self.facts.len() != Fact::ALL.len()
            || self
                .facts
                .iter()
                .zip(Fact::ALL)
                .any(|(actual, expected)| actual.fact() != expected)
        {
            return Err(AttestationError::Invalid("invalid fixed fact inventory"));
        }
        for (index, component) in self.closure.components.iter().enumerate() {
            let ordinal = u32::try_from(index)
                .map_err(|_| AttestationError::Invalid("closure ordinal overflow"))?;
            if component.ordinal() != ordinal {
                return Err(AttestationError::Invalid("invalid closure order"));
            }
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBuildAttestation {
    schema: String,
    schema_version: u32,
    profile: ReviewedProfileId,
    requirements_digest: BlobDigest,
    facts: Vec<RawAttestedFact>,
    closure: RawClosureManifest,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAttestedFact {
    fact: Fact,
    state: EvidenceState,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClosureManifest {
    format: ClosureManifestFormat,
    components: Vec<RawClosureComponent>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClosureComponent {
    ordinal: u32,
    kind: ClosureComponentKind,
    identity: EvidenceState,
    status: ClosureStatus,
}

/// Controlled construction of one local build attestation.
///
/// The builder accepts opaque facts observed by a reviewed collector; it does
/// not execute, build, spawn, open a path, read an environment value, or
/// grant authority. It is bound to a source-controlled
/// [`crate::ReviewedExecutionProfile`] from creation and constructs the fixed
/// required-fact inventory and recursively ordered closure itself.
#[derive(Debug)]
pub(crate) struct ControlledBuildAttestationBuilder {
    profile: ReviewedProfileId,
    requirements_digest: BlobDigest,
    facts: Vec<Option<EvidenceState>>,
    closure_format: Option<ClosureManifestFormat>,
    closure_components: Vec<ClosureComponent>,
}

impl ControlledBuildAttestationBuilder {
    /// Begins controlled evidence capture for one reviewed profile and one
    /// schema-owned canonical requirements digest.
    #[must_use]
    pub(crate) fn new(profile: ReviewedProfileId, requirements_digest: BlobDigest) -> Self {
        Self {
            profile,
            requirements_digest,
            facts: vec![None; Fact::ALL.len()],
            closure_format: None,
            closure_components: Vec::new(),
        }
    }

    /// Records an opaque fact identity observed by the controlled build.
    ///
    /// # Errors
    ///
    /// Returns a typed error when the fact was already observed.
    pub(crate) fn record_fact(
        &mut self,
        fact: Fact,
        digest: BlobDigest,
    ) -> Result<(), AttestationBuildError> {
        self.set_fact(fact, EvidenceState::recorded(digest))
    }

    /// Records a closed not-applicable observed fact.
    ///
    /// # Errors
    ///
    /// Returns a typed error when the fact was already observed.
    pub(crate) fn mark_fact_not_applicable(
        &mut self,
        fact: Fact,
        basis: NonApplicabilityBasis,
    ) -> Result<(), AttestationBuildError> {
        self.set_fact(fact, EvidenceState::not_applicable(basis))
    }

    /// Records an unavailable fact without leaking a raw diagnostic.
    ///
    /// # Errors
    ///
    /// Returns a typed error when the fact was already observed.
    pub(crate) fn mark_fact_unavailable(
        &mut self,
        fact: Fact,
        reason: UnavailableReason,
    ) -> Result<(), AttestationBuildError> {
        self.set_fact(fact, EvidenceState::unavailable(reason))
    }

    /// Sets the observed reviewed closure traversal format once.
    ///
    /// # Errors
    ///
    /// Returns a typed error when a format was already recorded.
    pub(crate) fn set_closure_format(
        &mut self,
        format: ClosureManifestFormat,
    ) -> Result<(), AttestationBuildError> {
        if self.closure_format.replace(format).is_some() {
            return Err(AttestationBuildError::DuplicateClosureFormat);
        }
        Ok(())
    }

    /// Appends one recursive closure component in builder-owned ordinal order.
    ///
    /// # Errors
    ///
    /// Returns a typed error if the closure would exceed its canonical ordinal
    /// range.
    pub(crate) fn push_closure_component(
        &mut self,
        kind: ClosureComponentKind,
        identity: BlobDigest,
        status: ClosureStatus,
    ) -> Result<(), AttestationBuildError> {
        let ordinal = u32::try_from(self.closure_components.len())
            .map_err(|_| AttestationBuildError::ClosureTooLarge)?;
        self.closure_components.push(ClosureComponent::new(
            ordinal,
            kind,
            EvidenceState::recorded(identity),
            status,
        ));
        Ok(())
    }

    /// Finishes a complete local attestation without granting execution
    /// authority. Admission still independently compares it to the reviewed
    /// profile and fixture contract.
    ///
    /// # Errors
    ///
    /// Returns typed validation errors for missing facts or closure evidence.
    pub(crate) fn finish(self) -> Result<BuildAttestation, AttestationBuildError> {
        let mut facts = Vec::with_capacity(Fact::ALL.len());
        for (index, fact) in Fact::ALL.into_iter().enumerate() {
            let state = self.facts[index].ok_or(AttestationBuildError::MissingFact { fact })?;
            facts.push(AttestedFact::new(fact, state));
        }
        let format = self
            .closure_format
            .ok_or(AttestationBuildError::MissingClosureFormat)?;
        if self.closure_components.is_empty() {
            return Err(AttestationBuildError::MissingClosureComponent);
        }
        Ok(BuildAttestation::new(
            self.profile,
            self.requirements_digest,
            facts,
            ClosureManifest::new(format, self.closure_components),
        ))
    }

    fn set_fact(&mut self, fact: Fact, state: EvidenceState) -> Result<(), AttestationBuildError> {
        let index = Fact::ALL
            .iter()
            .position(|candidate| *candidate == fact)
            .ok_or(AttestationBuildError::MissingFact { fact })?;
        if self.facts[index].replace(state).is_some() {
            return Err(AttestationBuildError::DuplicateFact { fact });
        }
        Ok(())
    }
}

/// Failure while completing controlled local build evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(crate) enum AttestationBuildError {
    /// One required fact was supplied more than once.
    #[error("controlled build fact was supplied more than once: {fact}")]
    DuplicateFact {
        /// Duplicate required fact.
        fact: Fact,
    },
    /// One required fact was never supplied.
    #[error("controlled build fact is absent: {fact}")]
    MissingFact {
        /// Absent required fact.
        fact: Fact,
    },
    /// A closure format was supplied more than once.
    #[error("controlled build closure format was supplied more than once")]
    DuplicateClosureFormat,
    /// No closure format was supplied.
    #[error("controlled build closure format is absent")]
    MissingClosureFormat,
    /// No closure component was supplied.
    #[error("controlled build closure is absent")]
    MissingClosureComponent,
    /// The closure has more members than its canonical ordinal can represent.
    #[error("controlled build closure exceeds the supported ordinal range")]
    ClosureTooLarge,
}

/// Failure while producing a canonical local attestation record.
#[derive(Debug, Error)]
pub enum AttestationError {
    /// Canonical JSON serialization failed.
    #[error("could not canonicalize local build attestation: {0}")]
    CanonicalJson(#[source] CanonicalJsonError),
    /// A canonical record violates the closed local-attestation v0 shape.
    #[error("invalid local build attestation: {0}")]
    Invalid(&'static str),
}

impl fmt::Display for Fact {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self {
            Self::SourceTree => "source_tree",
            Self::BuildRecipe => "build_recipe",
            Self::LockedInputs => "locked_inputs",
            Self::RustToolchain => "rust_toolchain",
            Self::RustCompiler => "rust_compiler",
            Self::NativeToolchain => "native_toolchain",
            Self::BuildFlags => "build_flags",
            Self::Backend => "backend",
            Self::Executable => "executable",
            Self::RequestedRustIsa => "requested_rust_isa",
            Self::EffectiveRustIsa => "effective_rust_isa",
            Self::NativeIsa => "native_isa",
            Self::RuntimeDispatch => "runtime_dispatch",
            Self::FmaContraction => "fma_contraction",
            Self::FastMath => "fast_math",
            Self::AttentionPath => "attention_path",
            Self::SamplingPolicy => "sampling_policy",
            Self::ThreadPolicy => "thread_policy",
            Self::AffinityPolicy => "affinity_policy",
        };
        formatter.write_str(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(label: &str) -> BlobDigest {
        BlobDigest::digest(label.as_bytes())
    }

    fn complete_attestation() -> BuildAttestation {
        let profile = ReviewedProfileId::parse("reference.scalar.v0")
            .expect("test profile identifier is bounded");
        let facts = Fact::ALL
            .into_iter()
            .map(|fact| AttestedFact::new(fact, EvidenceState::recorded(digest(&fact.to_string()))))
            .collect();
        BuildAttestation::new(
            profile,
            digest("requirements"),
            facts,
            ClosureManifest::new(
                ClosureManifestFormat::AppleDyldV0,
                vec![ClosureComponent::new(
                    0,
                    ClosureComponentKind::Executable,
                    EvidenceState::recorded(digest("executable")),
                    ClosureStatus::RegularNonSymlink,
                )],
            ),
        )
    }

    #[test]
    fn strict_parser_round_trips_and_rejects_noncanonical_or_invalid_inventory() {
        let attestation = complete_attestation();
        let bytes = attestation
            .canonical_bytes()
            .expect("canonical test record");
        let retained = BuildAttestation::parse_retained_evidence(&bytes)
            .expect("strict parser accepts its canonical output");
        assert_eq!(
            retained
                .canonical_bytes()
                .expect("re-emits canonical bytes"),
            bytes
        );
        assert!(!retained.was_controlled_capture());

        let mut whitespace = bytes.clone();
        whitespace.insert(0, b' ');
        assert!(matches!(
            BuildAttestation::parse_retained_evidence(&whitespace),
            Err(AttestationError::CanonicalJson(_))
        ));

        let mut raw: serde_json::Value = serde_json::from_slice(&bytes).expect("test JSON");
        raw["facts"].as_array_mut().expect("fact array").swap(0, 1);
        let reordered = canonical_json::to_vec(&raw).expect("canonical reordered test record");
        assert!(matches!(
            BuildAttestation::parse_retained_evidence(&reordered),
            Err(AttestationError::Invalid("invalid fixed fact inventory"))
        ));
    }
}
