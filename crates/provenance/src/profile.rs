//! The source-controlled reviewed execution-profile registry.

use std::collections::BTreeMap;
use std::fmt;

use inferspec_schema::canonical_json;
use inferspec_schema::execution_provenance::ThreadsAffinity;
use inferspec_schema::{
    AffinityEnforcement, AffinityPolicy, AttentionPath, AttentionRequirement, BatchUbatch,
    BlobDigest, DecodingPolicy, ExecutionRequirements, GenerationIdentity, GeneratorKind, Platform,
    RequiredPin, ReviewedProfileId, RustIsaPolicy, RustIsaRequirement, SamplingRequirement,
    TiePolicy, ToolFamily, ToolIdentity,
};
use thiserror::Error;

use crate::{
    ClosureComponentKind, ClosureManifestFormat, EvidenceState, Fact, FastMathAbsenceAssertion,
    FastMathAbsenceProbeV0, FmaContractionClass, FmaContractionProbeV0, FmaProbeClass,
    NonApplicabilityBasis, ProbeError, UnavailableReason, rust_compiler_identity_v0,
};

// These bytes are deliberately embedded from the checked-in, build-relevant
// inputs rather than represented by descriptive labels.  The resulting
// identities are source-controlled requirements, not claims about a local
// compiler binary or a completed build; those observations remain unavailable
// until a future audited collector records them.
const WORKSPACE_LOCK: &[u8] = include_bytes!("../../../Cargo.lock");
const RUST_TOOLCHAIN: &[u8] = include_bytes!("../../../rust-toolchain.toml");
const CANDLE_ADAPTER_LOCK: &[u8] = include_bytes!("../../../adapters/candle/Cargo.lock");
const CONTROLLED_BUILD_RECIPE: &[u8] = b"w1.1b/controlled-build/v0";
const REFERENCE_BUILD_REQUEST: &[u8] =
    b"cargo build --locked --package inferspec-reference-adapter";
const CANDLE_BUILD_REQUEST: &[u8] =
    b"cargo test --locked --manifest-path adapters/candle/Cargo.toml --all-features --target aarch64-apple-darwin";

// Reviewed W1.1b reference-profile probe measurements, recorded from the
// accepted auditable proofs procedure. Each constant is the measured
// classification vector from the witnessed controlled-build lane; the digest
// is derived through the tested probe vocabulary rather than pasted as opaque
// hex, so the reviewed measurement itself stays readable and the recipe stays
// enforced by tests.
//
// Reference lane (2026-08-21 evidence run, revision 09b8a5b): only the
// explicit `mul_add` anchor contracted; every plain expression kept separate
// multiply/add; no fast-math reassociation attribute appeared.
//
// Candle deliberately remains fully closed: its FMA/fast-math measurements
// exist in the same evidence run, but its reviewed closure contract does not,
// and a profile flips every gate as one set or not at all.
const REFERENCE_FMA_CONTRACTION_V0: [(FmaProbeClass, FmaContractionClass); 5] = [
    (
        FmaProbeClass::ExplicitMulAdd,
        FmaContractionClass::Contracted,
    ),
    (
        FmaProbeClass::FusedExpression,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::MixedProducts,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::SquareThenAdd,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::ChainedProducts,
        FmaContractionClass::NotContracted,
    ),
];
const REFERENCE_FAST_MATH_ABSENCE_V0: FastMathAbsenceAssertion = FastMathAbsenceAssertion::Absent;

// Candle lane measurements from the same 2026-08-21 evidence run: identical
// classification to the reference lane. Flipped together with the bin-target
// closure contract per the candle closure-contract successor.
const CANDLE_FMA_CONTRACTION_V0: [(FmaProbeClass, FmaContractionClass); 5] = [
    (
        FmaProbeClass::ExplicitMulAdd,
        FmaContractionClass::Contracted,
    ),
    (
        FmaProbeClass::FusedExpression,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::MixedProducts,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::SquareThenAdd,
        FmaContractionClass::NotContracted,
    ),
    (
        FmaProbeClass::ChainedProducts,
        FmaContractionClass::NotContracted,
    ),
];
const CANDLE_FAST_MATH_ABSENCE_V0: FastMathAbsenceAssertion = FastMathAbsenceAssertion::Absent;

// Reviewed pinned-compiler identity (rustc-version-host-v0): the exact
// version line and host triple of the toolchain pinned by
// rust-toolchain.toml. Derived through the tested probe vocabulary; a
// toolchain bump changes this expectation via a reviewed commit.
fn reviewed_rust_compiler_identity() -> BlobDigest {
    rust_compiler_identity_v0(
        "rustc 1.94.0 (4a4ef493e 2026-03-02)",
        "aarch64-apple-darwin",
    )
    .expect("source-controlled compiler identity must canonicalize")
}

fn reviewed_fma_digest(
    measured: [(FmaProbeClass, FmaContractionClass); 5],
) -> Result<BlobDigest, ProbeError> {
    let mut probe = FmaContractionProbeV0::new();
    for (class, classification) in measured {
        probe.record(class, classification)?;
    }
    probe.finish()
}

fn reviewed_fast_math_digest(
    assertion: FastMathAbsenceAssertion,
) -> Result<BlobDigest, ProbeError> {
    let mut probe = FastMathAbsenceProbeV0::new();
    probe.record(
        crate::FastMathProbeArtifact::FmaContractionSource,
        assertion,
    )?;
    probe.finish()
}

/// Why a source-controlled candidate cannot presently become a trusted subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateAvailability {
    /// The profile has no known admission blocker. This does not authorize a
    /// launch or replace a fresh local attestation.
    AvailableForEvidence,
    /// A required fact has no accepted auditable proof.
    RequiredFactUnavailable {
        /// Required field that blocks admission.
        fact: Fact,
        /// Closed, non-secret reason category.
        reason: UnavailableReason,
    },
}

/// Failure to resolve a caller-named profile through the reviewed registry.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RegistryError {
    /// The identifier is valid syntax but no reviewed profile has that name.
    #[error("reviewed execution profile is unsupported: {profile}")]
    Unsupported {
        /// The non-authoritative bounded identifier that was requested.
        profile: ReviewedProfileId,
    },
    /// The named llama.cpp profile deliberately remains paused.
    #[error("reviewed execution profile remains paused: {profile}")]
    Paused {
        /// The non-authoritative bounded identifier that was requested.
        profile: ReviewedProfileId,
    },
}

/// A source-controlled profile-contract integrity failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(crate) enum ProfileContractError {
    /// The checked-in requirements object cannot be serialized as valid strict
    /// schema-owned canonical requirements.
    #[error("reviewed profile requirements are invalid")]
    InvalidRequirements,
}

/// A reviewed execution profile built only by this source-controlled registry.
///
/// Its fields are private and it deliberately implements neither `Deserialize`
/// nor a public constructor. A fixture may name a bounded profile identifier,
/// but it cannot replace source, recipe, lock inputs, toolchain, build policy,
/// expected execution requirements, or closure policy.
///
/// ```compile_fail
/// use inferspec_provenance::ReviewedExecutionProfile;
/// let forged = ReviewedExecutionProfile {};
/// ```
///
/// ```compile_fail
/// use inferspec_provenance::ReviewedExecutionProfile;
/// fn needs_deserialization<T: serde::Deserialize<'static>>() {}
/// needs_deserialization::<ReviewedExecutionProfile>();
/// ```
#[derive(Debug, Clone)]
pub struct ReviewedExecutionProfile {
    id: ReviewedProfileId,
    kind: ProfileKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileKind {
    ReferenceScalar,
    CandleAppleAarch64,
    #[cfg(test)]
    SyntheticContract,
}

/// A source-controlled ordered closure contract.
///
/// Its component identities are opaque; it contains no file path, loader
/// command, URL, executable handle, or authority to launch anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileClosureContract {
    format: ClosureManifestFormat,
    components: Vec<ProfileClosureComponent>,
}

impl ProfileClosureContract {
    pub(crate) const fn format(&self) -> ClosureManifestFormat {
        self.format
    }

    pub(crate) fn components(&self) -> &[ProfileClosureComponent] {
        &self.components
    }
}

/// One source-controlled expected closure member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileClosureComponent {
    kind: ClosureComponentKind,
}

impl ProfileClosureComponent {
    pub(crate) const fn kind(&self) -> ClosureComponentKind {
        self.kind
    }
}

/// A source-controlled Rust build lane in the exact controlled-build order.
///
/// A lane describes a reviewed request, not a local compiler invocation or an
/// executable. The ordered sequence is part of the profile's immutable build
/// policy: Candle's target lane precedes its generic host-support lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildLane {
    /// The scalar reference adapter's only generic build request.
    ReferenceGeneric,
    /// Candle's fixed target request: generic plus the approved `fp16` feature.
    CandleTargetGenericPlusFp16,
    /// Candle's generic, feature-free host-support request.
    CandleHostSupportGeneric,
}

impl BuildLane {
    /// Returns the requested Rust ISA policy for this exact lane.
    #[must_use]
    pub const fn rust_isa(self) -> RustIsaPolicy {
        match self {
            Self::ReferenceGeneric | Self::CandleHostSupportGeneric => RustIsaPolicy::Generic,
            Self::CandleTargetGenericPlusFp16 => RustIsaPolicy::GenericPlusFp16,
        }
    }
}

/// The source-controlled expectation for one local attestation fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FactExpectation {
    /// The fresh local fact must equal this immutable reviewed identity.
    Exact(EvidenceState),
    /// The fact is inherently local and must be freshly observed as a digest.
    /// It is never satisfied by a profile-supplied placeholder identity.
    MustBeRecorded,
}

impl ReviewedExecutionProfile {
    /// Returns the bounded source-controlled identifier selected by the
    /// registry. The identifier itself grants no execution authority.
    #[must_use]
    pub const fn id(&self) -> &ReviewedProfileId {
        &self.id
    }

    /// Returns the source-controlled generator identity required by this profile.
    ///
    /// This value is one input to admission, not execution authority or proof
    /// that a local generator implementation matches the reviewed identity.
    #[must_use]
    pub fn generation_identity(&self) -> GenerationIdentity {
        self.expected_generator()
    }

    /// Returns the present fail-closed availability of this profile.
    ///
    /// The scan covers every required fact in canonical order: the first
    /// source-controlled exact-unavailable expectation names the current
    /// admission blocker. After the W1.1b probe flip the reference profile
    /// still reports unavailable through its not-yet-audited source-tree and
    /// compiler identities, and Candle additionally through its unmeasured
    /// FMA/fast-math evidence. `AvailableForEvidence` would still require a
    /// fresh local attestation and later W1.2 launch binding.
    #[must_use]
    pub fn availability(&self) -> CandidateAvailability {
        for fact in Fact::ALL {
            if let FactExpectation::Exact(EvidenceState::Unavailable { reason }) =
                self.expected_fact(fact)
            {
                return CandidateAvailability::RequiredFactUnavailable { fact, reason };
            }
        }
        CandidateAvailability::AvailableForEvidence
    }

    pub(crate) fn expected_requirements_digest(&self) -> Result<BlobDigest, ProfileContractError> {
        self.expected_requirements()
            .digest()
            .map_err(|_| ProfileContractError::InvalidRequirements)
    }

    pub(crate) fn expected_requirements(&self) -> ExecutionRequirements {
        source_requirements(self.kind)
    }

    pub(crate) fn expected_generator(&self) -> GenerationIdentity {
        GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: reviewed_identity(self.kind, "seeded-choice-generator-v0"),
        }
    }

    /// Returns the exact source-controlled build-lane sequence.
    #[must_use]
    pub fn build_lanes(&self) -> &'static [BuildLane] {
        build_lanes(self.kind)
    }

    pub(crate) fn expected_fact(&self, fact: Fact) -> FactExpectation {
        expected_fact(self.kind, fact)
    }

    pub(crate) fn closure_contract(&self) -> Option<ProfileClosureContract> {
        closure_contract(self.kind)
    }
}

/// Resolves one bounded fixture profile ID through the source-controlled
/// reviewed registry.
///
/// # Errors
///
/// Returns a typed error for unknown IDs and for the explicitly paused
/// llama.cpp identity. It never builds a profile from user data.
pub fn reviewed_profile(id: &ReviewedProfileId) -> Result<ReviewedExecutionProfile, RegistryError> {
    let kind = match id.as_str() {
        "reference.scalar.v0" => ProfileKind::ReferenceScalar,
        "candle.apple-aarch64.v0" => ProfileKind::CandleAppleAarch64,
        #[cfg(test)]
        "synthetic.contract.v0" => ProfileKind::SyntheticContract,
        "llama-cpp.paused.v0" => {
            return Err(RegistryError::Paused {
                profile: id.clone(),
            });
        }
        _ => {
            return Err(RegistryError::Unsupported {
                profile: id.clone(),
            });
        }
    };
    Ok(ReviewedExecutionProfile {
        id: id.clone(),
        kind,
    })
}

fn source_requirements(kind: ProfileKind) -> ExecutionRequirements {
    let rust_isa = match kind {
        ProfileKind::ReferenceScalar => RustIsaPolicy::Generic,
        ProfileKind::CandleAppleAarch64 => RustIsaPolicy::GenericPlusFp16,
        #[cfg(test)]
        ProfileKind::SyntheticContract => RustIsaPolicy::Generic,
    };
    ExecutionRequirements {
        batch_ubatch: RequiredPin::Recorded {
            value: BatchUbatch {
                batch_size: 1,
                ubatch_size: 1,
            },
        },
        threads_affinity: RequiredPin::Recorded {
            value: ThreadsAffinity {
                prefill_threads: 1,
                decode_threads: 1,
                policy: AffinityPolicy::NotPinned,
                enforcement: AffinityEnforcement::None,
            },
        },
        rust_isa: RequiredPin::Recorded {
            value: RustIsaRequirement {
                host: Platform::Aarch64AppleDarwin,
                target: Platform::Aarch64AppleDarwin,
                compiler: ToolIdentity {
                    family: ToolFamily::Rustc,
                    identity: reviewed_toolchain_requirement_identity(kind),
                },
                requested_isa: rust_isa,
                effective_isa: rust_isa,
            },
        },
        native_build: RequiredPin::Unavailable {
            reason: inferspec_schema::UnavailableReason::NotAudited,
        },
        runtime_dispatch: RequiredPin::Unavailable {
            reason: inferspec_schema::UnavailableReason::NotAudited,
        },
        floating_point: RequiredPin::Unavailable {
            reason: inferspec_schema::UnavailableReason::NotAudited,
        },
        attention: RequiredPin::Recorded {
            value: AttentionRequirement {
                configured: AttentionPath::Standard,
                effective: AttentionPath::Standard,
            },
        },
        sampling: RequiredPin::Recorded {
            value: SamplingRequirement {
                decoding: DecodingPolicy::Greedy,
                tie_policy: TiePolicy::LowestTokenId,
            },
        },
    }
}

// The Option is load-bearing even though every current profile has a
// contract: capture and admission fail closed on `None`, and a future
// profile without a measured traversal must be expressible without changing
// those call sites.
#[expect(clippy::unnecessary_wraps)]
fn closure_contract(kind: ProfileKind) -> Option<ProfileClosureContract> {
    match kind {
        // The reference adapter's reviewed Apple dyld v0 traversal, measured
        // on the 2026-08-21 evidence run against the locally built adapter:
        // the executable, its two declared system libraries, and the declared
        // dynamic loader, in reviewed traversal order.
        ProfileKind::ReferenceScalar => Some(ProfileClosureContract {
            format: ClosureManifestFormat::AppleDyldV0,
            components: vec![
                ProfileClosureComponent {
                    kind: ClosureComponentKind::Executable,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::OrdinaryLibrary,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::OrdinaryLibrary,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::DynamicLoader,
                },
            ],
        }),
        // The Candle bin-target closure, accepted with the candle
        // closure-contract successor: the same four-slot Apple dyld v0 shape,
        // measured against the built inferspec-candle-adapter binary whose
        // declared surface is identical in kind to the reference's.
        ProfileKind::CandleAppleAarch64 => Some(ProfileClosureContract {
            format: ClosureManifestFormat::AppleDyldV0,
            components: vec![
                ProfileClosureComponent {
                    kind: ClosureComponentKind::Executable,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::OrdinaryLibrary,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::OrdinaryLibrary,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::DynamicLoader,
                },
            ],
        }),
        #[cfg(test)]
        ProfileKind::SyntheticContract => Some(ProfileClosureContract {
            format: ClosureManifestFormat::SyntheticV0,
            components: vec![
                ProfileClosureComponent {
                    kind: ClosureComponentKind::Executable,
                },
                ProfileClosureComponent {
                    kind: ClosureComponentKind::DynamicLoader,
                },
            ],
        }),
    }
}

fn expected_fact(kind: ProfileKind, fact: Fact) -> FactExpectation {
    #[cfg(test)]
    if kind == ProfileKind::SyntheticContract {
        return match fact {
            Fact::Executable | Fact::RuntimeDispatch => FactExpectation::MustBeRecorded,
            other => FactExpectation::Exact(EvidenceState::recorded(reviewed_identity(
                kind,
                fact_label(other),
            ))),
        };
    }
    match fact {
        Fact::NativeIsa | Fact::NativeToolchain if kind == ProfileKind::ReferenceScalar => {
            FactExpectation::Exact(EvidenceState::not_applicable(
                NonApplicabilityBasis::NoNativeComponent,
            ))
        }
        Fact::FmaContraction | Fact::FastMath => {
            match kind {
                // Flipped as one set with the reviewed closure contracts after
                // the 2026-08-21 witnessed evidence run.
                ProfileKind::ReferenceScalar | ProfileKind::CandleAppleAarch64 => {
                    let digest = match (kind, fact) {
                        (ProfileKind::ReferenceScalar, Fact::FmaContraction) => {
                            reviewed_fma_digest(REFERENCE_FMA_CONTRACTION_V0)
                        }
                        (ProfileKind::ReferenceScalar, _) => {
                            reviewed_fast_math_digest(REFERENCE_FAST_MATH_ABSENCE_V0)
                        }
                        (ProfileKind::CandleAppleAarch64, Fact::FmaContraction) => {
                            reviewed_fma_digest(CANDLE_FMA_CONTRACTION_V0)
                        }
                        (ProfileKind::CandleAppleAarch64, _) => {
                            reviewed_fast_math_digest(CANDLE_FAST_MATH_ABSENCE_V0)
                        }
                        #[cfg(test)]
                        (ProfileKind::SyntheticContract, _) => {
                            unreachable!("synthetic contract facts are handled before this match")
                        }
                    }
                    .expect("source-controlled probe measurement must canonicalize");
                    FactExpectation::Exact(EvidenceState::recorded(digest))
                }
                #[cfg(test)]
                // The synthetic control pins every non-local fact as recorded.
                ProfileKind::SyntheticContract => FactExpectation::Exact(EvidenceState::recorded(
                    reviewed_identity(kind, fact_label(fact)),
                )),
            }
        }
        Fact::RustCompiler => {
            match kind {
                // Flipped per the accepted source/compiler probes successor:
                // the pinned toolchain's version+host identity is a reviewed
                // expectation; the on-disk binary stays machine-local.
                ProfileKind::ReferenceScalar | ProfileKind::CandleAppleAarch64 => {
                    FactExpectation::Exact(EvidenceState::recorded(
                        reviewed_rust_compiler_identity(),
                    ))
                }
                #[cfg(test)]
                ProfileKind::SyntheticContract => FactExpectation::Exact(EvidenceState::recorded(
                    reviewed_identity(kind, fact_label(Fact::RustCompiler)),
                )),
            }
        }
        // The archived committed tree is an inherently fresh local
        // observation: the collector records it from its own archive, while
        // immutability is enforced structurally (clean-tree and submodule
        // rejection before archiving) rather than by a registry digest.
        Fact::SourceTree | Fact::Executable | Fact::RuntimeDispatch => {
            FactExpectation::MustBeRecorded
        }
        Fact::NativeIsa | Fact::NativeToolchain => FactExpectation::Exact(
            EvidenceState::unavailable(UnavailableReason::AuditNotAccepted),
        ),
        Fact::Backend
        | Fact::RequestedRustIsa
        | Fact::EffectiveRustIsa
        | Fact::AttentionPath
        | Fact::SamplingPolicy
        | Fact::ThreadPolicy
        | Fact::AffinityPolicy => FactExpectation::Exact(EvidenceState::recorded(
            reviewed_requirements_identity(kind),
        )),
        Fact::BuildRecipe => FactExpectation::Exact(EvidenceState::recorded(
            reviewed_content_identity(kind, "build-recipe", recipe_inputs(kind)),
        )),
        Fact::LockedInputs => FactExpectation::Exact(EvidenceState::recorded(
            reviewed_content_identity(kind, "locked-inputs", locked_inputs(kind)),
        )),
        Fact::RustToolchain => {
            FactExpectation::Exact(EvidenceState::recorded(reviewed_content_identity(
                kind,
                "rust-toolchain",
                [("rust-toolchain.toml", RUST_TOOLCHAIN)],
            )))
        }
        Fact::BuildFlags => FactExpectation::Exact(EvidenceState::recorded(
            reviewed_content_identity(kind, "build-flags", recipe_inputs(kind)),
        )),
    }
}

fn build_lanes(kind: ProfileKind) -> &'static [BuildLane] {
    match kind {
        ProfileKind::ReferenceScalar => &[BuildLane::ReferenceGeneric],
        ProfileKind::CandleAppleAarch64 => &[
            BuildLane::CandleTargetGenericPlusFp16,
            BuildLane::CandleHostSupportGeneric,
        ],
        #[cfg(test)]
        ProfileKind::SyntheticContract => &[BuildLane::ReferenceGeneric],
    }
}

fn recipe_inputs(kind: ProfileKind) -> impl IntoIterator<Item = (&'static str, &'static [u8])> {
    let request = match kind {
        ProfileKind::ReferenceScalar => REFERENCE_BUILD_REQUEST,
        ProfileKind::CandleAppleAarch64 => CANDLE_BUILD_REQUEST,
        #[cfg(test)]
        ProfileKind::SyntheticContract => b"synthetic-contract-request",
    };
    [
        ("collector-recipe", CONTROLLED_BUILD_RECIPE),
        ("cargo-request", request),
    ]
}

fn locked_inputs(kind: ProfileKind) -> impl IntoIterator<Item = (&'static str, &'static [u8])> {
    let adapter_lock = match kind {
        ProfileKind::ReferenceScalar => WORKSPACE_LOCK,
        ProfileKind::CandleAppleAarch64 => CANDLE_ADAPTER_LOCK,
        #[cfg(test)]
        ProfileKind::SyntheticContract => b"synthetic-contract-lock",
    };
    [
        ("workspace-cargo.lock", WORKSPACE_LOCK),
        ("adapter-cargo.lock", adapter_lock),
    ]
}

fn reviewed_toolchain_requirement_identity(kind: ProfileKind) -> BlobDigest {
    reviewed_content_identity(
        kind,
        "rust-toolchain-requirement",
        [("rust-toolchain.toml", RUST_TOOLCHAIN)],
    )
}

fn reviewed_requirements_identity(kind: ProfileKind) -> BlobDigest {
    let requirements = source_requirements(kind)
        .canonical_json()
        .expect("source-controlled execution requirements must canonicalize");
    reviewed_content_identity(
        kind,
        "execution-requirements",
        [("requirements", requirements.as_slice())],
    )
}

fn reviewed_content_identity<'a>(
    kind: ProfileKind,
    category: &'static str,
    inputs: impl IntoIterator<Item = (&'static str, &'a [u8])>,
) -> BlobDigest {
    let mut record = BTreeMap::new();
    record.insert("category", category.to_owned());
    record.insert("profile", profile_name(kind).to_owned());
    for (name, bytes) in inputs {
        record.insert(name, BlobDigest::digest(bytes).to_string());
    }
    let bytes = canonical_json::to_vec(&record)
        .expect("source-controlled reviewed input manifest must canonicalize");
    BlobDigest::digest(&bytes)
}

fn profile_name(kind: ProfileKind) -> &'static str {
    match kind {
        ProfileKind::ReferenceScalar => "reference.scalar.v0",
        ProfileKind::CandleAppleAarch64 => "candle.apple-aarch64.v0",
        #[cfg(test)]
        ProfileKind::SyntheticContract => "synthetic.contract.v0",
    }
}

fn reviewed_identity(kind: ProfileKind, fact: &str) -> BlobDigest {
    let profile = profile_name(kind);
    let mut record = String::from("inferspec reviewed profile v0|");
    record.push_str(profile);
    record.push('|');
    record.push_str(fact);
    BlobDigest::digest(record.as_bytes())
}

#[cfg(test)]
fn fact_label(fact: Fact) -> &'static str {
    match fact {
        Fact::SourceTree => "source-tree",
        Fact::BuildRecipe => "build-recipe",
        Fact::LockedInputs => "locked-inputs",
        Fact::RustToolchain => "rust-toolchain",
        Fact::RustCompiler => "rust-compiler",
        Fact::NativeToolchain => "native-toolchain",
        Fact::BuildFlags => "build-flags",
        Fact::Backend => "backend",
        Fact::Executable => "executable",
        Fact::RequestedRustIsa => "requested-rust-isa",
        Fact::EffectiveRustIsa => "effective-rust-isa",
        Fact::NativeIsa => "native-isa",
        Fact::RuntimeDispatch => "runtime-dispatch",
        Fact::FmaContraction | Fact::FastMath => "unavailable",
        Fact::AttentionPath => "attention-path",
        Fact::SamplingPolicy => "sampling-policy",
        Fact::ThreadPolicy => "thread-policy",
        Fact::AffinityPolicy => "affinity-policy",
    }
}

#[cfg(test)]
pub(crate) fn synthetic_profile() -> ReviewedExecutionProfile {
    let id = ReviewedProfileId::parse("synthetic.contract.v0")
        .expect("source-controlled synthetic test profile ID is valid");
    ReviewedExecutionProfile {
        id,
        kind: ProfileKind::SyntheticContract,
    }
}

impl fmt::Display for CandidateAvailability {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AvailableForEvidence => formatter.write_str("available for build evidence"),
            Self::RequiredFactUnavailable { fact, reason } => {
                write!(formatter, "required fact {fact} is unavailable: {reason:?}")
            }
        }
    }
}
