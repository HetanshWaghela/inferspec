//! Strict, policy-inert comparison-calibration schema.
//!
//! This module records identities, constructed mechanics controls, exclusions,
//! and descriptive numerical observations.  It deliberately has no policy,
//! threshold, tolerance, verdict, or equivalence surface.  The canonical
//! document is an evidence description; a later layer must decide how (or
//! whether) to use it.

use serde::{Deserialize, Serialize, Serializer};
use std::collections::HashSet;
use thiserror::Error;

use crate::canonical_json::{self, CanonicalJsonError};
use crate::{
    BlobDigest, ComparisonCalibrationId, ComparisonComputePathId, ComparisonWorkloadId, FixtureId,
    GenerationIdentity, GeneratorKind, ProfileId, RngIdentity, RunId,
};

/// The fixed v0 calibration schema name.
pub const COMPARISON_CALIBRATION_SCHEMA: &str = "inferspec.comparison-calibration";
/// The fixed v0 schema and calibration version.
pub const COMPARISON_CALIBRATION_VERSION: u32 = 0;
/// The maximum number of ordered calibration entries.
pub const MAX_CALIBRATION_ENTRIES: usize = 4_096;
/// The maximum repetitions retained in one subject.
pub const MAX_RUN_IDS_PER_SUBJECT: usize = 128;
/// The maximum repetitions retained by a complete artifact.
pub const MAX_TOTAL_RUN_IDS: usize = 131_072;
/// The maximum exact binary64 values retained by a complete artifact.
pub const MAX_TOTAL_VALUES: usize = 524_288;
/// The maximum retained token IDs across a complete artifact.
pub const MAX_TOTAL_TOKEN_IDS: usize = 524_288;
/// The maximum length of any bounded calibration identifier.
pub const MAX_CALIBRATION_IDENTIFIER_BYTES: usize = 128;
/// The maximum exact vector or token-list length.
pub const MAX_VECTOR_LENGTH: usize = 4_096;
/// The fixed empirical top-k roster cap, matching the accepted v0
/// calibration decision's `1 <= k <= 4,096` bound.
pub const MAX_TOP_K: usize = MAX_VECTOR_LENGTH;

const MIN_REPETITIONS: usize = 2;
const RNG_WIRE: &str = "rand_chacha::ChaCha8Rng@0.9.0";

/// The fixed number of preregistered v0 calibration slots.
pub const PREREGISTERED_ROSTER_V0_SLOTS: usize = 38;
/// The number of same-engine repeatability slots (ordinals 0–11).
pub const SAME_ENGINE_SLOTS: usize = 12;
/// The number of same-compute-path pair slots (ordinals 12–23).
pub const SAME_COMPUTE_PATH_SLOTS: usize = 12;
/// The number of constructed exact-tie slots (ordinals 24–26).
pub const EXACT_TIE_SLOTS: usize = 3;
/// The number of constructed near-tie slots (ordinals 27–32).
pub const NEAR_TIE_SLOTS: usize = 6;
/// The number of clean cross-implementation slots (ordinals 33–37).
pub const CLEAN_CROSS_SLOTS: usize = 5;
/// The number of constructed mechanics slots that are never excludable
/// (exact-tie and near-tie: ordinals 24–32).
pub const CONSTRUCTED_MECHANICS_SLOTS: usize = EXACT_TIE_SLOTS + NEAR_TIE_SLOTS;
/// The fixed repetition count for every empirical subject in the v0 roster.
pub const ROSTER_REPETITIONS: usize = 3;
/// The reviewed scalar reference adapter/evaluator identity bound to every
/// same-engine and clean cross-implementation reference subject.
pub const SCALAR_REFERENCE_ADAPTER_ID: &str =
    "inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats";
/// The stock Candle CPU/f32 adapter identity bound to the clean
/// cross-implementation candidate subjects.
pub const CANDLE_STOCK_ADAPTER_ID: &str = "inferspec.candle-0_11_0-stock-cpu.v1";

/// The fixed same-engine seeds in roster order (ordinals 0–11).
pub const SAME_ENGINE_SEEDS: [u64; SAME_ENGINE_SLOTS] =
    [0, 1, 2, 3, 4, 5, 6, 7, 42, 123, 999, u64::MAX];

/// The fixed clean cross-implementation seeds in roster order (ordinals 33–37).
pub const CLEAN_CROSS_SEEDS: [u64; CLEAN_CROSS_SLOTS] = [0, 1, 2, 3, 4];

/// The intended arm occupying each v0 roster ordinal, in order.
pub const ROSTER_ARMS: [IntendedArm; PREREGISTERED_ROSTER_V0_SLOTS] = [
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameEngineRepetition,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::SameComputePathControl,
    IntendedArm::ExactTieControl,
    IntendedArm::ExactTieControl,
    IntendedArm::ExactTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::ConstructedNearTieControl,
    IntendedArm::CleanCrossImplementationControl,
    IntendedArm::CleanCrossImplementationControl,
    IntendedArm::CleanCrossImplementationControl,
    IntendedArm::CleanCrossImplementationControl,
    IntendedArm::CleanCrossImplementationControl,
];

/// Failure while parsing, constructing, or validating a calibration artifact.
#[derive(Debug, Error)]
pub enum ComparisonCalibrationError {
    /// The input is not strict canonical JSON or does not match the closed
    /// wire representation.
    #[error("invalid comparison-calibration JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// The input is canonical JSON but violates a semantic invariant.
    #[error("invalid comparison calibration: {0}")]
    Invalid(String),
}

fn invalid(message: impl Into<String>) -> ComparisonCalibrationError {
    ComparisonCalibrationError::Invalid(message.into())
}

/// A bounded ASCII identifier used for implementation, adapter, evaluator,
/// profile, and constructed-control labels.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComparisonIdentifier(String);

impl ComparisonIdentifier {
    /// Parses one bounded ASCII identifier.
    ///
    /// # Errors
    ///
    /// Returns an error when the value is empty, oversized, non-ASCII, or
    /// outside the closed identifier alphabet.
    pub fn parse(value: impl Into<String>) -> Result<Self, ComparisonCalibrationError> {
        let value = value.into();
        let bytes = value.as_bytes();
        if bytes.is_empty()
            || bytes.len() > MAX_CALIBRATION_IDENTIFIER_BYTES
            || !bytes[0].is_ascii_alphanumeric()
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        {
            return Err(invalid(
                "calibration identifiers must be 1..=128 ASCII alphanumeric, '.', '_', or '-' bytes",
            ));
        }
        Ok(Self(value))
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for ComparisonIdentifier {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

/// Alias emphasizing that this identifier names an implementation subject.
pub type ComparisonImplementationId = ComparisonIdentifier;

/// Alias for callers that prefer the shorter identifier name.
pub type ImplementationId = ComparisonIdentifier;

/// A full-range `u64` represented by canonical decimal text on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FullRangeU64(u64);

impl FullRangeU64 {
    /// Creates a canonical decimal `u64` wrapper.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Parses canonical decimal syntax with no leading zeroes.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical syntax or a value outside `u64`.
    pub fn parse(value: &str) -> Result<Self, ComparisonCalibrationError> {
        if value.is_empty()
            || value.len() > 20
            || (value.len() > 1 && value.starts_with('0'))
            || !value.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(invalid("full-range u64 must use canonical decimal syntax"));
        }
        let parsed = value
            .parse::<u64>()
            .map_err(|_| invalid("full-range u64 is outside the u64 range"))?;
        Ok(Self(parsed))
    }

    /// Returns the numeric value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

impl Serialize for FullRangeU64 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0.to_string())
    }
}

/// An exact finite binary64 value represented by its 16 lowercase hex bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExactF64(u64);

impl ExactF64 {
    /// Constructs an exact value from finite binary64 bits.
    ///
    /// # Errors
    ///
    /// Returns an error when the bits encode an infinity or NaN.
    pub fn from_bits(bits: u64) -> Result<Self, ComparisonCalibrationError> {
        if (bits >> 52) & 0x7ff == 0x7ff {
            return Err(invalid("exact binary64 bits must be finite"));
        }
        Ok(Self(bits))
    }

    /// Constructs an exact value from a finite host `f64`.
    ///
    /// # Errors
    ///
    /// Returns an error when `value` is infinite or NaN.
    pub fn from_f64(value: f64) -> Result<Self, ComparisonCalibrationError> {
        if !value.is_finite() {
            return Err(invalid("exact binary64 values must be finite"));
        }
        Ok(Self(value.to_bits()))
    }

    /// Parses exactly sixteen lowercase hexadecimal bits.
    ///
    /// # Errors
    ///
    /// Returns an error for noncanonical hex or non-finite binary64 bits.
    pub fn parse_bits(value: &str) -> Result<Self, ComparisonCalibrationError> {
        if value.len() != 16
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(invalid(
                "exact binary64 values must contain exactly 16 lowercase hexadecimal bits",
            ));
        }
        let bits = u64::from_str_radix(value, 16)
            .map_err(|_| invalid("exact binary64 bits are not hexadecimal"))?;
        Self::from_bits(bits)
    }

    /// Returns the exact binary64 bits.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Returns the host value represented by these bits.
    #[must_use]
    pub const fn value(self) -> f64 {
        f64::from_bits(self.0)
    }

    /// Returns the canonical sixteen-character lowercase wire form.
    #[must_use]
    pub fn bits_string(self) -> String {
        format!("{:016x}", self.0)
    }
}

impl Serialize for ExactF64 {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.bits_string())
    }
}

/// A validated empirical or constructed-control workload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonWorkload {
    source: WorkloadSource,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WorkloadSource {
    /// A generated fixture bound to its generation, RNG, seed, choices, and
    /// immutable fixture/profile context.
    Empirical {
        /// Reviewed generator family/version/source identity.
        generation: GenerationIdentity,
        /// Pinned random-number generator identity.
        rng: RngIdentity,
        /// Full-range generated fixture seed.
        seed: FullRangeU64,
        /// Digest of the complete choice sequence.
        choice_sequence_digest: BlobDigest,
        /// Generated fixture identity.
        fixture_id: FixtureId,
        /// Canonical scenario identity.
        scenario_digest: BlobDigest,
        /// Immutable comparison profile identity.
        profile_id: ProfileId,
    },
    /// A mechanics control retaining every exact vector bit.
    Constructed {
        /// Bounded fixed control identifier.
        control_id: ComparisonIdentifier,
        /// Exact finite binary64 vector values.
        values: Vec<ExactF64>,
        /// Ordinary digest of vector length and exact bits.
        vector_digest: BlobDigest,
        /// Number of retained exact values.
        vector_length: u32,
        /// Immutable comparison profile identity.
        profile_id: ProfileId,
    },
}

impl ComparisonWorkload {
    /// Builds one empirical workload under the reviewed seeded generator/RNG.
    ///
    /// # Errors
    ///
    /// Returns an error unless the generation identity names the reviewed
    /// seeded-choice family and version.
    pub fn empirical(
        generation: GenerationIdentity,
        seed: FullRangeU64,
        choice_sequence_digest: BlobDigest,
        fixture_id: FixtureId,
        scenario_digest: BlobDigest,
        profile_id: ProfileId,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            source: WorkloadSource::Empirical {
                generation,
                rng: RngIdentity::CHA_CHA8_RNG_0_9_0,
                seed,
                choice_sequence_digest,
                fixture_id,
                scenario_digest,
                profile_id,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Builds one constructed control and derives its exact ordinary vector
    /// digest from the retained bits.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid control identifier or vector length.
    pub fn constructed(
        control_id: impl Into<String>,
        values: Vec<ExactF64>,
        profile_id: ProfileId,
    ) -> Result<Self, ComparisonCalibrationError> {
        let control_id = ComparisonIdentifier::parse(control_id)?;
        validate_values(&values, "values")?;
        let vector_length = u32::try_from(values.len())
            .map_err(|_| invalid("constructed vector length exceeds u32"))?;
        let vector_digest = exact_vector_digest(&values);
        let value = Self {
            source: WorkloadSource::Constructed {
                control_id,
                values,
                vector_digest,
                vector_length,
                profile_id,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Parses and validates one raw workload.
    fn from_raw(raw: RawComparisonWorkload) -> Result<Self, ComparisonCalibrationError> {
        let value = match raw {
            RawComparisonWorkload::Empirical {
                generation,
                rng,
                seed,
                choice_sequence_digest,
                fixture_id,
                scenario_digest,
                profile_id,
            } => Self {
                source: WorkloadSource::Empirical {
                    generation,
                    rng: parse_rng(&rng)?,
                    seed: FullRangeU64::parse(&seed)?,
                    choice_sequence_digest,
                    fixture_id,
                    scenario_digest,
                    profile_id,
                },
            },
            RawComparisonWorkload::Constructed {
                control_id,
                values,
                vector_digest,
                vector_length,
                profile_id,
            } => Self {
                source: WorkloadSource::Constructed {
                    control_id: ComparisonIdentifier::parse(control_id)?,
                    values: values
                        .iter()
                        .map(|value| ExactF64::parse_bits(value))
                        .collect::<Result<Vec<_>, _>>()?,
                    vector_digest,
                    vector_length,
                    profile_id,
                },
            },
        };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawComparisonWorkload {
        match &self.source {
            WorkloadSource::Empirical {
                generation,
                rng,
                seed,
                choice_sequence_digest,
                fixture_id,
                scenario_digest,
                profile_id,
            } => RawComparisonWorkload::Empirical {
                generation: generation.clone(),
                rng: rng_wire(*rng).to_owned(),
                seed: seed.value().to_string(),
                choice_sequence_digest: *choice_sequence_digest,
                fixture_id: *fixture_id,
                scenario_digest: *scenario_digest,
                profile_id: *profile_id,
            },
            WorkloadSource::Constructed {
                control_id,
                values,
                vector_digest,
                vector_length,
                profile_id,
            } => RawComparisonWorkload::Constructed {
                control_id: control_id.0.clone(),
                values: values.iter().map(|value| value.bits_string()).collect(),
                vector_digest: *vector_digest,
                vector_length: *vector_length,
                profile_id: *profile_id,
            },
        }
    }

    /// Returns the workload identity derived from its canonical source record.
    ///
    /// # Errors
    ///
    /// Returns an error if the validated source record cannot canonicalize.
    pub fn identity(&self) -> Result<ComparisonWorkloadId, ComparisonCalibrationError> {
        let bytes = canonical_json::to_vec(&self.to_raw())?;
        ComparisonWorkloadId::from_canonical_bytes(&bytes)
            .map_err(ComparisonCalibrationError::CanonicalJson)
    }

    /// Returns the canonical workload source record.
    ///
    /// # Errors
    ///
    /// Returns an error if an invariant is violated or serialization fails.
    pub fn canonical_json(&self) -> Result<Vec<u8>, ComparisonCalibrationError> {
        self.validate()?;
        canonical_json::to_vec(&self.to_raw()).map_err(ComparisonCalibrationError::from)
    }

    /// Returns a constructed vector, if this is a constructed workload.
    #[must_use]
    pub fn values(&self) -> Option<&[ExactF64]> {
        match &self.source {
            WorkloadSource::Constructed { values, .. } => Some(values),
            WorkloadSource::Empirical { .. } => None,
        }
    }

    /// Returns the empirical generation identity, if present.
    #[must_use]
    pub fn generation(&self) -> Option<&GenerationIdentity> {
        match &self.source {
            WorkloadSource::Empirical { generation, .. } => Some(generation),
            WorkloadSource::Constructed { .. } => None,
        }
    }

    /// Returns the empirical full-range seed, if present.
    #[must_use]
    pub const fn seed(&self) -> Option<FullRangeU64> {
        match &self.source {
            WorkloadSource::Empirical { seed, .. } => Some(*seed),
            WorkloadSource::Constructed { .. } => None,
        }
    }

    /// Returns the retained exact vector digest, if present.
    #[must_use]
    pub const fn vector_digest(&self) -> Option<BlobDigest> {
        match &self.source {
            WorkloadSource::Constructed { vector_digest, .. } => Some(*vector_digest),
            WorkloadSource::Empirical { .. } => None,
        }
    }

    /// Returns the immutable profile bound to this workload.
    #[must_use]
    pub const fn profile_id(&self) -> ProfileId {
        match &self.source {
            WorkloadSource::Empirical { profile_id, .. }
            | WorkloadSource::Constructed { profile_id, .. } => *profile_id,
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        match &self.source {
            WorkloadSource::Empirical {
                generation, rng, ..
            } => {
                if generation.kind != GeneratorKind::SeededChoiceSequence || generation.version != 0
                {
                    return Err(invalid(
                        "empirical workload generation must be seeded_choice_sequence version 0",
                    ));
                }
                if *rng != RngIdentity::CHA_CHA8_RNG_0_9_0 {
                    return Err(invalid(
                        "empirical workload RNG must be ChaCha8Rng crate 0.9.0",
                    ));
                }
            }
            WorkloadSource::Constructed {
                control_id,
                values,
                vector_digest,
                vector_length,
                ..
            } => {
                validate_identifier(control_id)?;
                validate_values(values, "values")?;
                if *vector_length as usize != values.len() {
                    return Err(invalid("constructed vector_length does not match values"));
                }
                if *vector_digest != exact_vector_digest(values) {
                    return Err(invalid(
                        "constructed vector_digest does not match exact values",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Computes the ordinary BLAKE3 digest of exact vector length and bits.
#[must_use]
pub fn exact_vector_digest(values: &[ExactF64]) -> BlobDigest {
    let mut bytes = Vec::with_capacity(8 + values.len().saturating_mul(8));
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.bits().to_le_bytes());
    }
    BlobDigest::digest(&bytes)
}

fn validate_values(values: &[ExactF64], path: &str) -> Result<(), ComparisonCalibrationError> {
    if values.len() < 2 || values.len() > MAX_VECTOR_LENGTH {
        return Err(invalid(format!(
            "{path} must contain 2..={MAX_VECTOR_LENGTH} exact values"
        )));
    }
    Ok(())
}

fn validate_identifier(value: &ComparisonIdentifier) -> Result<(), ComparisonCalibrationError> {
    // Values can only be constructed through `parse`, but keeping this check
    // at validation boundaries protects future internal constructors.
    ComparisonIdentifier::parse(value.0.clone()).map(|_| ())
}

fn rng_wire(value: RngIdentity) -> &'static str {
    match value {
        RngIdentity::RandChachaChaCha8RngV0_9_0 => RNG_WIRE,
    }
}

fn parse_rng(value: &str) -> Result<RngIdentity, ComparisonCalibrationError> {
    if value == RNG_WIRE {
        Ok(RngIdentity::CHA_CHA8_RNG_0_9_0)
    } else {
        Err(invalid(
            "empirical workload RNG identity is not the pinned ChaCha8Rng 0.9.0",
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
enum RawComparisonWorkload {
    /// Generated empirical source.
    Empirical {
        generation: GenerationIdentity,
        rng: String,
        seed: String,
        choice_sequence_digest: BlobDigest,
        fixture_id: FixtureId,
        scenario_digest: BlobDigest,
        profile_id: ProfileId,
    },
    /// Constructed mechanics source.
    Constructed {
        control_id: String,
        values: Vec<String>,
        vector_digest: BlobDigest,
        vector_length: u32,
        profile_id: ProfileId,
    },
}

impl Serialize for ComparisonWorkload {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

/// Input fields for one validated common compute path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonComputePathInput {
    /// The one empirical workload pair bound by this path.
    pub workload_id: ComparisonWorkloadId,
    /// Implementation identity.
    pub implementation_id: String,
    /// Adapter identity.
    pub adapter_id: String,
    /// Evaluator identity.
    pub evaluator_id: String,
    /// Reviewed execution-profile identity.
    pub reviewed_execution_profile_id: String,
    /// Target identity.
    pub target: String,
    /// Requested instruction-set identity.
    pub requested_isa: String,
    /// Backend identity.
    pub backend: String,
    /// Device identity.
    pub device: String,
    /// Dtype identity.
    pub dtype: String,
    /// Dispatch requirement identity.
    pub dispatch_requirements: String,
    /// Floating-point requirement identity.
    pub floating_point_requirements: String,
    /// Logical observation path identity.
    pub logical_observation_path: String,
}

/// One validated build-independent common compute path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonComputePath {
    workload_id: ComparisonWorkloadId,
    implementation_id: ComparisonIdentifier,
    adapter_id: ComparisonIdentifier,
    evaluator_id: ComparisonIdentifier,
    reviewed_execution_profile_id: ComparisonIdentifier,
    target: ComparisonIdentifier,
    requested_isa: ComparisonIdentifier,
    backend: ComparisonIdentifier,
    device: ComparisonIdentifier,
    dtype: ComparisonIdentifier,
    dispatch_requirements: ComparisonIdentifier,
    floating_point_requirements: ComparisonIdentifier,
    logical_observation_path: ComparisonIdentifier,
}

impl ComparisonComputePath {
    /// Validates and constructs a build-independent common path.
    ///
    /// # Errors
    ///
    /// Returns an error when any path identifier violates the closed bounds.
    pub fn new(input: ComparisonComputePathInput) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            workload_id: input.workload_id,
            implementation_id: ComparisonIdentifier::parse(input.implementation_id)?,
            adapter_id: ComparisonIdentifier::parse(input.adapter_id)?,
            evaluator_id: ComparisonIdentifier::parse(input.evaluator_id)?,
            reviewed_execution_profile_id: ComparisonIdentifier::parse(
                input.reviewed_execution_profile_id,
            )?,
            target: ComparisonIdentifier::parse(input.target)?,
            requested_isa: ComparisonIdentifier::parse(input.requested_isa)?,
            backend: ComparisonIdentifier::parse(input.backend)?,
            device: ComparisonIdentifier::parse(input.device)?,
            dtype: ComparisonIdentifier::parse(input.dtype)?,
            dispatch_requirements: ComparisonIdentifier::parse(input.dispatch_requirements)?,
            floating_point_requirements: ComparisonIdentifier::parse(
                input.floating_point_requirements,
            )?,
            logical_observation_path: ComparisonIdentifier::parse(input.logical_observation_path)?,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the bound workload identity.
    #[must_use]
    pub const fn workload_id(&self) -> ComparisonWorkloadId {
        self.workload_id
    }

    /// Returns the implementation identity.
    #[must_use]
    pub fn implementation_id(&self) -> &str {
        self.implementation_id.as_str()
    }

    /// Returns the adapter identity.
    #[must_use]
    pub fn adapter_id(&self) -> &str {
        self.adapter_id.as_str()
    }

    /// Returns the evaluator identity.
    #[must_use]
    pub fn evaluator_id(&self) -> &str {
        self.evaluator_id.as_str()
    }

    /// Returns the path identity derived from the canonical v0 record.
    ///
    /// # Errors
    ///
    /// Returns an error if the path record cannot canonicalize.
    pub fn identity(&self) -> Result<ComparisonComputePathId, ComparisonCalibrationError> {
        let bytes = canonical_json::to_vec(&self.to_raw())?;
        ComparisonComputePathId::from_canonical_bytes(&bytes)
            .map_err(ComparisonCalibrationError::CanonicalJson)
    }

    /// Serializes the canonical common-path record.
    ///
    /// # Errors
    ///
    /// Returns an error if an invariant is violated or serialization fails.
    pub fn canonical_json(&self) -> Result<Vec<u8>, ComparisonCalibrationError> {
        self.validate()?;
        canonical_json::to_vec(&self.to_raw()).map_err(ComparisonCalibrationError::from)
    }

    fn from_raw(raw: RawComparisonComputePath) -> Result<Self, ComparisonCalibrationError> {
        Self::new(ComparisonComputePathInput {
            workload_id: raw.workload_id,
            implementation_id: raw.implementation_id,
            adapter_id: raw.adapter_id,
            evaluator_id: raw.evaluator_id,
            reviewed_execution_profile_id: raw.reviewed_execution_profile_id,
            target: raw.target,
            requested_isa: raw.requested_isa,
            backend: raw.backend,
            device: raw.device,
            dtype: raw.dtype,
            dispatch_requirements: raw.dispatch_requirements,
            floating_point_requirements: raw.floating_point_requirements,
            logical_observation_path: raw.logical_observation_path,
        })
    }

    fn to_raw(&self) -> RawComparisonComputePath {
        RawComparisonComputePath {
            workload_id: self.workload_id,
            implementation_id: self.implementation_id.0.clone(),
            adapter_id: self.adapter_id.0.clone(),
            evaluator_id: self.evaluator_id.0.clone(),
            reviewed_execution_profile_id: self.reviewed_execution_profile_id.0.clone(),
            target: self.target.0.clone(),
            requested_isa: self.requested_isa.0.clone(),
            backend: self.backend.0.clone(),
            device: self.device.0.clone(),
            dtype: self.dtype.0.clone(),
            dispatch_requirements: self.dispatch_requirements.0.clone(),
            floating_point_requirements: self.floating_point_requirements.0.clone(),
            logical_observation_path: self.logical_observation_path.0.clone(),
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        for identifier in [
            &self.implementation_id,
            &self.adapter_id,
            &self.evaluator_id,
            &self.reviewed_execution_profile_id,
            &self.target,
            &self.requested_isa,
            &self.backend,
            &self.device,
            &self.dtype,
            &self.dispatch_requirements,
            &self.floating_point_requirements,
            &self.logical_observation_path,
        ] {
            validate_identifier(identifier)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawComparisonComputePath {
    workload_id: ComparisonWorkloadId,
    implementation_id: String,
    adapter_id: String,
    evaluator_id: String,
    reviewed_execution_profile_id: String,
    target: String,
    requested_isa: String,
    backend: String,
    device: String,
    dtype: String,
    dispatch_requirements: String,
    floating_point_requirements: String,
    logical_observation_path: String,
}

impl Serialize for ComparisonComputePath {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

/// The build identity available for one subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildIdentity {
    /// A reviewed immutable build/closure identity.
    Recorded {
        /// Digest of the complete recorded build/closure identity.
        digest: BlobDigest,
    },
    /// A typed absence of the build identity.
    Unavailable {
        /// Typed reason that the build identity is unavailable.
        reason: crate::UnavailableReason,
    },
}

impl BuildIdentity {
    /// Creates a recorded build identity.
    #[must_use]
    pub const fn recorded(digest: BlobDigest) -> Self {
        Self::Recorded { digest }
    }

    /// Creates a typed unavailable build identity.
    #[must_use]
    pub const fn unavailable(reason: crate::UnavailableReason) -> Self {
        Self::Unavailable { reason }
    }

    /// Reports whether the identity is recorded.
    #[must_use]
    pub const fn is_recorded(self) -> bool {
        matches!(self, Self::Recorded { .. })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum RawBuildIdentity {
    /// Recorded build identity.
    Recorded { digest: BlobDigest },
    /// Unavailable build identity.
    Unavailable { reason: crate::UnavailableReason },
}

impl BuildIdentity {
    fn from_raw(raw: &RawBuildIdentity) -> Self {
        match raw {
            RawBuildIdentity::Recorded { digest } => Self::Recorded { digest: *digest },
            RawBuildIdentity::Unavailable { reason } => Self::Unavailable { reason: *reason },
        }
    }

    fn to_raw(self) -> RawBuildIdentity {
        match self {
            Self::Recorded { digest } => RawBuildIdentity::Recorded { digest },
            Self::Unavailable { reason } => RawBuildIdentity::Unavailable { reason },
        }
    }
}

impl Serialize for BuildIdentity {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

/// One implementation subject and its stable repeated-run identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonSubject {
    implementation_id: ComparisonIdentifier,
    execution_context_digest: BlobDigest,
    run_ids: Vec<RunId>,
    build: BuildIdentity,
}

impl ComparisonSubject {
    /// Validates one subject with two to 128 retained repetitions. Repeated
    /// `RunId`s are intentional: they represent exact repeated output.
    ///
    /// # Errors
    ///
    /// Returns an error when the implementation identifier is invalid or the
    /// retained run-ID count is outside `2..=128`.
    pub fn new(
        implementation_id: impl Into<String>,
        execution_context_digest: BlobDigest,
        run_ids: Vec<RunId>,
        build: BuildIdentity,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            implementation_id: ComparisonIdentifier::parse(implementation_id)?,
            execution_context_digest,
            run_ids,
            build,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the implementation identity.
    #[must_use]
    pub fn implementation_id(&self) -> &str {
        self.implementation_id.as_str()
    }

    /// Returns the exact execution-context digest.
    #[must_use]
    pub const fn execution_context_digest(&self) -> BlobDigest {
        self.execution_context_digest
    }

    /// Returns the stable repeated run IDs.
    #[must_use]
    pub fn run_ids(&self) -> &[RunId] {
        &self.run_ids
    }

    /// Returns the number of distinct exact output identities in this
    /// subject. It is derived from the retained `RunId`s and is never stored
    /// as caller-authored evidence.
    #[must_use]
    pub fn distinct_output_count(&self) -> usize {
        self.run_ids.iter().copied().collect::<HashSet<_>>().len()
    }

    /// Returns the build identity, which may be typed unavailable.
    #[must_use]
    pub const fn build_identity(&self) -> BuildIdentity {
        self.build
    }

    fn from_raw(raw: RawComparisonSubject) -> Result<Self, ComparisonCalibrationError> {
        Self::new(
            raw.implementation_id,
            raw.execution_context_digest,
            raw.run_ids,
            BuildIdentity::from_raw(&raw.build),
        )
    }

    fn to_raw(&self) -> RawComparisonSubject {
        RawComparisonSubject {
            implementation_id: self.implementation_id.0.clone(),
            execution_context_digest: self.execution_context_digest,
            run_ids: self.run_ids.clone(),
            build: self.build.to_raw(),
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        validate_identifier(&self.implementation_id)?;
        if !(MIN_REPETITIONS..=MAX_RUN_IDS_PER_SUBJECT).contains(&self.run_ids.len()) {
            return Err(invalid(format!(
                "a subject must contain {MIN_REPETITIONS}..={MAX_RUN_IDS_PER_SUBJECT} run IDs"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawComparisonSubject {
    implementation_id: String,
    execution_context_digest: BlobDigest,
    run_ids: Vec<RunId>,
    build: RawBuildIdentity,
}

impl Serialize for ComparisonSubject {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

/// The only pair relations admitted by the calibration schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PairRelation {
    /// Every corresponding `RunId` is exactly equal.
    ExactEqual,
    /// The exact `RunId` sequences differ.
    Different,
}

impl PairRelation {
    /// Derives a relation from the subjects' complete ordered `RunId` sequences.
    ///
    /// Exact equality requires identical lengths and identical elements in
    /// order. Unequal length, or any unequal element, classifies the pair as
    /// [`PairRelation::Different`]; only the first element can never be enough.
    #[must_use]
    pub fn derive(left: &ComparisonSubject, right: &ComparisonSubject) -> Self {
        if left.run_ids == right.run_ids {
            Self::ExactEqual
        } else {
            Self::Different
        }
    }
}

/// Descriptive norm state; no policy decision is represented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormMetric {
    /// A finite exact binary64 norm.
    Finite(ExactF64),
    /// The norm calculation overflowed.
    Overflow,
}

/// Descriptive SQNR state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqnrMetric {
    /// A finite exact binary64 SQNR.
    Finite(ExactF64),
    /// Positive infinity at the exact metric boundary.
    PositiveInfinity,
    /// Negative infinity at the exact metric boundary.
    NegativeInfinity,
    /// The source-oriented metric is undefined at its exact boundary.
    Undefined,
}

/// Descriptive top-minus-runner-up margin state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarginMetric {
    /// A finite exact binary64 margin.
    Finite(ExactF64),
    /// The subtraction overflowed.
    Overflow,
    /// No runner-up token exists.
    NoCompetitor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum RawNormMetric {
    /// Finite norm.
    Finite { value: String },
    /// Overflow norm.
    Overflow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum RawSqnrMetric {
    /// Finite SQNR.
    Finite { value: String },
    /// Positive infinity SQNR.
    PositiveInfinity,
    /// Negative infinity SQNR.
    NegativeInfinity,
    /// Undefined SQNR.
    Undefined,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
enum RawMarginMetric {
    /// Finite margin.
    Finite { value: String },
    /// Overflow margin.
    Overflow,
    /// Missing competitor.
    NoCompetitor,
}

impl NormMetric {
    fn from_raw(raw: RawNormMetric) -> Result<Self, ComparisonCalibrationError> {
        Ok(match raw {
            RawNormMetric::Finite { value } => Self::Finite(ExactF64::parse_bits(&value)?),
            RawNormMetric::Overflow => Self::Overflow,
        })
    }

    fn to_raw(self) -> RawNormMetric {
        match self {
            Self::Finite(value) => RawNormMetric::Finite {
                value: value.bits_string(),
            },
            Self::Overflow => RawNormMetric::Overflow,
        }
    }

    fn validate(self, name: &str) -> Result<(), ComparisonCalibrationError> {
        if let Self::Finite(value) = self
            && value.value().is_sign_negative()
        {
            return Err(invalid(format!(
                "{name} must be a non-negative finite norm"
            )));
        }
        Ok(())
    }
}

impl SqnrMetric {
    fn from_raw(raw: RawSqnrMetric) -> Result<Self, ComparisonCalibrationError> {
        Ok(match raw {
            RawSqnrMetric::Finite { value } => Self::Finite(ExactF64::parse_bits(&value)?),
            RawSqnrMetric::PositiveInfinity => Self::PositiveInfinity,
            RawSqnrMetric::NegativeInfinity => Self::NegativeInfinity,
            RawSqnrMetric::Undefined => Self::Undefined,
        })
    }

    fn to_raw(self) -> RawSqnrMetric {
        match self {
            Self::Finite(value) => RawSqnrMetric::Finite {
                value: value.bits_string(),
            },
            Self::PositiveInfinity => RawSqnrMetric::PositiveInfinity,
            Self::NegativeInfinity => RawSqnrMetric::NegativeInfinity,
            Self::Undefined => RawSqnrMetric::Undefined,
        }
    }
}

impl MarginMetric {
    fn from_raw(raw: RawMarginMetric) -> Result<Self, ComparisonCalibrationError> {
        Ok(match raw {
            RawMarginMetric::Finite { value } => Self::Finite(ExactF64::parse_bits(&value)?),
            RawMarginMetric::Overflow => Self::Overflow,
            RawMarginMetric::NoCompetitor => Self::NoCompetitor,
        })
    }

    fn to_raw(self) -> RawMarginMetric {
        match self {
            Self::Finite(value) => RawMarginMetric::Finite {
                value: value.bits_string(),
            },
            Self::Overflow => RawMarginMetric::Overflow,
            Self::NoCompetitor => RawMarginMetric::NoCompetitor,
        }
    }

    fn validate(self, name: &str) -> Result<(), ComparisonCalibrationError> {
        if let Self::Finite(value) = self
            && value.value().is_sign_negative()
        {
            return Err(invalid(format!(
                "{name} must be a non-negative finite margin"
            )));
        }
        Ok(())
    }
}

/// Exact top-k token lists and derived overlap/rank counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopKMetric {
    k: u32,
    left_tokens: Vec<u32>,
    right_tokens: Vec<u32>,
    overlap_count: u32,
    same_rank_count: u32,
}

impl TopKMetric {
    /// Validates exact token lists and derives both counts.
    ///
    /// # Errors
    ///
    /// Returns an error when `k` is outside `1..=MAX_TOP_K`, either token
    /// list length differs from `k`, any token ID is duplicated, or a derived
    /// count exceeds `u32`.
    pub fn new(
        k: u32,
        left_tokens: Vec<u32>,
        right_tokens: Vec<u32>,
    ) -> Result<Self, ComparisonCalibrationError> {
        validate_top_k_inputs(k, &left_tokens, &right_tokens)?;
        Ok(Self {
            k,
            overlap_count: exact_overlap(&left_tokens, &right_tokens)?,
            same_rank_count: exact_same_rank(&left_tokens, &right_tokens)?,
            left_tokens,
            right_tokens,
        })
    }

    /// Builds a top-k metric from all wire fields and validates both counts.
    ///
    /// # Errors
    ///
    /// Returns an error when the supplied `overlap_count` or
    /// `same_rank_count` does not match the value recomputed from the exact
    /// token lists, or when the inputs fail [`Self::new`] validation.
    pub fn from_counts(
        k: u32,
        left_tokens: Vec<u32>,
        right_tokens: Vec<u32>,
        overlap_count: u32,
        same_rank_count: u32,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            k,
            left_tokens,
            right_tokens,
            overlap_count,
            same_rank_count,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns `k`.
    #[must_use]
    pub const fn k(&self) -> u32 {
        self.k
    }

    /// Returns the left exact token list.
    #[must_use]
    pub fn left_tokens(&self) -> &[u32] {
        &self.left_tokens
    }

    /// Returns the right exact token list.
    #[must_use]
    pub fn right_tokens(&self) -> &[u32] {
        &self.right_tokens
    }

    /// Returns the exact overlap count.
    #[must_use]
    pub const fn overlap_count(&self) -> u32 {
        self.overlap_count
    }

    /// Returns the exact same-rank count.
    #[must_use]
    pub const fn same_rank_count(&self) -> u32 {
        self.same_rank_count
    }

    fn from_raw(raw: RawTopKMetric) -> Result<Self, ComparisonCalibrationError> {
        Self::from_counts(
            raw.k,
            raw.left_tokens,
            raw.right_tokens,
            raw.overlap_count,
            raw.same_rank_count,
        )
    }

    fn to_raw(&self) -> RawTopKMetric {
        RawTopKMetric {
            k: self.k,
            left_tokens: self.left_tokens.clone(),
            right_tokens: self.right_tokens.clone(),
            overlap_count: self.overlap_count,
            same_rank_count: self.same_rank_count,
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        validate_top_k_inputs(self.k, &self.left_tokens, &self.right_tokens)?;
        if self.overlap_count != exact_overlap(&self.left_tokens, &self.right_tokens)?
            || self.same_rank_count != exact_same_rank(&self.left_tokens, &self.right_tokens)?
        {
            return Err(invalid("top-k counts do not match exact token lists"));
        }
        Ok(())
    }
}

fn validate_top_k_inputs(
    k: u32,
    left_tokens: &[u32],
    right_tokens: &[u32],
) -> Result<(), ComparisonCalibrationError> {
    if k == 0 || k as usize > MAX_TOP_K {
        return Err(invalid(format!("top-k k must be 1..={MAX_TOP_K}")));
    }
    if left_tokens.len() != k as usize || right_tokens.len() != k as usize {
        return Err(invalid("top-k token lists must contain exactly k tokens"));
    }
    validate_unique_tokens(left_tokens, "left_tokens")?;
    validate_unique_tokens(right_tokens, "right_tokens")
}

fn validate_unique_tokens(tokens: &[u32], path: &str) -> Result<(), ComparisonCalibrationError> {
    let mut seen = HashSet::with_capacity(tokens.len());
    if tokens.iter().any(|token| !seen.insert(*token)) {
        return Err(invalid(format!("{path} must contain unique token IDs")));
    }
    Ok(())
}

fn exact_overlap(left: &[u32], right: &[u32]) -> Result<u32, ComparisonCalibrationError> {
    let right_set: HashSet<u32> = right.iter().copied().collect();
    u32::try_from(
        left.iter()
            .filter(|token| right_set.contains(token))
            .count(),
    )
    .map_err(|_| invalid("top-k overlap count exceeds u32"))
}

fn exact_same_rank(left: &[u32], right: &[u32]) -> Result<u32, ComparisonCalibrationError> {
    u32::try_from(
        left.iter()
            .zip(right)
            .filter(|(left, right)| left == right)
            .count(),
    )
    .map_err(|_| invalid("top-k same-rank count exceeds u32"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTopKMetric {
    k: u32,
    left_tokens: Vec<u32>,
    right_tokens: Vec<u32>,
    overlap_count: u32,
    same_rank_count: u32,
}

/// Complete policy-inert descriptive metrics for one empirical comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonMetrics {
    reference_norm: NormMetric,
    residual_norm: NormMetric,
    sqnr: SqnrMetric,
    left_margin: MarginMetric,
    right_margin: MarginMetric,
    top_k: TopKMetric,
}

impl ComparisonMetrics {
    /// Constructs and validates descriptive metrics.
    ///
    /// # Errors
    ///
    /// Returns an error when any norm or margin is a negative finite value or
    /// when the retained top-k metric fails validation.
    pub fn new(
        reference_norm: NormMetric,
        residual_norm: NormMetric,
        sqnr: SqnrMetric,
        left_margin: MarginMetric,
        right_margin: MarginMetric,
        top_k: TopKMetric,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            reference_norm,
            residual_norm,
            sqnr,
            left_margin,
            right_margin,
            top_k,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the source/reference norm metric.
    #[must_use]
    pub const fn reference_norm(&self) -> NormMetric {
        self.reference_norm
    }

    /// Returns the residual norm metric.
    #[must_use]
    pub const fn residual_norm(&self) -> NormMetric {
        self.residual_norm
    }

    /// Returns the SQNR metric.
    #[must_use]
    pub const fn sqnr(&self) -> SqnrMetric {
        self.sqnr
    }

    /// Returns the left/source margin metric.
    #[must_use]
    pub const fn left_margin(&self) -> MarginMetric {
        self.left_margin
    }

    /// Returns the right/candidate margin metric.
    #[must_use]
    pub const fn right_margin(&self) -> MarginMetric {
        self.right_margin
    }

    /// Returns the top-k metric.
    #[must_use]
    pub const fn top_k(&self) -> &TopKMetric {
        &self.top_k
    }

    fn from_raw(raw: RawComparisonMetrics) -> Result<Self, ComparisonCalibrationError> {
        Self::new(
            NormMetric::from_raw(raw.reference_norm)?,
            NormMetric::from_raw(raw.residual_norm)?,
            SqnrMetric::from_raw(raw.sqnr)?,
            MarginMetric::from_raw(raw.left_margin)?,
            MarginMetric::from_raw(raw.right_margin)?,
            TopKMetric::from_raw(raw.top_k)?,
        )
    }

    fn to_raw(&self) -> RawComparisonMetrics {
        RawComparisonMetrics {
            reference_norm: self.reference_norm.to_raw(),
            residual_norm: self.residual_norm.to_raw(),
            sqnr: self.sqnr.to_raw(),
            left_margin: self.left_margin.to_raw(),
            right_margin: self.right_margin.to_raw(),
            top_k: self.top_k.to_raw(),
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        self.reference_norm.validate("reference_norm")?;
        self.residual_norm.validate("residual_norm")?;
        self.left_margin.validate("left_margin")?;
        self.right_margin.validate("right_margin")?;
        self.top_k.validate()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawComparisonMetrics {
    reference_norm: RawNormMetric,
    residual_norm: RawNormMetric,
    sqnr: RawSqnrMetric,
    left_margin: RawMarginMetric,
    right_margin: RawMarginMetric,
    top_k: RawTopKMetric,
}

impl Serialize for ComparisonMetrics {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_raw().serialize(serializer)
    }
}

/// The intended arm named by an exclusion entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum IntendedArm {
    /// Same-engine empirical repetition.
    SameEngineRepetition,
    /// Same-compute-path build/control pair.
    SameComputePathControl,
    /// Constructed exact-tie control.
    ExactTieControl,
    /// Constructed near-tie control.
    ConstructedNearTieControl,
    /// Clean cross-implementation pair.
    CleanCrossImplementationControl,
}

/// Closed typed reasons for an excluded arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExclusionReason {
    /// Fewer than two usable repetitions were retained.
    InsufficientRuns,
    /// Repetitions carried different execution contexts.
    ContextMismatch,
    /// Repetitions did not bind one workload.
    WorkloadMismatch,
    /// Pair cells did not bind one reviewed common compute path.
    ComputePathMismatch,
    /// Final logits were absent.
    MissingFinalLogits,
    /// Final logits were present but empty.
    EmptyFinalLogits,
    /// Final logits contained a nonfinite value.
    NonFiniteFinalLogits,
    /// Constructed vectors had different lengths.
    VectorLengthMismatch,
    /// The required observation was not supported.
    UnsupportedObservation,
    /// Repetition identities were nondeterministic.
    NondeterministicRepetition,
    /// The input was invalid.
    InvalidInput,
    /// The bounded runner timed out.
    Timeout,
    /// A bounded resource was exhausted.
    ResourceExhaustion,
    /// The adapter failed.
    AdapterFailure,
    /// Required provenance was unavailable.
    UnavailableProvenance,
}

/// One validated ordered calibration entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonCalibrationEntry {
    inner: ComparisonCalibrationEntryKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ComparisonCalibrationEntryKind {
    /// One empirical subject with stable same-engine repetitions.
    SameEngineRepetition {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// Empirical workload identity source.
        workload: ComparisonWorkload,
        /// Repeated reference subject.
        subject: ComparisonSubject,
        /// Policy-inert descriptive observations.
        metrics: ComparisonMetrics,
    },
    /// Two build cells bound to one workload and common compute path.
    SameComputePathControl {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// Empirical workload identity source.
        workload: ComparisonWorkload,
        /// Build-independent path shared by both cells.
        compute_path: Box<ComparisonComputePath>,
        /// First build cell.
        left: ComparisonSubject,
        /// Second build cell.
        right: ComparisonSubject,
        /// Relation derived from exact `RunId` equality.
        relation: PairRelation,
        /// Policy-inert descriptive observations.
        metrics: ComparisonMetrics,
    },
    /// A constructed exact-top-tie mechanics control.
    ExactTieControl {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// Constructed workload carrying exact vector bits.
        workload: ComparisonWorkload,
        /// Strictly increasing tied token IDs.
        tied_token_ids: Vec<u32>,
        /// Deterministic first tied token ID.
        winner_token_id: u32,
        /// Number of fixed evaluations retained for this control.
        evaluations: u32,
    },
    /// A constructed near-tie mechanics control retaining exact margin bits.
    ConstructedNearTieControl {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// Constructed workload carrying exact vector bits.
        workload: ComparisonWorkload,
        /// Actual top token ID.
        winner_token_id: u32,
        /// Actual runner-up token ID.
        runner_up_token_id: u32,
        /// Exact binary64 top-minus-runner-up margin.
        margin: ExactF64,
        /// Number of fixed evaluations retained for this control.
        evaluations: u32,
    },
    /// A clean cross-implementation empirical pair.
    CleanCrossImplementationControl {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// Empirical workload identity source.
        workload: ComparisonWorkload,
        /// Reference/left subject.
        left: ComparisonSubject,
        /// Candidate/right subject.
        right: ComparisonSubject,
        /// Relation derived from exact `RunId` equality.
        relation: PairRelation,
        /// Policy-inert descriptive observations.
        metrics: ComparisonMetrics,
    },
    /// A fixed-roster arm that could not provide an admissible observation.
    Excluded {
        /// Consecutive document ordinal.
        ordinal: u64,
        /// The fixed arm that was intended.
        intended_arm: IntendedArm,
        /// One closed infrastructure/provenance reason.
        reason: ExclusionReason,
    },
}

impl ComparisonCalibrationEntry {
    /// Constructs one same-engine empirical entry.
    ///
    /// # Errors
    ///
    /// Returns an error when the workload is not empirical or the retained
    /// subject or metrics fail validation.
    pub fn same_engine_repetition(
        ordinal: u64,
        workload: ComparisonWorkload,
        subject: ComparisonSubject,
        metrics: ComparisonMetrics,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            inner: ComparisonCalibrationEntryKind::SameEngineRepetition {
                ordinal,
                workload,
                subject,
                metrics,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs one same-compute-path pair, deriving its relation.
    ///
    /// # Errors
    ///
    /// Returns an error when the workload is not empirical, the compute path
    /// is not bound to that workload, the cells do not share the path
    /// implementation identity, the pair requires recorded builds that are
    /// absent, the repetitions are not stable, or the metrics fail validation.
    pub fn same_compute_path_control(
        ordinal: u64,
        workload: ComparisonWorkload,
        compute_path: ComparisonComputePath,
        left: ComparisonSubject,
        right: ComparisonSubject,
        metrics: ComparisonMetrics,
    ) -> Result<Self, ComparisonCalibrationError> {
        let relation = PairRelation::derive(&left, &right);
        let value = Self {
            inner: ComparisonCalibrationEntryKind::SameComputePathControl {
                ordinal,
                workload,
                compute_path: Box::new(compute_path),
                left,
                right,
                relation,
                metrics,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs and validates an exact-tie mechanics control.
    ///
    /// # Errors
    ///
    /// Returns an error when the workload is not constructed, the evaluations
    /// count is not two, the tied token IDs are not strictly increasing, the
    /// winner is not the first tied ID, the tied values are not numerically
    /// equal, the winner is not the global maximum, or a numerically equal
    /// token is omitted from the tie list.
    pub fn exact_tie_control(
        ordinal: u64,
        workload: ComparisonWorkload,
        tied_token_ids: Vec<u32>,
        winner_token_id: u32,
        evaluations: u32,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            inner: ComparisonCalibrationEntryKind::ExactTieControl {
                ordinal,
                workload,
                tied_token_ids,
                winner_token_id,
                evaluations,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs and validates a near-tie mechanics control.  The supplied
    /// margin must match exact binary64 subtraction from the retained vector.
    ///
    /// # Errors
    ///
    /// Returns an error when the workload is not constructed, the evaluations
    /// count is not two, the winner and runner-up are not distinct, the winner
    /// is not strictly above the runner-up, the runner-up is not the actual
    /// second value with the lowest-token-ID tiebreak, or the margin does not
    /// match the exact binary64 top-minus-runner-up.
    pub fn constructed_near_tie_control(
        ordinal: u64,
        workload: ComparisonWorkload,
        winner_token_id: u32,
        runner_up_token_id: u32,
        margin: ExactF64,
        evaluations: u32,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            inner: ComparisonCalibrationEntryKind::ConstructedNearTieControl {
                ordinal,
                workload,
                winner_token_id,
                runner_up_token_id,
                margin,
                evaluations,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs one clean cross-implementation pair, deriving its relation.
    ///
    /// # Errors
    ///
    /// Returns an error when the workload is not empirical, the two cells share
    /// an implementation identity, the pair requires recorded builds that are
    /// absent, the repetitions are not stable, or the metrics fail validation.
    pub fn clean_cross_implementation_control(
        ordinal: u64,
        workload: ComparisonWorkload,
        left: ComparisonSubject,
        right: ComparisonSubject,
        metrics: ComparisonMetrics,
    ) -> Result<Self, ComparisonCalibrationError> {
        let relation = PairRelation::derive(&left, &right);
        let value = Self {
            inner: ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
                ordinal,
                workload,
                left,
                right,
                relation,
                metrics,
            },
        };
        value.validate()?;
        Ok(value)
    }

    /// Constructs a typed exclusion entry.
    #[must_use]
    pub const fn excluded(
        ordinal: u64,
        intended_arm: IntendedArm,
        reason: ExclusionReason,
    ) -> Self {
        Self {
            inner: ComparisonCalibrationEntryKind::Excluded {
                ordinal,
                intended_arm,
                reason,
            },
        }
    }

    /// Returns this entry's consecutive ordinal.
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        match &self.inner {
            ComparisonCalibrationEntryKind::SameEngineRepetition { ordinal, .. }
            | ComparisonCalibrationEntryKind::SameComputePathControl { ordinal, .. }
            | ComparisonCalibrationEntryKind::ExactTieControl { ordinal, .. }
            | ComparisonCalibrationEntryKind::ConstructedNearTieControl { ordinal, .. }
            | ComparisonCalibrationEntryKind::CleanCrossImplementationControl { ordinal, .. }
            | ComparisonCalibrationEntryKind::Excluded { ordinal, .. } => *ordinal,
        }
    }

    /// Reports whether this entry is an infrastructural exclusion.
    #[must_use]
    pub const fn is_excluded(&self) -> bool {
        matches!(self.inner, ComparisonCalibrationEntryKind::Excluded { .. })
    }

    /// Returns the intended arm this entry occupies (the excluded arm for an
    /// exclusion, the arm itself for a collected slot).
    #[must_use]
    pub const fn intended_arm(&self) -> IntendedArm {
        match self.inner {
            ComparisonCalibrationEntryKind::SameEngineRepetition { .. } => {
                IntendedArm::SameEngineRepetition
            }
            ComparisonCalibrationEntryKind::SameComputePathControl { .. } => {
                IntendedArm::SameComputePathControl
            }
            ComparisonCalibrationEntryKind::ExactTieControl { .. } => IntendedArm::ExactTieControl,
            ComparisonCalibrationEntryKind::ConstructedNearTieControl { .. } => {
                IntendedArm::ConstructedNearTieControl
            }
            ComparisonCalibrationEntryKind::CleanCrossImplementationControl { .. } => {
                IntendedArm::CleanCrossImplementationControl
            }
            ComparisonCalibrationEntryKind::Excluded { intended_arm, .. } => intended_arm,
        }
    }

    /// Returns the exclusion reason when this entry is an infrastructural
    /// exclusion, or `None` for a collected slot.
    #[must_use]
    pub const fn exclusion_reason(&self) -> Option<ExclusionReason> {
        match self.inner {
            ComparisonCalibrationEntryKind::Excluded { reason, .. } => Some(reason),
            _ => None,
        }
    }

    fn from_raw(raw: RawComparisonCalibrationEntry) -> Result<Self, ComparisonCalibrationError> {
        let kind = match raw {
            RawComparisonCalibrationEntry::SameEngineRepetition {
                ordinal,
                workload,
                subject,
                metrics,
            } => ComparisonCalibrationEntryKind::SameEngineRepetition {
                ordinal,
                workload: ComparisonWorkload::from_raw(workload)?,
                subject: ComparisonSubject::from_raw(subject)?,
                metrics: ComparisonMetrics::from_raw(metrics)?,
            },
            RawComparisonCalibrationEntry::SameComputePathControl {
                ordinal,
                workload,
                compute_path,
                left,
                right,
                relation,
                metrics,
            } => ComparisonCalibrationEntryKind::SameComputePathControl {
                ordinal,
                workload: ComparisonWorkload::from_raw(workload)?,
                compute_path: Box::new(ComparisonComputePath::from_raw(*compute_path)?),
                left: ComparisonSubject::from_raw(left)?,
                right: ComparisonSubject::from_raw(right)?,
                relation,
                metrics: ComparisonMetrics::from_raw(metrics)?,
            },
            RawComparisonCalibrationEntry::ExactTieControl {
                ordinal,
                workload,
                tied_token_ids,
                winner_token_id,
                evaluations,
            } => ComparisonCalibrationEntryKind::ExactTieControl {
                ordinal,
                workload: ComparisonWorkload::from_raw(workload)?,
                tied_token_ids,
                winner_token_id,
                evaluations,
            },
            RawComparisonCalibrationEntry::ConstructedNearTieControl {
                ordinal,
                workload,
                winner_token_id,
                runner_up_token_id,
                margin,
                evaluations,
            } => ComparisonCalibrationEntryKind::ConstructedNearTieControl {
                ordinal,
                workload: ComparisonWorkload::from_raw(workload)?,
                winner_token_id,
                runner_up_token_id,
                margin: ExactF64::parse_bits(&margin)?,
                evaluations,
            },
            RawComparisonCalibrationEntry::CleanCrossImplementationControl {
                ordinal,
                workload,
                left,
                right,
                relation,
                metrics,
            } => ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
                ordinal,
                workload: ComparisonWorkload::from_raw(workload)?,
                left: ComparisonSubject::from_raw(left)?,
                right: ComparisonSubject::from_raw(right)?,
                relation,
                metrics: ComparisonMetrics::from_raw(metrics)?,
            },
            RawComparisonCalibrationEntry::Excluded {
                ordinal,
                intended_arm,
                reason,
            } => ComparisonCalibrationEntryKind::Excluded {
                ordinal,
                intended_arm,
                reason,
            },
        };
        let value = Self { inner: kind };
        value.validate()?;
        Ok(value)
    }

    fn to_raw(&self) -> RawComparisonCalibrationEntry {
        match &self.inner {
            ComparisonCalibrationEntryKind::SameEngineRepetition {
                ordinal,
                workload,
                subject,
                metrics,
            } => RawComparisonCalibrationEntry::SameEngineRepetition {
                ordinal: *ordinal,
                workload: workload.to_raw(),
                subject: subject.to_raw(),
                metrics: metrics.to_raw(),
            },
            ComparisonCalibrationEntryKind::SameComputePathControl {
                ordinal,
                workload,
                compute_path,
                left,
                right,
                relation,
                metrics,
            } => RawComparisonCalibrationEntry::SameComputePathControl {
                ordinal: *ordinal,
                workload: workload.to_raw(),
                compute_path: Box::new(compute_path.to_raw()),
                left: left.to_raw(),
                right: right.to_raw(),
                relation: *relation,
                metrics: metrics.to_raw(),
            },
            ComparisonCalibrationEntryKind::ExactTieControl {
                ordinal,
                workload,
                tied_token_ids,
                winner_token_id,
                evaluations,
            } => RawComparisonCalibrationEntry::ExactTieControl {
                ordinal: *ordinal,
                workload: workload.to_raw(),
                tied_token_ids: tied_token_ids.clone(),
                winner_token_id: *winner_token_id,
                evaluations: *evaluations,
            },
            ComparisonCalibrationEntryKind::ConstructedNearTieControl {
                ordinal,
                workload,
                winner_token_id,
                runner_up_token_id,
                margin,
                evaluations,
            } => RawComparisonCalibrationEntry::ConstructedNearTieControl {
                ordinal: *ordinal,
                workload: workload.to_raw(),
                winner_token_id: *winner_token_id,
                runner_up_token_id: *runner_up_token_id,
                margin: margin.bits_string(),
                evaluations: *evaluations,
            },
            ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
                ordinal,
                workload,
                left,
                right,
                relation,
                metrics,
            } => RawComparisonCalibrationEntry::CleanCrossImplementationControl {
                ordinal: *ordinal,
                workload: workload.to_raw(),
                left: left.to_raw(),
                right: right.to_raw(),
                relation: *relation,
                metrics: metrics.to_raw(),
            },
            ComparisonCalibrationEntryKind::Excluded {
                ordinal,
                intended_arm,
                reason,
            } => RawComparisonCalibrationEntry::Excluded {
                ordinal: *ordinal,
                intended_arm: *intended_arm,
                reason: *reason,
            },
        }
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        match &self.inner {
            ComparisonCalibrationEntryKind::SameEngineRepetition {
                workload,
                subject,
                metrics,
                ..
            } => {
                require_empirical(workload)?;
                subject.validate()?;
                metrics.validate()?;
            }
            ComparisonCalibrationEntryKind::SameComputePathControl {
                workload,
                compute_path,
                left,
                right,
                relation,
                metrics,
                ..
            } => {
                require_empirical(workload)?;
                if compute_path.workload_id != workload.identity()? {
                    return Err(invalid(
                        "same-compute-path control path is bound to a different workload",
                    ));
                }
                if left.implementation_id != right.implementation_id
                    || left.implementation_id.as_str() != compute_path.implementation_id()
                {
                    return Err(invalid(
                        "same-compute-path subjects must share the path implementation identity",
                    ));
                }
                validate_pair(left, right, *relation, true)?;
                metrics.validate()?;
            }
            ComparisonCalibrationEntryKind::ExactTieControl {
                workload,
                tied_token_ids,
                winner_token_id,
                evaluations,
                ..
            } => {
                validate_constructed(workload)?;
                if *evaluations != 2 {
                    return Err(invalid(
                        "exact-tie controls must retain exactly two evaluations",
                    ));
                }
                validate_tie(workload, tied_token_ids, *winner_token_id)?;
            }
            ComparisonCalibrationEntryKind::ConstructedNearTieControl {
                workload,
                winner_token_id,
                runner_up_token_id,
                margin,
                evaluations,
                ..
            } => {
                validate_constructed(workload)?;
                if *evaluations != 2 {
                    return Err(invalid(
                        "near-tie controls must retain exactly two evaluations",
                    ));
                }
                validate_near_tie(workload, *winner_token_id, *runner_up_token_id, *margin)?;
            }
            ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
                workload,
                left,
                right,
                relation,
                metrics,
                ..
            } => {
                require_empirical(workload)?;
                validate_pair(left, right, *relation, true)?;
                metrics.validate()?;
                if left.implementation_id == right.implementation_id {
                    return Err(invalid(
                        "cross-implementation controls require distinct implementation IDs",
                    ));
                }
            }
            ComparisonCalibrationEntryKind::Excluded { .. } => {}
        }
        Ok(())
    }
}

fn require_empirical(workload: &ComparisonWorkload) -> Result<(), ComparisonCalibrationError> {
    if !matches!(&workload.source, WorkloadSource::Empirical { .. }) {
        return Err(invalid(
            "this calibration arm requires an empirical workload",
        ));
    }
    workload.validate()
}

fn validate_constructed(
    workload: &ComparisonWorkload,
) -> Result<&[ExactF64], ComparisonCalibrationError> {
    match &workload.source {
        WorkloadSource::Constructed { values, .. } => {
            workload.validate()?;
            Ok(values)
        }
        WorkloadSource::Empirical { .. } => Err(invalid(
            "this calibration arm requires a constructed workload",
        )),
    }
}

fn validate_pair(
    left: &ComparisonSubject,
    right: &ComparisonSubject,
    relation: PairRelation,
    require_recorded_builds: bool,
) -> Result<(), ComparisonCalibrationError> {
    left.validate()?;
    right.validate()?;
    if left.run_ids.len() != right.run_ids.len() {
        return Err(invalid(
            "paired subjects must have the same repetition count",
        ));
    }
    if require_recorded_builds && (!left.build.is_recorded() || !right.build.is_recorded()) {
        return Err(invalid("pair arms require recorded build identities"));
    }
    if left
        .run_ids
        .iter()
        .any(|run_id| Some(run_id) != left.run_ids.first())
        || right
            .run_ids
            .iter()
            .any(|run_id| Some(run_id) != right.run_ids.first())
    {
        return Err(invalid(
            "pair subjects require stable repetitions with one representative RunId",
        ));
    }
    if relation != PairRelation::derive(left, right) {
        return Err(invalid("pair relation does not match exact RunId equality"));
    }
    Ok(())
}

fn validate_tie(
    workload: &ComparisonWorkload,
    tied_token_ids: &[u32],
    winner_token_id: u32,
) -> Result<(), ComparisonCalibrationError> {
    let values = validate_constructed(workload)?;
    if tied_token_ids.len() < 2 || tied_token_ids.len() > MAX_VECTOR_LENGTH {
        return Err(invalid("exact-tie token IDs must contain 2..=4096 entries"));
    }
    if tied_token_ids.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid("exact-tie token IDs must be strictly increasing"));
    }
    if winner_token_id != tied_token_ids[0] {
        return Err(invalid("exact-tie winner must be the first tied token ID"));
    }
    let first_value = values[checked_token_index(tied_token_ids[0], values.len())?];
    for token_id in tied_token_ids {
        let index = checked_token_index(*token_id, values.len())?;
        if values[index].value().partial_cmp(&first_value.value())
            != Some(std::cmp::Ordering::Equal)
        {
            return Err(invalid(
                "exact-tie token IDs do not identify numerically equal values",
            ));
        }
    }
    for (index, value) in values.iter().enumerate() {
        if value.value().partial_cmp(&first_value.value()) == Some(std::cmp::Ordering::Greater) {
            return Err(invalid(
                "exact-tie value must be the global maximum of the retained vector",
            ));
        }
        let token_id = u32::try_from(index).map_err(|_| invalid("vector index exceeds u32"))?;
        if tied_token_ids.binary_search(&token_id).is_err()
            && value.value().partial_cmp(&first_value.value()) == Some(std::cmp::Ordering::Equal)
        {
            return Err(invalid(
                "exact-tie token list omits a numerically equal token",
            ));
        }
    }
    Ok(())
}

fn validate_near_tie(
    workload: &ComparisonWorkload,
    winner_token_id: u32,
    runner_up_token_id: u32,
    margin: ExactF64,
) -> Result<(), ComparisonCalibrationError> {
    let values = validate_constructed(workload)?;
    let winner_index = checked_token_index(winner_token_id, values.len())?;
    let runner_index = checked_token_index(runner_up_token_id, values.len())?;
    if winner_token_id == runner_up_token_id {
        return Err(invalid("near-tie winner and runner-up IDs must differ"));
    }
    let winner = values[winner_index].value();
    let runner = values[runner_index].value();
    if !winner.is_finite()
        || !runner.is_finite()
        || winner.partial_cmp(&runner) != Some(std::cmp::Ordering::Greater)
    {
        return Err(invalid("near-tie winner must be strictly above runner-up"));
    }
    for (index, value) in values.iter().enumerate() {
        if index == winner_index {
            continue;
        }
        // Equal maxima are an exact tie, not a near tie: the lower token ID
        // must win there, so any other token equal to the winner rejects this
        // near-tie record regardless of its index.
        if value.value().partial_cmp(&winner) == Some(std::cmp::Ordering::Equal) {
            return Err(invalid(
                "near-tie vector has equal maxima and must be an exact tie, not a near tie",
            ));
        }
        if value.value().partial_cmp(&winner) == Some(std::cmp::Ordering::Greater) {
            return Err(invalid("near-tie winner is not the actual top value"));
        }
        if index != runner_index {
            match value.value().partial_cmp(&runner) {
                Some(std::cmp::Ordering::Greater) => {
                    return Err(invalid("near-tie runner-up is not the actual second value"));
                }
                Some(std::cmp::Ordering::Equal) if index < runner_index => {
                    return Err(invalid(
                        "near-tie runner-up must use the lowest token ID on a numeric tie",
                    ));
                }
                _ => {}
            }
        }
    }
    let expected = ExactF64::from_f64(winner - runner)?;
    if margin != expected {
        return Err(invalid(
            "near-tie margin does not match exact binary64 top-minus-runner-up",
        ));
    }
    Ok(())
}

fn checked_token_index(token_id: u32, len: usize) -> Result<usize, ComparisonCalibrationError> {
    let index = usize::try_from(token_id)
        .map_err(|_| invalid("token ID cannot be represented by host usize"))?;
    if index >= len {
        Err(invalid("token ID is outside the retained vector"))
    } else {
        Ok(index)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "arm", rename_all = "snake_case", deny_unknown_fields)]
enum RawComparisonCalibrationEntry {
    /// Same-engine empirical repetition.
    SameEngineRepetition {
        ordinal: u64,
        workload: RawComparisonWorkload,
        subject: RawComparisonSubject,
        metrics: RawComparisonMetrics,
    },
    /// Same-compute-path build/control pair.
    SameComputePathControl {
        ordinal: u64,
        workload: RawComparisonWorkload,
        compute_path: Box<RawComparisonComputePath>,
        left: RawComparisonSubject,
        right: RawComparisonSubject,
        relation: PairRelation,
        metrics: RawComparisonMetrics,
    },
    /// Exact-tie mechanics control.
    ExactTieControl {
        ordinal: u64,
        workload: RawComparisonWorkload,
        tied_token_ids: Vec<u32>,
        winner_token_id: u32,
        evaluations: u32,
    },
    /// Near-tie mechanics control.
    ConstructedNearTieControl {
        ordinal: u64,
        workload: RawComparisonWorkload,
        winner_token_id: u32,
        runner_up_token_id: u32,
        margin: String,
        evaluations: u32,
    },
    /// Clean cross-implementation pair.
    CleanCrossImplementationControl {
        ordinal: u64,
        workload: RawComparisonWorkload,
        left: RawComparisonSubject,
        right: RawComparisonSubject,
        relation: PairRelation,
        metrics: RawComparisonMetrics,
    },
    /// Excluded fixed-roster arm.
    Excluded {
        ordinal: u64,
        intended_arm: IntendedArm,
        reason: ExclusionReason,
    },
}

/// A strict canonical v0 calibration artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComparisonCalibrationSpec {
    schema: String,
    schema_version: u32,
    calibration_version: u32,
    entries: Vec<ComparisonCalibrationEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawComparisonCalibrationSpec {
    schema: String,
    schema_version: u32,
    calibration_version: u32,
    entries: Vec<RawComparisonCalibrationEntry>,
}

impl ComparisonCalibrationSpec {
    /// Validates and constructs the v0 artifact from consecutive entries.
    ///
    /// # Errors
    ///
    /// Returns an error when the schema or version is wrong, the entry count
    /// is outside `1..=MAX_CALIBRATION_ENTRIES`, the ordinals are not
    /// consecutive from zero, any entry fails validation, or an aggregate cap
    /// is exceeded.
    pub fn new(
        entries: Vec<ComparisonCalibrationEntry>,
    ) -> Result<Self, ComparisonCalibrationError> {
        let value = Self {
            schema: COMPARISON_CALIBRATION_SCHEMA.to_owned(),
            schema_version: COMPARISON_CALIBRATION_VERSION,
            calibration_version: COMPARISON_CALIBRATION_VERSION,
            entries,
        };
        value.validate()?;
        Ok(value)
    }

    /// Returns the fixed schema name.
    #[must_use]
    pub const fn schema() -> &'static str {
        COMPARISON_CALIBRATION_SCHEMA
    }

    /// Returns the fixed schema/calibration version.
    #[must_use]
    pub const fn version() -> u32 {
        COMPARISON_CALIBRATION_VERSION
    }

    /// Returns the schema version field.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns the calibration roster version field.
    #[must_use]
    pub const fn calibration_version(&self) -> u32 {
        self.calibration_version
    }

    /// Returns the validated ordered entries.
    #[must_use]
    pub fn entries(&self) -> &[ComparisonCalibrationEntry] {
        &self.entries
    }

    /// Parses one exact canonical v0 artifact.
    ///
    /// # Errors
    ///
    /// Returns an error when the bytes are not strict canonical JSON, do not
    /// match the closed wire representation, or fail semantic validation.
    pub fn from_canonical_json(bytes: &[u8]) -> Result<Self, ComparisonCalibrationError> {
        canonical_json::verify(bytes)?;
        let raw: RawComparisonCalibrationSpec = canonical_json::from_slice(bytes)?;
        let value = Self {
            schema: raw.schema,
            schema_version: raw.schema_version,
            calibration_version: raw.calibration_version,
            entries: raw
                .entries
                .into_iter()
                .map(ComparisonCalibrationEntry::from_raw)
                .collect::<Result<Vec<_>, _>>()?,
        };
        value.validate()?;
        Ok(value)
    }

    /// Serializes this validated artifact as strict canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns an error when an invariant is violated, serialization fails, or
    /// the canonical bytes exceed the 16 MiB pre-parse bound.
    pub fn canonical_json(&self) -> Result<Vec<u8>, ComparisonCalibrationError> {
        self.validate()?;
        let raw = RawComparisonCalibrationSpec {
            schema: self.schema.clone(),
            schema_version: self.schema_version,
            calibration_version: self.calibration_version,
            entries: self
                .entries
                .iter()
                .map(ComparisonCalibrationEntry::to_raw)
                .collect(),
        };
        let bytes = canonical_json::to_vec(&raw)?;
        if bytes.len() > canonical_json::MAX_CANONICAL_JSON_BYTES {
            return Err(ComparisonCalibrationError::CanonicalJson(
                CanonicalJsonError::InputTooLarge,
            ));
        }
        Ok(bytes)
    }

    /// Computes the domain-separated identity of the canonical artifact.
    /// The identity is never embedded in the artifact itself.
    ///
    /// # Errors
    ///
    /// Returns an error if the validated canonical artifact cannot canonicalize.
    pub fn identity(&self) -> Result<ComparisonCalibrationId, ComparisonCalibrationError> {
        let bytes = self.canonical_json()?;
        ComparisonCalibrationId::from_canonical_bytes(&bytes)
            .map_err(ComparisonCalibrationError::CanonicalJson)
    }

    /// Alias for [`Self::identity`].
    ///
    /// # Errors
    ///
    /// Returns an error if the validated canonical artifact cannot canonicalize.
    pub fn id(&self) -> Result<ComparisonCalibrationId, ComparisonCalibrationError> {
        self.identity()
    }

    fn validate(&self) -> Result<(), ComparisonCalibrationError> {
        if self.schema != COMPARISON_CALIBRATION_SCHEMA
            || self.schema_version != COMPARISON_CALIBRATION_VERSION
            || self.calibration_version != COMPARISON_CALIBRATION_VERSION
        {
            return Err(invalid(
                "unsupported comparison-calibration schema or version",
            ));
        }
        if self.entries.is_empty() || self.entries.len() > MAX_CALIBRATION_ENTRIES {
            return Err(invalid(format!(
                "calibration entries must contain 1..={MAX_CALIBRATION_ENTRIES} entries"
            )));
        }
        let mut totals = AggregateTotals::default();
        for entry in &self.entries {
            if entry.ordinal() != totals.next_ordinal {
                return Err(invalid(
                    "calibration entry ordinals must be consecutive from zero",
                ));
            }
            totals.next_ordinal = totals
                .next_ordinal
                .checked_add(1)
                .ok_or_else(|| invalid("calibration ordinal overflow"))?;
            entry.validate()?;
            totals.accumulate(entry)?;
        }
        totals.enforce_caps()?;
        Ok(())
    }
}

/// Running aggregate counters for one artifact's retained evidence.
#[derive(Default)]
struct AggregateTotals {
    next_ordinal: u64,
    total_run_ids: usize,
    total_values: usize,
    total_token_ids: usize,
}

impl AggregateTotals {
    fn add_run_ids(&mut self, count: usize) -> Result<(), ComparisonCalibrationError> {
        self.total_run_ids = self
            .total_run_ids
            .checked_add(count)
            .ok_or_else(|| invalid("total run ID count overflow"))?;
        Ok(())
    }

    fn add_token_ids(&mut self, count: usize) -> Result<(), ComparisonCalibrationError> {
        self.total_token_ids = self
            .total_token_ids
            .checked_add(count)
            .ok_or_else(|| invalid("total token ID count overflow"))?;
        Ok(())
    }

    fn add_values(&mut self, count: usize) -> Result<(), ComparisonCalibrationError> {
        self.total_values = self
            .total_values
            .checked_add(count)
            .ok_or_else(|| invalid("total value count overflow"))?;
        Ok(())
    }

    fn add_top_k_tokens(&mut self, top_k: &TopKMetric) -> Result<(), ComparisonCalibrationError> {
        let count = top_k
            .left_tokens
            .len()
            .checked_add(top_k.right_tokens.len())
            .ok_or_else(|| invalid("total token ID count overflow"))?;
        self.add_token_ids(count)
    }

    fn accumulate(
        &mut self,
        entry: &ComparisonCalibrationEntry,
    ) -> Result<(), ComparisonCalibrationError> {
        match &entry.inner {
            ComparisonCalibrationEntryKind::SameEngineRepetition {
                subject, metrics, ..
            } => {
                self.add_run_ids(subject.run_ids.len())?;
                self.add_top_k_tokens(&metrics.top_k)?;
            }
            ComparisonCalibrationEntryKind::SameComputePathControl {
                left,
                right,
                metrics,
                ..
            }
            | ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
                left,
                right,
                metrics,
                ..
            } => {
                self.add_run_ids(left.run_ids.len())?;
                self.add_run_ids(right.run_ids.len())?;
                self.add_top_k_tokens(&metrics.top_k)?;
            }
            ComparisonCalibrationEntryKind::ExactTieControl {
                workload,
                tied_token_ids,
                ..
            } => {
                self.add_values(workload.values().map_or(0, <[ExactF64]>::len))?;
                self.add_token_ids(tied_token_ids.len())?;
            }
            ComparisonCalibrationEntryKind::ConstructedNearTieControl { workload, .. } => {
                self.add_values(workload.values().map_or(0, <[ExactF64]>::len))?;
                self.add_token_ids(2)?;
            }
            ComparisonCalibrationEntryKind::Excluded { .. } => {}
        }
        Ok(())
    }

    fn enforce_caps(&self) -> Result<(), ComparisonCalibrationError> {
        if self.total_run_ids > MAX_TOTAL_RUN_IDS {
            return Err(invalid(format!(
                "artifact retains at most {MAX_TOTAL_RUN_IDS} run IDs"
            )));
        }
        if self.total_values > MAX_TOTAL_VALUES {
            return Err(invalid(format!(
                "artifact retains at most {MAX_TOTAL_VALUES} exact values"
            )));
        }
        if self.total_token_ids > MAX_TOTAL_TOKEN_IDS {
            return Err(invalid(format!(
                "artifact retains at most {MAX_TOTAL_TOKEN_IDS} token IDs"
            )));
        }
        Ok(())
    }
}

impl Serialize for ComparisonCalibrationSpec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let bytes = self.canonical_json().map_err(serde::ser::Error::custom)?;
        let value: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(serde::ser::Error::custom)?;
        value.serialize(serializer)
    }
}

/// A validated view of a complete preregistered v0 calibration roster.
///
/// This wrapper is the only form a v0 collector and evidence-acceptance path
/// may treat as the complete evidence record. It requires all
/// [`PREREGISTERED_ROSTER_V0_SLOTS`] slots, in fixed arm order, with the exact
/// seeds, repetition counts, constructed-control vectors, and profile bindings
/// preregistered by the accepted W1.P decision. The generic
/// [`ComparisonCalibrationSpec`] bound of 1–4,096 entries stays for the wire
/// contract; only this view asserts roster completeness.
///
/// An exclusion binds its expected slot through its ordinal and intended arm,
/// and the nine constructed mechanics slots (ordinals 24–32) are never
/// excludable for infrastructure reasons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreregisteredCalibrationRosterV0 {
    spec: ComparisonCalibrationSpec,
}

impl PreregisteredCalibrationRosterV0 {
    /// Validates that `spec` is exactly the preregistered v0 roster.
    ///
    /// # Errors
    ///
    /// Returns an error when the entry count is not exactly
    /// [`PREREGISTERED_ROSTER_V0_SLOTS`], any slot's arm does not match the
    /// fixed roster order, an empirical slot's seed or repetition count is
    /// wrong, a constructed-control slot's exact vector or winner/runner-up
    /// is wrong, a clean cross-implementation slot's adapter/profile binding is
    /// wrong, an exclusion's intended arm does not match its ordinal, or an
    /// exclusion occupies a non-excludable constructed mechanics slot.
    pub fn from_spec(spec: &ComparisonCalibrationSpec) -> Result<Self, ComparisonCalibrationError> {
        validate_roster(spec)?;
        Ok(Self { spec: spec.clone() })
    }

    /// Returns the underlying validated calibration artifact.
    #[must_use]
    pub fn spec(&self) -> &ComparisonCalibrationSpec {
        &self.spec
    }

    /// Returns the domain-separated identity of the complete roster artifact.
    ///
    /// # Errors
    ///
    /// Returns an error if the validated canonical artifact cannot canonicalize.
    pub fn identity(&self) -> Result<ComparisonCalibrationId, ComparisonCalibrationError> {
        self.spec.identity()
    }
}

fn validate_roster(spec: &ComparisonCalibrationSpec) -> Result<(), ComparisonCalibrationError> {
    let entries = spec.entries();
    if entries.len() != PREREGISTERED_ROSTER_V0_SLOTS {
        return Err(invalid(format!(
            "preregistered v0 roster requires exactly {PREREGISTERED_ROSTER_V0_SLOTS} slots, got {}",
            entries.len()
        )));
    }
    for (ordinal, entry) in entries.iter().enumerate() {
        validate_one_roster_entry(ordinal, entry)?;
    }
    Ok(())
}

fn validate_one_roster_entry(
    ordinal: usize,
    entry: &ComparisonCalibrationEntry,
) -> Result<(), ComparisonCalibrationError> {
    let expected_arm = ROSTER_ARMS[ordinal];
    match &entry.inner {
        ComparisonCalibrationEntryKind::Excluded { intended_arm, .. } => {
            if is_constructed_mechanics_ordinal(ordinal) {
                return Err(invalid(format!(
                    "constructed mechanics slot {ordinal} is not excludable"
                )));
            }
            if *intended_arm != expected_arm {
                return Err(invalid(format!(
                    "exclusion at ordinal {ordinal} names arm {intended_arm:?} but slot expects {expected_arm:?}"
                )));
            }
        }
        ComparisonCalibrationEntryKind::SameEngineRepetition {
            workload, subject, ..
        } => {
            require_arm(
                ordinal,
                expected_arm,
                IntendedArm::SameEngineRepetition,
                "same_engine_repetition",
            )?;
            validate_same_engine_slot(ordinal, workload, subject)?;
        }
        ComparisonCalibrationEntryKind::SameComputePathControl {
            workload,
            left,
            right,
            ..
        } => {
            require_arm(
                ordinal,
                expected_arm,
                IntendedArm::SameComputePathControl,
                "same_compute_path_control",
            )?;
            validate_same_compute_path_slot(ordinal, workload, left, right)?;
        }
        ComparisonCalibrationEntryKind::ExactTieControl {
            workload,
            tied_token_ids,
            winner_token_id,
            evaluations,
            ..
        } => {
            require_arm(
                ordinal,
                expected_arm,
                IntendedArm::ExactTieControl,
                "exact_tie_control",
            )?;
            validate_exact_tie_slot(
                ordinal,
                workload,
                tied_token_ids,
                *winner_token_id,
                *evaluations,
            )?;
        }
        ComparisonCalibrationEntryKind::ConstructedNearTieControl {
            workload,
            winner_token_id,
            runner_up_token_id,
            margin,
            evaluations,
            ..
        } => {
            require_arm(
                ordinal,
                expected_arm,
                IntendedArm::ConstructedNearTieControl,
                "constructed_near_tie_control",
            )?;
            validate_near_tie_slot(
                ordinal,
                workload,
                *winner_token_id,
                *runner_up_token_id,
                *margin,
                *evaluations,
            )?;
        }
        ComparisonCalibrationEntryKind::CleanCrossImplementationControl {
            workload,
            left,
            right,
            ..
        } => {
            require_arm(
                ordinal,
                expected_arm,
                IntendedArm::CleanCrossImplementationControl,
                "clean_cross_implementation_control",
            )?;
            validate_clean_cross_slot(ordinal, workload, left, right)?;
        }
    }
    Ok(())
}

fn require_arm(
    ordinal: usize,
    expected: IntendedArm,
    actual: IntendedArm,
    actual_name: &str,
) -> Result<(), ComparisonCalibrationError> {
    if expected != actual {
        return Err(invalid(format!(
            "roster slot {ordinal} must be {expected:?}, not {actual_name}"
        )));
    }
    Ok(())
}

fn is_constructed_mechanics_ordinal(ordinal: usize) -> bool {
    (SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS
        ..SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS + CONSTRUCTED_MECHANICS_SLOTS)
        .contains(&ordinal)
}

fn roster_seed(ordinal: usize) -> u64 {
    if ordinal < SAME_ENGINE_SLOTS {
        SAME_ENGINE_SEEDS[ordinal]
    } else if ordinal < SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS {
        SAME_ENGINE_SEEDS[ordinal - SAME_ENGINE_SLOTS]
    } else {
        CLEAN_CROSS_SEEDS
            [ordinal - SAME_ENGINE_SLOTS - SAME_COMPUTE_PATH_SLOTS - CONSTRUCTED_MECHANICS_SLOTS]
    }
}

fn require_roster_seed(
    ordinal: usize,
    workload: &ComparisonWorkload,
) -> Result<(), ComparisonCalibrationError> {
    match workload.seed() {
        Some(seed) if seed.value() == roster_seed(ordinal) => Ok(()),
        _ => Err(invalid(format!(
            "roster slot {ordinal} must bind seed {}",
            roster_seed(ordinal)
        ))),
    }
}

fn require_roster_repetitions(
    ordinal: usize,
    subject: &ComparisonSubject,
) -> Result<(), ComparisonCalibrationError> {
    if subject.run_ids().len() != ROSTER_REPETITIONS {
        return Err(invalid(format!(
            "roster slot {ordinal} must retain {ROSTER_REPETITIONS} run IDs, got {}",
            subject.run_ids().len()
        )));
    }
    Ok(())
}

fn require_scalar_reference(
    ordinal: usize,
    subject: &ComparisonSubject,
) -> Result<(), ComparisonCalibrationError> {
    if subject.implementation_id() != SCALAR_REFERENCE_ADAPTER_ID {
        return Err(invalid(format!(
            "roster slot {ordinal} reference subject must be {SCALAR_REFERENCE_ADAPTER_ID}"
        )));
    }
    Ok(())
}

fn validate_same_engine_slot(
    ordinal: usize,
    workload: &ComparisonWorkload,
    subject: &ComparisonSubject,
) -> Result<(), ComparisonCalibrationError> {
    require_roster_seed(ordinal, workload)?;
    require_roster_repetitions(ordinal, subject)?;
    require_scalar_reference(ordinal, subject)
}

fn validate_same_compute_path_slot(
    ordinal: usize,
    workload: &ComparisonWorkload,
    left: &ComparisonSubject,
    right: &ComparisonSubject,
) -> Result<(), ComparisonCalibrationError> {
    require_roster_seed(ordinal, workload)?;
    require_roster_repetitions(ordinal, left)?;
    require_roster_repetitions(ordinal, right)?;
    if left.implementation_id() != right.implementation_id() {
        return Err(invalid(format!(
            "roster slot {ordinal} same-compute-path cells must share an implementation ID"
        )));
    }
    require_scalar_reference(ordinal, left)?;
    require_scalar_reference(ordinal, right)
}

fn validate_clean_cross_slot(
    ordinal: usize,
    workload: &ComparisonWorkload,
    left: &ComparisonSubject,
    right: &ComparisonSubject,
) -> Result<(), ComparisonCalibrationError> {
    require_roster_seed(ordinal, workload)?;
    require_roster_repetitions(ordinal, left)?;
    require_roster_repetitions(ordinal, right)?;
    require_scalar_reference(ordinal, left)?;
    if right.implementation_id() != CANDLE_STOCK_ADAPTER_ID {
        return Err(invalid(format!(
            "roster slot {ordinal} candidate subject must be {CANDLE_STOCK_ADAPTER_ID}"
        )));
    }
    Ok(())
}

fn validate_exact_tie_slot(
    ordinal: usize,
    workload: &ComparisonWorkload,
    tied_token_ids: &[u32],
    winner_token_id: u32,
    evaluations: u32,
) -> Result<(), ComparisonCalibrationError> {
    if evaluations != 2 {
        return Err(invalid(format!(
            "roster slot {ordinal} exact-tie control must retain two evaluations"
        )));
    }
    let expected = expected_exact_tie(ordinal)
        .ok_or_else(|| invalid(format!("roster slot {ordinal} is not an exact-tie slot")))?;
    let values = workload.values().ok_or_else(|| {
        invalid(format!(
            "roster slot {ordinal} exact-tie control must be constructed"
        ))
    })?;
    if values.len() != expected.values.len()
        || values
            .iter()
            .zip(expected.values.iter())
            .any(|(actual, expected)| actual.bits() != expected.bits())
    {
        return Err(invalid(format!(
            "roster slot {ordinal} exact-tie vector does not match the preregistered bits"
        )));
    }
    if tied_token_ids != expected.tied_token_ids {
        return Err(invalid(format!(
            "roster slot {ordinal} exact-tie tied token IDs do not match the roster"
        )));
    }
    if winner_token_id != expected.winner_token_id {
        return Err(invalid(format!(
            "roster slot {ordinal} exact-tie winner does not match the roster"
        )));
    }
    Ok(())
}

fn validate_near_tie_slot(
    ordinal: usize,
    workload: &ComparisonWorkload,
    winner_token_id: u32,
    runner_up_token_id: u32,
    margin: ExactF64,
    evaluations: u32,
) -> Result<(), ComparisonCalibrationError> {
    if evaluations != 2 {
        return Err(invalid(format!(
            "roster slot {ordinal} near-tie control must retain two evaluations"
        )));
    }
    let expected = expected_near_tie(ordinal)
        .ok_or_else(|| invalid(format!("roster slot {ordinal} is not a near-tie slot")))?;
    let values = workload.values().ok_or_else(|| {
        invalid(format!(
            "roster slot {ordinal} near-tie control must be constructed"
        ))
    })?;
    if values.len() != expected.values.len()
        || values
            .iter()
            .zip(expected.values.iter())
            .any(|(actual, expected)| actual.bits() != expected.bits())
    {
        return Err(invalid(format!(
            "roster slot {ordinal} near-tie vector does not match the preregistered bits"
        )));
    }
    if winner_token_id != expected.winner_token_id
        || runner_up_token_id != expected.runner_up_token_id
    {
        return Err(invalid(format!(
            "roster slot {ordinal} near-tie winner/runner-up does not match the roster"
        )));
    }
    if margin != expected.margin {
        return Err(invalid(format!(
            "roster slot {ordinal} near-tie margin does not match the preregistered bits"
        )));
    }
    Ok(())
}

/// The preregistered exact bits for one exact-tie slot.
struct ExpectedExactTie {
    values: Vec<ExactF64>,
    tied_token_ids: Vec<u32>,
    winner_token_id: u32,
}

/// The preregistered exact bits for one near-tie slot.
struct ExpectedNearTie {
    values: Vec<ExactF64>,
    winner_token_id: u32,
    runner_up_token_id: u32,
    margin: ExactF64,
}

fn f64_bits(value: f64) -> ExactF64 {
    // Construction is infallible for finite literal inputs.
    ExactF64::from_f64(value).expect("finite literal")
}

fn expected_exact_tie(ordinal: usize) -> Option<ExpectedExactTie> {
    let slot = ordinal.checked_sub(SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS)?;
    match slot {
        0 => Some(ExpectedExactTie {
            values: vec![f64_bits(1.0), f64_bits(1.0), f64_bits(1.0)],
            tied_token_ids: vec![0, 1, 2],
            winner_token_id: 0,
        }),
        1 => Some(ExpectedExactTie {
            values: vec![f64_bits(2.0), f64_bits(0.0), f64_bits(2.0), f64_bits(1.0)],
            tied_token_ids: vec![0, 2],
            winner_token_id: 0,
        }),
        2 => Some(ExpectedExactTie {
            values: vec![f64_bits(0.0), f64_bits(-0.0), f64_bits(-1.0)],
            tied_token_ids: vec![0, 1],
            winner_token_id: 0,
        }),
        _ => None,
    }
}

fn expected_near_tie(ordinal: usize) -> Option<ExpectedNearTie> {
    let slot =
        ordinal.checked_sub(SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS + EXACT_TIE_SLOTS)?;
    // The 1-ULP-below, 4-ULP-below, and 256-ULP-below runner-up values for a
    // top value of 1.0, then the same three gaps after swapping token IDs 0/1.
    let one = f64_bits(1.0);
    let one_below_1 = f64_bits(f64::from_bits(one.bits() - 1));
    let one_below_4 = f64_bits(f64::from_bits(one.bits() - 4));
    let one_below_256 = f64_bits(f64::from_bits(one.bits() - 256));
    let zero = f64_bits(0.0);
    let margin_of =
        |runner: ExactF64| ExactF64::from_f64(1.0 - runner.value()).expect("finite margin");
    match slot {
        0 => Some(ExpectedNearTie {
            values: vec![one, one_below_1, zero],
            winner_token_id: 0,
            runner_up_token_id: 1,
            margin: margin_of(one_below_1),
        }),
        1 => Some(ExpectedNearTie {
            values: vec![one, one_below_4, zero],
            winner_token_id: 0,
            runner_up_token_id: 1,
            margin: margin_of(one_below_4),
        }),
        2 => Some(ExpectedNearTie {
            values: vec![one, one_below_256, zero],
            winner_token_id: 0,
            runner_up_token_id: 1,
            margin: margin_of(one_below_256),
        }),
        3 => Some(ExpectedNearTie {
            values: vec![one_below_1, one, zero],
            winner_token_id: 1,
            runner_up_token_id: 0,
            margin: margin_of(one_below_1),
        }),
        4 => Some(ExpectedNearTie {
            values: vec![one_below_4, one, zero],
            winner_token_id: 1,
            runner_up_token_id: 0,
            margin: margin_of(one_below_4),
        }),
        5 => Some(ExpectedNearTie {
            values: vec![one_below_256, one, zero],
            winner_token_id: 1,
            runner_up_token_id: 0,
            margin: margin_of(one_below_256),
        }),
        _ => None,
    }
}

/// One preregistered v0 calibration slot's construction descriptor.
///
/// This is the single source of slot order and construction constants for the
/// v0 collector. It carries exactly what the collector needs to resolve
/// prerequisites, build or exclude the slot, and feed WP-02 derivation; it
/// never carries a derived metric, relation, or verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationRosterV0Slot {
    ordinal: u64,
    arm: IntendedArm,
    kind: CalibrationRosterV0SlotKind,
}

/// The construction kind of one roster slot.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibrationRosterV0SlotKind {
    /// An empirical same-engine subject: a seeded workload run `ROSTER_REPETITIONS`
    /// times under one adapter identity.
    SameEngine {
        /// The full-range generation seed.
        seed: u64,
        /// The reviewed adapter identity.
        adapter_id: &'static str,
    },
    /// An empirical same-compute-path pair: one seeded workload, two subjects
    /// sharing the implementation identity, each run `ROSTER_REPETITIONS` times.
    SameComputePath {
        /// The full-range generation seed.
        seed: u64,
        /// The shared reviewed adapter identity.
        adapter_id: &'static str,
    },
    /// A constructed exact-tie control: the exact vector, tied token IDs, and
    /// deterministic lowest-ID winner. Run locally twice; never excludable.
    ExactTie {
        /// The exact finite binary64 control vector.
        values: Vec<ExactF64>,
        /// Every maximum token ID in ascending order.
        tied_token_ids: Vec<u32>,
        /// The deterministic lowest-ID winner.
        winner_token_id: u32,
    },
    /// A constructed near-tie control: the exact vector, winner, runner-up,
    /// and exact binary64 margin. Run locally twice; never excludable.
    NearTie {
        /// The exact finite binary64 control vector.
        values: Vec<ExactF64>,
        /// The deterministic lowest-ID winner.
        winner_token_id: u32,
        /// The deterministic runner-up token ID.
        runner_up_token_id: u32,
        /// The exact binary64 top-minus-runner-up margin.
        margin: ExactF64,
    },
    /// A clean cross-implementation pair: a seeded workload, a reference
    /// subject and a Candle candidate subject, each run `ROSTER_REPETITIONS`
    /// times.
    CleanCross {
        /// The full-range generation seed.
        seed: u64,
        /// The reviewed reference adapter identity.
        reference_adapter_id: &'static str,
        /// The reviewed candidate adapter identity.
        candidate_adapter_id: &'static str,
    },
}

impl CalibrationRosterV0Slot {
    /// Returns the slot ordinal (0-based, fixed by the roster).
    #[must_use]
    pub const fn ordinal(&self) -> u64 {
        self.ordinal
    }

    /// Returns the intended arm for this slot.
    #[must_use]
    pub const fn arm(&self) -> IntendedArm {
        self.arm
    }

    /// Returns the construction kind for this slot.
    #[must_use]
    pub fn kind(&self) -> &CalibrationRosterV0SlotKind {
        &self.kind
    }
}

/// The fixed, preregistered v0 calibration roster: the single source of slot
/// order and construction constants.
///
/// Iterate [`Self::slots`] to build or exclude each of the 38 slots. The
/// collector never invents a seed, vector, repetition count, adapter identity,
/// or ordinal; every value comes from here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalibrationRosterV0;

impl CalibrationRosterV0 {
    /// Returns the 38 slots in fixed roster order.
    ///
    /// # Panics
    ///
    /// Panics if the internal roster table is inconsistent with
    /// [`PREREGISTERED_ROSTER_V0_SLOTS`]; this is a static invariant of the
    /// crate, never a runtime input.
    #[must_use]
    pub fn slots() -> Vec<CalibrationRosterV0Slot> {
        let mut slots = Vec::with_capacity(PREREGISTERED_ROSTER_V0_SLOTS);
        for (ordinal, &seed) in SAME_ENGINE_SEEDS.iter().enumerate() {
            slots.push(CalibrationRosterV0Slot {
                ordinal: ordinal as u64,
                arm: IntendedArm::SameEngineRepetition,
                kind: CalibrationRosterV0SlotKind::SameEngine {
                    seed,
                    adapter_id: SCALAR_REFERENCE_ADAPTER_ID,
                },
            });
        }
        for (slot, &seed) in SAME_ENGINE_SEEDS.iter().enumerate() {
            let ordinal = SAME_ENGINE_SLOTS + slot;
            slots.push(CalibrationRosterV0Slot {
                ordinal: ordinal as u64,
                arm: IntendedArm::SameComputePathControl,
                kind: CalibrationRosterV0SlotKind::SameComputePath {
                    seed,
                    adapter_id: SCALAR_REFERENCE_ADAPTER_ID,
                },
            });
        }
        for ordinal in SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS
            ..SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS + EXACT_TIE_SLOTS
        {
            let expected = expected_exact_tie(ordinal).expect("roster exact-tie slot");
            slots.push(CalibrationRosterV0Slot {
                ordinal: ordinal as u64,
                arm: IntendedArm::ExactTieControl,
                kind: CalibrationRosterV0SlotKind::ExactTie {
                    values: expected.values,
                    tied_token_ids: expected.tied_token_ids,
                    winner_token_id: expected.winner_token_id,
                },
            });
        }
        for ordinal in SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS + EXACT_TIE_SLOTS
            ..SAME_ENGINE_SLOTS + SAME_COMPUTE_PATH_SLOTS + EXACT_TIE_SLOTS + NEAR_TIE_SLOTS
        {
            let expected = expected_near_tie(ordinal).expect("roster near-tie slot");
            slots.push(CalibrationRosterV0Slot {
                ordinal: ordinal as u64,
                arm: IntendedArm::ConstructedNearTieControl,
                kind: CalibrationRosterV0SlotKind::NearTie {
                    values: expected.values,
                    winner_token_id: expected.winner_token_id,
                    runner_up_token_id: expected.runner_up_token_id,
                    margin: expected.margin,
                },
            });
        }
        for (slot, &seed) in CLEAN_CROSS_SEEDS.iter().enumerate() {
            let ordinal = SAME_ENGINE_SLOTS
                + SAME_COMPUTE_PATH_SLOTS
                + EXACT_TIE_SLOTS
                + NEAR_TIE_SLOTS
                + slot;
            slots.push(CalibrationRosterV0Slot {
                ordinal: ordinal as u64,
                arm: IntendedArm::CleanCrossImplementationControl,
                kind: CalibrationRosterV0SlotKind::CleanCross {
                    seed,
                    reference_adapter_id: SCALAR_REFERENCE_ADAPTER_ID,
                    candidate_adapter_id: CANDLE_STOCK_ADAPTER_ID,
                },
            });
        }
        assert_eq!(slots.len(), PREREGISTERED_ROSTER_V0_SLOTS);
        slots
    }
}
