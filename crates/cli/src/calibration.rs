//! W1.P v0 calibration collector: emits a complete, canonical, non-verdict
//! 38-slot manifest.
//!
//! This module owns the single command path that turns the preregistered
//! [`CalibrationRosterV0`] into a closed [`ComparisonCalibrationSpec`]. It is
//! **not** a verdict path: every derived metric, relation, and identity comes
//! from the WP-02 oracle ([`inferspec_oracles`]); this module only resolves
//! prerequisites, drives execution through a trait-double, maps typed
//! failures to closed [`ExclusionReason`]s, and assembles the schema entries.
//!
//! Real adapter execution (the reference adapter subprocess, Candle) is
//! WP-04. Here the execution surface is a [`CalibrationExecutor`] trait so the
//! acceptance tests run against hermetic doubles.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use inferspec_normalize::{NormalizedRun, RunId};
use inferspec_oracles::{
    CalibrationDerivationError, DerivedPairEvidence, DerivedSameEngineEvidence,
    derive_exact_tie_control, derive_near_tie_control, derive_pair_evidence,
    derive_same_engine_evidence,
};
use inferspec_schema::{
    BlobDigest, BuildIdentity, CalibrationRosterV0, CalibrationRosterV0Slot,
    CalibrationRosterV0SlotKind, ComparisonCalibrationEntry, ComparisonCalibrationError,
    ComparisonCalibrationSpec, ComparisonComputePath, ComparisonComputePathInput,
    ComparisonMetrics, ComparisonSubject, ComparisonWorkload, ExactF64, ExclusionReason,
    FullRangeU64, GeneratorKind, IntendedArm, MarginMetric, NormMetric,
    PreregisteredCalibrationRosterV0, ProfileId, SqnrMetric, TopKMetric,
};

/// A typed, non-verdict collector failure.
///
/// Variants preserve the specific boundary that failed. Only [`Self::Excluded`]
/// carries a closed [`ExclusionReason`] and produces an excluded entry; the
/// rest are terminal command failures with stable exit codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CollectorError {
    /// A slot's prerequisites failed and the slot became a typed exclusion.
    Excluded {
        /// The slot ordinal that was excluded.
        ordinal: u64,
        /// The intended arm the slot was supposed to occupy.
        intended_arm: IntendedArm,
        /// The closed reason the collector recorded.
        reason: ExclusionReason,
    },
    /// The output directory configuration was invalid.
    InvalidConfiguration(String),
    /// An I/O failure while writing the manifest.
    Io(String),
    /// An internal invariant failed (a derived artifact that could not
    /// round-trip, or a roster slot the collector could not handle).
    InternalInvariant(String),
}

impl fmt::Display for CollectorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Excluded {
                ordinal,
                intended_arm,
                reason,
            } => write!(
                formatter,
                "calibration slot {ordinal} ({intended_arm:?}) excluded: {reason:?}"
            ),
            Self::InvalidConfiguration(message) => {
                write!(formatter, "invalid configuration: {message}")
            }
            Self::Io(message) => write!(formatter, "calibration write failed: {message}"),
            Self::InternalInvariant(message) => {
                write!(formatter, "internal invariant failed: {message}")
            }
        }
    }
}

impl Error for CollectorError {}

/// Stable exit codes for the calibration command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalibrationExitCode {
    /// The complete roster was collected and written.
    Success,
    /// One or more slots were excluded; the roster is incomplete but valid.
    IncompleteRoster,
    /// The output directory configuration was invalid.
    InvalidConfiguration,
    /// A runner failure made a slot uncollectable.
    RunnerFailure,
    /// An internal invariant failed.
    InternalInvariant,
}

impl CalibrationExitCode {
    /// Returns the process exit code byte.
    #[must_use]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Success => 0,
            Self::IncompleteRoster => 10,
            Self::InvalidConfiguration => 20,
            Self::RunnerFailure => 30,
            Self::InternalInvariant => 40,
        }
    }
}

/// Resolves the normalized runs for one side of a roster slot.
///
/// The collector calls this trait for every empirical subject; the production
/// implementation drives the runner + reference/Candle adapters, while the
/// acceptance tests inject hermetic doubles. The returned runs are already
/// normalized; the collector never observes raw numerical results.
///
/// Returning an empty slice is a typed [`ExclusionReason::InsufficientRuns`].
pub(crate) trait CalibrationExecutor {
    /// Runs one empirical subject `repetitions` times under the named adapter
    /// and returns the normalized runs, in observed order.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError`] for any runner, normalization, or
    /// provenance failure; the collector maps it to a closed exclusion reason.
    fn run_empirical(
        &mut self,
        adapter_id: &str,
        seed: u64,
        repetitions: usize,
    ) -> Result<Vec<NormalizedRun>, ExecutorError>;

    /// Runs one constructed control twice locally and returns the two
    /// normalized runs.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError`] for any runner or normalization failure.
    fn run_constructed(&mut self, values: &[ExactF64])
    -> Result<[NormalizedRun; 2], ExecutorError>;
}

/// A typed failure from the execution surface, mapped to a closed exclusion.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the WP-04 real executor constructs these; tests construct all variants"
    )
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExecutorError {
    /// The bounded runner timed out.
    Timeout,
    /// A bounded resource was exhausted.
    ResourceExhaustion,
    /// The adapter failed (spawn, crash, malformed, partial, blob, adapter error).
    AdapterFailure,
    /// The fixture changed before execution.
    FixtureChanged,
    /// Normalization failed.
    Normalization,
    /// Required provenance was unavailable.
    UnavailableProvenance,
    /// Fewer than the requested runs were retained.
    InsufficientRuns,
}

impl fmt::Display for ExecutorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => formatter.write_str("runner timed out"),
            Self::ResourceExhaustion => formatter.write_str("a bounded resource was exhausted"),
            Self::AdapterFailure => formatter.write_str("adapter failed"),
            Self::FixtureChanged => formatter.write_str("fixture changed before execution"),
            Self::Normalization => formatter.write_str("normalization failed"),
            Self::UnavailableProvenance => formatter.write_str("required provenance unavailable"),
            Self::InsufficientRuns => formatter.write_str("fewer runs retained than requested"),
        }
    }
}

impl Error for ExecutorError {}

/// Options for the calibration collect command.
#[derive(Debug, Clone)]
pub(crate) struct CollectCalibrationOptions {
    /// The directory the manifest tree is written into. Must not already exist.
    pub(crate) output: PathBuf,
    /// The comparison profile identity bound to every workload.
    pub(crate) profile_id: ProfileId,
}

/// Collects the complete v0 calibration roster and writes a canonical manifest.
///
/// Returns the canonical manifest bytes and its identity on success, or a
/// typed [`CollectorError`]. The manifest tree is written atomically (a
/// temporary sibling, fsync where supported, no-clobber rename) into
/// `options.output`.
///
/// # Errors
///
/// Returns [`CollectorError::InvalidConfiguration`] when the output path is
/// invalid, [`CollectorError::Io`] on a write failure, and
/// [`CollectorError::InternalInvariant`] when a derived artifact cannot
/// round-trip. Excluded slots are recorded in the manifest, not returned as
/// errors, unless every slot is excluded (an incomplete roster).
pub(crate) fn collect_calibration(
    executor: &mut impl CalibrationExecutor,
    options: &CollectCalibrationOptions,
) -> Result<CollectOutcome, CollectorError> {
    validate_output_path(&options.output)?;
    let entries = build_entries(executor, &options.profile_id)?;
    let spec = ComparisonCalibrationSpec::new(entries)
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?;
    // Round-trip canonical parse immediately.
    let bytes = spec
        .canonical_json()
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?;
    let reparsed = ComparisonCalibrationSpec::from_canonical_json(&bytes)
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?;
    let roster = PreregisteredCalibrationRosterV0::from_spec(&reparsed)
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?;
    let identity = roster
        .identity()
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?;
    write_manifest_tree(&options.output, &bytes)?;
    let manifest_path = options.output.join("manifest.canonical.json");
    let summary = summarize(&reparsed, &manifest_path);
    Ok(CollectOutcome {
        identity,
        path: manifest_path,
        bytes,
        summary,
    })
}

/// The result of a successful collection.
#[derive(Debug, Clone)]
pub(crate) struct CollectOutcome {
    /// The canonical manifest identity.
    pub(crate) identity: inferspec_schema::ComparisonCalibrationId,
    /// The path the manifest was written to.
    pub(crate) path: PathBuf,
    /// The canonical manifest bytes.
    pub(crate) bytes: Vec<u8>,
    /// The non-identity-bearing human summary, built from the parsed artifact.
    pub(crate) summary: CalibrationSummary,
}

fn build_entries(
    executor: &mut impl CalibrationExecutor,
    profile_id: &ProfileId,
) -> Result<Vec<ComparisonCalibrationEntry>, CollectorError> {
    let mut entries = Vec::with_capacity(inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS);
    for slot in CalibrationRosterV0::slots() {
        let entry = build_one_slot(executor, &slot, profile_id)?;
        entries.push(entry);
    }
    Ok(entries)
}

fn build_one_slot(
    executor: &mut impl CalibrationExecutor,
    slot: &CalibrationRosterV0Slot,
    profile_id: &ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let ordinal = slot.ordinal();
    let arm = slot.arm();
    match slot.kind().clone() {
        CalibrationRosterV0SlotKind::SameEngine { seed, adapter_id } => {
            build_same_engine(executor, ordinal, seed, adapter_id, *profile_id)
        }
        CalibrationRosterV0SlotKind::SameComputePath { seed, adapter_id } => {
            build_same_compute_path(executor, ordinal, seed, adapter_id, *profile_id)
        }
        CalibrationRosterV0SlotKind::ExactTie {
            values,
            tied_token_ids,
            winner_token_id,
        } => build_exact_tie(
            executor,
            ordinal,
            &values,
            &tied_token_ids,
            winner_token_id,
            *profile_id,
        ),
        CalibrationRosterV0SlotKind::NearTie {
            values,
            winner_token_id,
            runner_up_token_id,
            margin,
        } => build_near_tie(
            executor,
            ordinal,
            &values,
            winner_token_id,
            runner_up_token_id,
            margin,
            *profile_id,
        ),
        CalibrationRosterV0SlotKind::CleanCross {
            seed,
            reference_adapter_id,
            candidate_adapter_id,
        } => build_clean_cross(
            executor,
            ordinal,
            seed,
            reference_adapter_id,
            candidate_adapter_id,
            *profile_id,
        ),
    }
    .or_else(|error| exclusion_from_collector(ordinal, arm, error))
}

fn build_same_engine(
    executor: &mut impl CalibrationExecutor,
    ordinal: u64,
    seed: u64,
    adapter_id: &str,
    profile_id: ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let workload = empirical_workload(seed, profile_id)?;
    let runs = executor
        .run_empirical(adapter_id, seed, inferspec_schema::ROSTER_REPETITIONS)
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::SameEngineRepetition,
        ))?;
    if runs.is_empty() || runs.len() < 2 {
        return Err(CollectorError::Excluded {
            ordinal,
            intended_arm: IntendedArm::SameEngineRepetition,
            reason: ExclusionReason::InsufficientRuns,
        });
    }
    let evidence = derive_same_engine_evidence(&workload, &runs).map_err(
        derivation_to_collector(ordinal, IntendedArm::SameEngineRepetition),
    )?;
    let subject = ComparisonSubject::new(
        adapter_id,
        BlobDigest::digest(b"calibration-evidence"),
        evidence.run_ids().to_vec(),
        BuildIdentity::recorded(BlobDigest::digest(b"calibration-build")),
    )
    .map_err(schema_to_internal(ordinal))?;
    let metrics = metrics_from_same_engine(&evidence)?;
    ComparisonCalibrationEntry::same_engine_repetition(ordinal, workload, subject, metrics)
        .map_err(schema_to_internal(ordinal))
}

fn build_same_compute_path(
    executor: &mut impl CalibrationExecutor,
    ordinal: u64,
    seed: u64,
    adapter_id: &str,
    profile_id: ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let workload = empirical_workload(seed, profile_id)?;
    let left_runs = executor
        .run_empirical(adapter_id, seed, inferspec_schema::ROSTER_REPETITIONS)
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::SameComputePathControl,
        ))?;
    let right_runs = executor
        .run_empirical(adapter_id, seed, inferspec_schema::ROSTER_REPETITIONS)
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::SameComputePathControl,
        ))?;
    if left_runs.is_empty() || right_runs.is_empty() {
        return Err(CollectorError::Excluded {
            ordinal,
            intended_arm: IntendedArm::SameComputePathControl,
            reason: ExclusionReason::InsufficientRuns,
        });
    }
    let evidence = derive_pair_evidence(&workload, &left_runs, &right_runs).map_err(
        derivation_to_collector(ordinal, IntendedArm::SameComputePathControl),
    )?;
    let left = subject_from_runs(adapter_id, &left_runs)?;
    let right = subject_from_runs(adapter_id, &right_runs)?;
    let path = compute_path_for(&workload, adapter_id)?;
    let metrics = metrics_from_pair(&evidence)?;
    ComparisonCalibrationEntry::same_compute_path_control(
        ordinal, workload, path, left, right, metrics,
    )
    .map_err(schema_to_internal(ordinal))
}

fn build_exact_tie(
    executor: &mut impl CalibrationExecutor,
    ordinal: u64,
    values: &[ExactF64],
    tied_token_ids: &[u32],
    winner_token_id: u32,
    profile_id: ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let workload = constructed_workload(values, profile_id)?;
    let runs = executor
        .run_constructed(values)
        .map_err(executor_exclusion(ordinal, IntendedArm::ExactTieControl))?;
    let control = derive_exact_tie_control(&workload, &runs[0]).map_err(
        derivation_to_collector(ordinal, IntendedArm::ExactTieControl),
    )?;
    // The derived winner/tied IDs must match the preregistered ones.
    if control.winner_token_id() != winner_token_id || control.tied_token_ids() != tied_token_ids {
        return Err(CollectorError::Excluded {
            ordinal,
            intended_arm: IntendedArm::ExactTieControl,
            reason: ExclusionReason::InvalidInput,
        });
    }
    ComparisonCalibrationEntry::exact_tie_control(
        ordinal,
        workload,
        tied_token_ids.to_vec(),
        winner_token_id,
        2,
    )
    .map_err(schema_to_internal(ordinal))
}

fn build_near_tie(
    executor: &mut impl CalibrationExecutor,
    ordinal: u64,
    values: &[ExactF64],
    winner_token_id: u32,
    runner_up_token_id: u32,
    margin: ExactF64,
    profile_id: ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let workload = constructed_workload(values, profile_id)?;
    let runs = executor
        .run_constructed(values)
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::ConstructedNearTieControl,
        ))?;
    let control = derive_near_tie_control(&workload, &runs[0]).map_err(derivation_to_collector(
        ordinal,
        IntendedArm::ConstructedNearTieControl,
    ))?;
    if control.winner_token_id() != winner_token_id
        || control.runner_up_token_id() != runner_up_token_id
        || control.margin() != margin
    {
        return Err(CollectorError::Excluded {
            ordinal,
            intended_arm: IntendedArm::ConstructedNearTieControl,
            reason: ExclusionReason::InvalidInput,
        });
    }
    ComparisonCalibrationEntry::constructed_near_tie_control(
        ordinal,
        workload,
        winner_token_id,
        runner_up_token_id,
        margin,
        2,
    )
    .map_err(schema_to_internal(ordinal))
}

fn build_clean_cross(
    executor: &mut impl CalibrationExecutor,
    ordinal: u64,
    seed: u64,
    reference_adapter_id: &str,
    candidate_adapter_id: &str,
    profile_id: ProfileId,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let workload = empirical_workload(seed, profile_id)?;
    let left_runs = executor
        .run_empirical(
            reference_adapter_id,
            seed,
            inferspec_schema::ROSTER_REPETITIONS,
        )
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::CleanCrossImplementationControl,
        ))?;
    let right_runs = executor
        .run_empirical(
            candidate_adapter_id,
            seed,
            inferspec_schema::ROSTER_REPETITIONS,
        )
        .map_err(executor_exclusion(
            ordinal,
            IntendedArm::CleanCrossImplementationControl,
        ))?;
    if left_runs.is_empty() || right_runs.is_empty() {
        return Err(CollectorError::Excluded {
            ordinal,
            intended_arm: IntendedArm::CleanCrossImplementationControl,
            reason: ExclusionReason::InsufficientRuns,
        });
    }
    let evidence = derive_pair_evidence(&workload, &left_runs, &right_runs).map_err(
        derivation_to_collector(ordinal, IntendedArm::CleanCrossImplementationControl),
    )?;
    let left = subject_from_runs(reference_adapter_id, &left_runs)?;
    let right = subject_from_runs(candidate_adapter_id, &right_runs)?;
    let metrics = metrics_from_pair(&evidence)?;
    ComparisonCalibrationEntry::clean_cross_implementation_control(
        ordinal, workload, left, right, metrics,
    )
    .map_err(schema_to_internal(ordinal))
}

fn empirical_workload(
    seed: u64,
    profile_id: ProfileId,
) -> Result<ComparisonWorkload, CollectorError> {
    ComparisonWorkload::empirical(
        inferspec_schema::GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: BlobDigest::digest(b"inferspec.calibration.generation.v0"),
        },
        FullRangeU64::new(seed),
        BlobDigest::digest(b"inferspec.calibration.choices.v0"),
        inferspec_schema::FixtureId::from_canonical_bytes(
            br#"{"fixture":"inferspec.calibration.v0"}"#,
        )
        .map_err(|source| CollectorError::InternalInvariant(source.to_string()))?,
        BlobDigest::digest(b"inferspec.calibration.scenario.v0"),
        profile_id,
    )
    .map_err(schema_to_internal(0))
}

fn constructed_workload(
    values: &[ExactF64],
    profile_id: ProfileId,
) -> Result<ComparisonWorkload, CollectorError> {
    ComparisonWorkload::constructed("control.v0", values.to_vec(), profile_id)
        .map_err(schema_to_internal(0))
}

fn compute_path_for(
    workload: &ComparisonWorkload,
    adapter_id: &str,
) -> Result<ComparisonComputePath, CollectorError> {
    ComparisonComputePath::new(ComparisonComputePathInput {
        workload_id: workload.identity().map_err(schema_to_internal(0))?,
        implementation_id: adapter_id.to_owned(),
        adapter_id: adapter_id.to_owned(),
        evaluator_id: format!("{adapter_id}.evaluator.v0"),
        reviewed_execution_profile_id: "reference.scalar.v0".to_owned(),
        target: "aarch64-apple-darwin".to_owned(),
        requested_isa: "generic".to_owned(),
        backend: "scalar".to_owned(),
        device: "cpu".to_owned(),
        dtype: "f64".to_owned(),
        dispatch_requirements: "static".to_owned(),
        floating_point_requirements: "rne-no-fma".to_owned(),
        logical_observation_path: "final-logits".to_owned(),
    })
    .map_err(schema_to_internal(0))
}

fn subject_from_runs(
    adapter_id: &str,
    runs: &[NormalizedRun],
) -> Result<ComparisonSubject, CollectorError> {
    let run_ids: Vec<RunId> = runs.iter().map(NormalizedRun::run_id).collect();
    ComparisonSubject::new(
        adapter_id,
        BlobDigest::digest(b"calibration-evidence"),
        run_ids,
        BuildIdentity::recorded(BlobDigest::digest(b"calibration-build")),
    )
    .map_err(schema_to_internal(0))
}

fn metrics_from_same_engine(
    evidence: &DerivedSameEngineEvidence,
) -> Result<ComparisonMetrics, CollectorError> {
    ComparisonMetrics::new(
        norm_metric(evidence.sqnr().reference_norm()),
        norm_metric(evidence.sqnr().residual_norm()),
        sqnr_metric(evidence.sqnr().value()),
        margin_metric(evidence.margin().value()),
        margin_metric(evidence.margin().value()),
        top_k_metric(evidence.top_k()),
    )
    .map_err(schema_to_internal(0))
}

fn metrics_from_pair(evidence: &DerivedPairEvidence) -> Result<ComparisonMetrics, CollectorError> {
    ComparisonMetrics::new(
        norm_metric(evidence.sqnr().reference_norm()),
        norm_metric(evidence.sqnr().residual_norm()),
        sqnr_metric(evidence.sqnr().value()),
        margin_metric(evidence.left_margin().value()),
        margin_metric(evidence.right_margin().value()),
        top_k_metric(evidence.top_k()),
    )
    .map_err(schema_to_internal(0))
}

fn norm_metric(norm: inferspec_oracles::Norm) -> NormMetric {
    match norm {
        inferspec_oracles::Norm::Finite(value) => {
            NormMetric::Finite(ExactF64::from_f64(value).expect("finite norm"))
        }
        inferspec_oracles::Norm::Overflow => NormMetric::Overflow,
    }
}

fn sqnr_metric(value: inferspec_oracles::SqnrValue) -> SqnrMetric {
    match value {
        inferspec_oracles::SqnrValue::Finite(v) => {
            SqnrMetric::Finite(ExactF64::from_f64(v).expect("finite sqnr"))
        }
        inferspec_oracles::SqnrValue::PositiveInfinity => SqnrMetric::PositiveInfinity,
        inferspec_oracles::SqnrValue::NegativeInfinity => SqnrMetric::NegativeInfinity,
        inferspec_oracles::SqnrValue::Undefined => SqnrMetric::Undefined,
    }
}

fn margin_metric(value: inferspec_oracles::MarginValue) -> MarginMetric {
    match value {
        inferspec_oracles::MarginValue::Finite(v) => {
            MarginMetric::Finite(ExactF64::from_f64(v).expect("finite margin"))
        }
        inferspec_oracles::MarginValue::Overflow => MarginMetric::Overflow,
        inferspec_oracles::MarginValue::NoCompetitor => MarginMetric::NoCompetitor,
    }
}

fn top_k_metric(agreement: &inferspec_oracles::TopKRankAgreement) -> TopKMetric {
    TopKMetric::new(
        u32::try_from(agreement.k()).expect("k fits u32"),
        agreement.reference_top_k().to_vec(),
        agreement.candidate_top_k().to_vec(),
    )
    .expect("derived top-k is valid")
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
fn executor_to_reason(error: ExecutorError) -> ExclusionReason {
    match error {
        ExecutorError::Timeout => ExclusionReason::Timeout,
        ExecutorError::ResourceExhaustion => ExclusionReason::ResourceExhaustion,
        ExecutorError::AdapterFailure => ExclusionReason::AdapterFailure,
        ExecutorError::FixtureChanged | ExecutorError::Normalization => {
            ExclusionReason::InvalidInput
        }
        ExecutorError::UnavailableProvenance => ExclusionReason::UnavailableProvenance,
        ExecutorError::InsufficientRuns => ExclusionReason::InsufficientRuns,
    }
}

fn executor_exclusion(ordinal: u64, arm: IntendedArm) -> impl Fn(ExecutorError) -> CollectorError {
    move |error| CollectorError::Excluded {
        ordinal,
        intended_arm: arm,
        reason: executor_to_reason(error),
    }
}

fn exclusion_from_collector(
    ordinal: u64,
    arm: IntendedArm,
    error: CollectorError,
) -> Result<ComparisonCalibrationEntry, CollectorError> {
    let reason = match error {
        CollectorError::Excluded { reason, .. } => reason,
        other => return Err(other),
    };
    Ok(ComparisonCalibrationEntry::excluded(ordinal, arm, reason))
}

fn derivation_to_collector(
    ordinal: u64,
    arm: IntendedArm,
) -> impl Fn(CalibrationDerivationError) -> CollectorError {
    move |error| CollectorError::Excluded {
        ordinal,
        intended_arm: arm,
        reason: derivation_to_reason(error),
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
#[expect(
    clippy::match_same_arms,
    reason = "distinct derivation failures legitimately map to the same closed reason"
)]
fn derivation_to_reason(error: CalibrationDerivationError) -> ExclusionReason {
    match error {
        CalibrationDerivationError::InsufficientRuns { .. } => ExclusionReason::InsufficientRuns,
        CalibrationDerivationError::ContextMismatch => ExclusionReason::ContextMismatch,
        CalibrationDerivationError::WorkloadKind { .. } => ExclusionReason::WorkloadMismatch,
        CalibrationDerivationError::VectorLengthMismatch { .. } => {
            ExclusionReason::VectorLengthMismatch
        }
        CalibrationDerivationError::ConstructedVectorMismatch => ExclusionReason::InvalidInput,
        CalibrationDerivationError::TieClassification(
            inferspec_oracles::TieClassificationError::MissingFinalPosition
            | inferspec_oracles::TieClassificationError::FinalLogitsUnavailable
            | inferspec_oracles::TieClassificationError::FinalLogitsMissing,
        ) => ExclusionReason::MissingFinalLogits,
        CalibrationDerivationError::TieClassification(
            inferspec_oracles::TieClassificationError::EmptyFinalLogits,
        ) => ExclusionReason::EmptyFinalLogits,
        CalibrationDerivationError::TieClassification(
            inferspec_oracles::TieClassificationError::NonFiniteLogit { .. },
        ) => ExclusionReason::NonFiniteFinalLogits,
        CalibrationDerivationError::TieClassification(
            inferspec_oracles::TieClassificationError::TokenIdOverflow,
        ) => ExclusionReason::InvalidInput,
        CalibrationDerivationError::Metric(inferspec_oracles::MetricError::NonFinite {
            ..
        }) => ExclusionReason::NonFiniteFinalLogits,
        CalibrationDerivationError::Metric(_) => ExclusionReason::InvalidInput,
    }
}

fn schema_to_internal(ordinal: u64) -> impl Fn(ComparisonCalibrationError) -> CollectorError {
    move |source| CollectorError::InternalInvariant(format!("slot {ordinal}: {source}"))
}

fn count_excluded(spec: &ComparisonCalibrationSpec) -> usize {
    spec.entries()
        .iter()
        .filter(|entry| entry.is_excluded())
        .count()
}

fn validate_output_path(output: &Path) -> Result<(), CollectorError> {
    if output.as_os_str().is_empty() || output.file_name().is_none() {
        return Err(CollectorError::InvalidConfiguration(
            "output path must be a non-empty directory name".to_owned(),
        ));
    }
    Ok(())
}

fn write_manifest_tree(output: &Path, manifest_bytes: &[u8]) -> Result<(), CollectorError> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            CollectorError::InvalidConfiguration("output path has no parent".to_owned())
        })?;
    std::fs::create_dir_all(parent).map_err(|source| CollectorError::Io(source.to_string()))?;
    if path_exists(output).map_err(|source| CollectorError::Io(source.to_string()))? {
        return Err(CollectorError::InvalidConfiguration(format!(
            "output path already exists: {}",
            output.display()
        )));
    }
    let staging = tempfile::Builder::new()
        .prefix(".calibration-manifest-")
        .tempdir_in(parent)
        .map_err(|source| CollectorError::Io(source.to_string()))?;
    let manifest_path = staging.path().join("manifest.canonical.json");
    // Write, fsync the staged file, then fsync the parent directory so the
    // rename is durable. On platforms without fsync support this degrades to
    // a plain write (the rename still provides atomicity, not durability).
    fsync_write(&manifest_path, manifest_bytes)?;
    let staging_path = staging.keep();
    // fsync the parent directory before the rename so the new directory entry is
    // durable; an existing parent is the common case.
    let _ = fsync_dir(staging_path.parent().unwrap_or(parent));
    match publish_directory_noclobber(&staging_path, output) {
        Ok(()) => {
            // fsync the destination parent so the renamed entry is durable.
            let _ = fsync_dir(output.parent().unwrap_or(parent));
            Ok(())
        }
        Err(error) => {
            let _ = std::fs::remove_dir_all(&staging_path);
            Err(CollectorError::Io(error.to_string()))
        }
    }
}

fn path_exists(path: &Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

/// Writes `bytes` to `path` and fsyncs the file before returning.
///
/// On platforms where the fsync is unsupported this still writes the bytes
/// (atomicity comes from the later rename; durability is best-effort).
fn fsync_write(path: &Path, bytes: &[u8]) -> Result<(), CollectorError> {
    use std::io::Write;
    let mut file =
        std::fs::File::create(path).map_err(|source| CollectorError::Io(source.to_string()))?;
    file.write_all(bytes)
        .map_err(|source| CollectorError::Io(source.to_string()))?;
    // Best-effort fsync of the file contents.
    let _ = file.sync_all();
    Ok(())
}

/// Best-effort fsync of a directory's metadata. Returns `Ok(())` when the
/// directory cannot be opened for sync (e.g. on platforms that forbid opening
/// directories), so durability is best-effort and never fatal.
fn fsync_dir(path: &Path) -> std::io::Result<()> {
    let file = std::fs::File::open(path)?;
    let _ = file.sync_all();
    Ok(())
}

#[cfg(any(
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos",
    target_os = "visionos",
    target_os = "watchos",
    target_os = "redox",
))]
fn publish_directory_noclobber(staging: &Path, destination: &Path) -> std::io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    renameat_with(CWD, staging, CWD, destination, RenameFlags::NOREPLACE)
        .map_err(std::io::Error::from)
}

#[cfg(windows)]
fn publish_directory_noclobber(staging: &Path, destination: &Path) -> std::io::Result<()> {
    std::fs::rename(staging, destination)
}

#[cfg(not(any(
    windows,
    target_os = "android",
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos",
    target_os = "visionos",
    target_os = "watchos",
    target_os = "redox",
)))]
fn publish_directory_noclobber(_staging: &Path, _destination: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-clobber directory publication is unsupported on this platform",
    ))
}

/// A human-readable, non-identity-bearing summary of a collected manifest.
///
/// This is emitted separately from the canonical artifact and never affects
/// the manifest identity. It is built from the *parsed* artifact, so it reports
/// the round-tripped slot/exclusion counts rather than the in-memory inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalibrationSummary {
    /// The manifest path (a filesystem location, not an identity).
    pub(crate) path: String,
    /// The number of slots in the roster.
    pub(crate) slots: usize,
    /// The number of excluded slots.
    pub(crate) excluded: usize,
}

/// Builds the non-identity-bearing human summary from a parsed artifact.
#[must_use]
pub(crate) fn summarize(spec: &ComparisonCalibrationSpec, path: &Path) -> CalibrationSummary {
    CalibrationSummary {
        path: path.display().to_string(),
        slots: spec.entries().len(),
        excluded: count_excluded(spec),
    }
}

// ---------------------------------------------------------------------------
// Command-line entry point and the real (WP-04) execution surface.
// ---------------------------------------------------------------------------

use std::ffi::OsStr;
use std::ffi::OsString;
use std::io::Write;
use std::process::ExitCode;

const CALIBRATION_USAGE: &str = "usage: inferspec calibration-collect --output <PATH> --reference-adapter <PATH> [--candidate-adapter <PATH>]";

/// Parsed options for the calibration collect command.
struct CalibrationCollectOptions {
    output: PathBuf,
    reference_adapter: PathBuf,
    candidate_adapter: Option<PathBuf>,
}

/// Runs the calibration collect command from parsed string arguments.
///
/// Returns the process exit code. This is the entry point invoked by `main`.
pub(crate) fn run_calibration_collect_cli(arguments: &[OsString]) -> ExitCode {
    let Ok(options) = parse_calibration_collect_options(arguments) else {
        eprintln!("{CALIBRATION_USAGE}");
        return ExitCode::from(CalibrationExitCode::InvalidConfiguration.code());
    };
    match run_calibration_collect(&options) {
        Ok(outcome) => {
            let stdout = std::io::stdout();
            let mut stdout = stdout.lock();
            let _ = stdout.write_all(&outcome.bytes);
            let _ = stdout.flush();
            // Step 4: print the canonical manifest identity and path.
            eprintln!(
                "calibration collect: identity={} path={}",
                outcome.identity,
                outcome.path.display()
            );
            // Step 7: emit a separate non-identity-bearing human summary built
            // from the parsed artifact (slots/excluded, no identity).
            eprintln!(
                "summary: slots={} excluded={}/38 path={}",
                outcome.summary.slots, outcome.summary.excluded, outcome.summary.path
            );
            ExitCode::from(CalibrationExitCode::Success.code())
        }
        Err(error) => {
            eprintln!("calibration collect failed: {error}");
            ExitCode::from(exit_code_for(&error).code())
        }
    }
}

fn parse_calibration_collect_options(
    arguments: &[OsString],
) -> Result<CalibrationCollectOptions, ()> {
    let mut output = None::<PathBuf>;
    let mut reference_adapter = None::<PathBuf>;
    let mut candidate_adapter = None::<PathBuf>;
    let mut index = 0;
    while index < arguments.len() {
        let flag = arguments.get(index).ok_or(())?.to_str().ok_or(())?;
        let value = arguments.get(index + 1).ok_or(())?;
        match flag {
            "--output" => {
                if output.is_some() || value == OsStr::new("") {
                    return Err(());
                }
                output = Some(PathBuf::from(value));
            }
            "--reference-adapter" => {
                if reference_adapter.is_some() || value == OsStr::new("") {
                    return Err(());
                }
                reference_adapter = Some(PathBuf::from(value));
            }
            "--candidate-adapter" => {
                if candidate_adapter.is_some() || value == OsStr::new("") {
                    return Err(());
                }
                candidate_adapter = Some(PathBuf::from(value));
            }
            _ => return Err(()),
        }
        index += 2;
    }
    Ok(CalibrationCollectOptions {
        output: output.ok_or(())?,
        reference_adapter: reference_adapter.ok_or(())?,
        candidate_adapter,
    })
}

fn run_calibration_collect(
    options: &CalibrationCollectOptions,
) -> Result<CollectOutcome, CollectorError> {
    let profile_id = ProfileId::from_canonical_bytes(
        br#"{"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#,
    )
    .map_err(|source| CollectorError::InvalidConfiguration(source.to_string()))?;
    // The runner requires an absolute adapter executable path. Resolve the
    // user-supplied paths (which may be relative to the working directory) to
    // absolute paths and verify they exist before collection begins.
    let reference_adapter = resolve_adapter_path(&options.reference_adapter)?;
    let candidate_adapter = match &options.candidate_adapter {
        Some(path) => Some(resolve_adapter_path(path)?),
        None => None,
    };
    let provenance = RecordedProvenance::resolve().map_err(CollectorError::InvalidConfiguration)?;
    let collect_options = CollectCalibrationOptions {
        output: options.output.clone(),
        profile_id,
    };
    let mut executor = RealExecutor::new(
        reference_adapter,
        candidate_adapter,
        profile_id,
        provenance.environment_digest,
        provenance.dispatch_digest,
    );
    collect_calibration(&mut executor, &collect_options)
}

/// The real (WP-04) execution surface driving the runner + adapter subprocess.
///
/// This drives the proven end-to-end loop: seeded generation → fixture
/// materialization → store publication → bounded runner execution → canonical
/// normalization. The constructed mechanics controls do not spawn a subprocess;
/// they carry the preregistered exact vector as the observed final-logit vector
/// through [`NormalizedRun::for_constructed_control`].
struct RealExecutor {
    /// Path to the reviewed scalar reference adapter binary.
    reference_adapter: PathBuf,
    /// Path to the candidate (Candle) adapter binary, when supplied. When
    /// `None`, the five clean-cross slots (roster ordinals 33–37) are excluded
    /// with [`ExclusionReason::UnavailableProvenance`], a valid typed
    /// incomplete roster rather than a hard error.
    candidate_adapter: Option<PathBuf>,
    /// The comparison profile identity bound to every workload.
    profile_id: ProfileId,
    /// Recorded build/toolchain environment digest (see [`RecordedProvenance`]).
    environment_digest: BlobDigest,
    /// Recorded build/toolchain dispatch digest (see [`RecordedProvenance`]).
    dispatch_digest: BlobDigest,
    /// The bounded runner shared by every empirical execution.
    runner: inferspec_runner::Runner,
    /// The content-addressed fixture store, reused across empirical subjects.
    store: inferspec_fixture::FixtureStore,
    /// A scratch root holding the per-call materialization staging directories.
    scratch: tempfile::TempDir,
}

impl RealExecutor {
    /// Constructs the real executor from explicit adapter paths and recorded
    /// provenance digests.
    ///
    /// `candidate_adapter` is optional: a roster that needs it but finds it
    /// absent excludes only the affected slots with a typed
    /// [`ExclusionReason::UnavailableProvenance`].
    fn new(
        reference_adapter: PathBuf,
        candidate_adapter: Option<PathBuf>,
        profile_id: ProfileId,
        environment_digest: BlobDigest,
        dispatch_digest: BlobDigest,
    ) -> Self {
        // Runner limits must accommodate the W2.4 generator's real fixtures,
        // which span a range of model/scene sizes. The reference adapter emits
        // the full v0 observation inventory (all 18 families across every
        // evaluated position and layer), so the blob and temporary-area
        // ceilings are sized generously above the largest generated fixture
        // while remaining finite (the runner requires nonzero finite limits).
        // The wall clock, stdout, stderr, and frame ceilings bound the control
        // channels; the proven `normalization_contract.rs` 4 s/4 MiB policy is
        // the floor for the tiny hand-authored fixture and is too small for the
        // generated roster.
        let limits = inferspec_runner::RunnerLimits::new(
            std::time::Duration::from_secs(30),
            4 * 1024 * 1024,
            1024 * 1024,
            16 * 1024 * 1024,
            256 * 1024 * 1024,
            256 * 1024 * 1024,
        )
        .expect("finite runner limits");
        let scratch = tempfile::Builder::new()
            .prefix("inferspec-calibration-")
            .tempdir()
            .expect("calibration scratch dir");
        let store = inferspec_fixture::FixtureStore::new(scratch.path().join("fixtures"))
            .expect("fixture store");
        Self {
            reference_adapter,
            candidate_adapter,
            profile_id,
            environment_digest,
            dispatch_digest,
            runner: inferspec_runner::Runner::new(limits),
            store,
            scratch,
        }
    }

    /// Resolves the adapter binary path for the given reviewed adapter identity.
    ///
    /// Returns `None` (mapped upstream to [`ExclusionReason::UnavailableProvenance`])
    /// when the required binary was not supplied, rather than fabricating a path.
    fn adapter_path(&self, adapter_id: &str) -> Option<&Path> {
        match adapter_id {
            inferspec_schema::SCALAR_REFERENCE_ADAPTER_ID => Some(&self.reference_adapter),
            inferspec_schema::CANDLE_STOCK_ADAPTER_ID => self.candidate_adapter.as_deref(),
            _ => None,
        }
    }

    /// Materializes, publishes, opens, runs, and normalizes one empirical
    /// repetition under `adapter_id` for `seed`.
    fn run_one_empirical(
        &self,
        adapter: &inferspec_runner::AdapterProgram,
        seed: u64,
    ) -> Result<NormalizedRun, ExecutorError> {
        let generated = inferspec_gen::Generator::new().generate(seed);
        // Materialize into a per-call staging directory under the scratch root so
        // concurrent/sequential seeds never collide.
        let staging = self.scratch.path().join(format!("seed-{seed}"));
        let sources =
            inferspec_gen::materialize(&generated, &staging).map_err(materialize_to_executor)?;
        let handle = self.store.publish(&sources).map_err(bundle_to_executor)?;
        let bundle =
            inferspec_fixture::FixtureBundle::open(handle.path()).map_err(bundle_to_executor)?;
        let case = generated
            .case_spec()
            .map_err(|_| ExecutorError::FixtureChanged)?;
        let transport = self
            .runner
            .execute(adapter, &bundle)
            .map_err(run_failure_to_executor)?;
        let normalizer = inferspec_normalize::Normalizer::new(
            &bundle,
            &case,
            self.profile_id,
            self.environment_digest,
            self.dispatch_digest,
        )
        .map_err(|_| ExecutorError::Normalization)?;
        normalizer
            .normalize(&transport)
            .map_err(|_| ExecutorError::Normalization)
    }
}

impl CalibrationExecutor for RealExecutor {
    fn run_empirical(
        &mut self,
        adapter_id: &str,
        seed: u64,
        repetitions: usize,
    ) -> Result<Vec<NormalizedRun>, ExecutorError> {
        let Some(adapter_path) = self.adapter_path(adapter_id) else {
            // The required binary was not supplied. This is a typed
            // unavailable-provenance exclusion, never a fabricated run.
            return Err(ExecutorError::UnavailableProvenance);
        };
        let adapter = inferspec_runner::AdapterProgram::new(
            adapter_path.to_path_buf(),
            std::iter::empty::<&str>(),
        )
        .map_err(|_| ExecutorError::AdapterFailure)?
        // Fix the CPU thread-pool controls to a deterministic single thread. The
        // stock Candle adapter's `verify_thread_controls` requires
        // `RAYON_NUM_THREADS=1` AND `CANDLE_NUM_THREADS=1` (the runner clears the
        // parent environment, so these must be supplied, not inherited). The
        // scalar reference adapter is single-threaded and accepts this. This is
        // the deterministic resource policy the campaign manifest's
        // `ResourcePolicy.cpu_thread_count` pins; without it the Candle adapter
        // fails its environment check (typed `Environment` -> `adapter_failure`).
        .with_cpu_thread_count(std::num::NonZeroUsize::new(1).expect("1 is nonzero"));
        let mut runs = Vec::with_capacity(repetitions);
        for _ in 0..repetitions {
            runs.push(self.run_one_empirical(&adapter, seed)?);
        }
        Ok(runs)
    }

    fn run_constructed(
        &mut self,
        values: &[ExactF64],
    ) -> Result<[NormalizedRun; 2], ExecutorError> {
        // Constructed mechanics controls are not adapter outputs: the reference
        // adapter computes logits from a model and cannot emit an arbitrary
        // preregistered vector. The control carries the preregistered exact
        // vector as the observed final-logit vector by construction (that is
        // precisely what a control is). No subprocess; the RunId is real.
        constructed_control_runs(
            self.profile_id,
            self.environment_digest,
            self.dispatch_digest,
            values,
        )
    }
}

/// Builds the two normalized runs for one constructed mechanics control.
///
/// This is the single, shared construction path for the load-independent
/// constructed-controls subset (roster ordinals 24–32). It is a pure function
/// of `(workload, profile, env/dispatch digests, adapter id)` and spawns no
/// subprocess: [`NormalizedRun::for_constructed_control`] carries the
/// preregistered exact vector as the observed final-logit vector by
/// construction. Both the real [`RealExecutor`] and the hermetic
/// [`CalibrationExecutor`] doubles used to anchor the constructed-controls
/// reproducibility invariant call this same function, so the constructed path
/// is never duplicated.
///
/// Two evaluations of the same deterministic control share one execution
/// context (and one `RunId`); the schema explicitly permits repeated
/// `RunId`s to represent exact repeated output.
pub(crate) fn constructed_control_runs(
    profile_id: ProfileId,
    environment_digest: BlobDigest,
    dispatch_digest: BlobDigest,
    values: &[ExactF64],
) -> Result<[NormalizedRun; 2], ExecutorError> {
    let workload = inferspec_schema::ComparisonWorkload::constructed(
        "control.v0",
        values.to_vec(),
        profile_id,
    )
    .map_err(constructed_to_executor)?;
    let run = NormalizedRun::for_constructed_control(
        &workload,
        profile_id,
        environment_digest,
        dispatch_digest,
        inferspec_schema::SCALAR_REFERENCE_ADAPTER_ID,
        &format!(
            "{}.evaluator.v0",
            inferspec_schema::SCALAR_REFERENCE_ADAPTER_ID
        ),
        inferspec_normalize::ExecutionContainment::ProcessGroup,
    )
    .map_err(|_| ExecutorError::Normalization)?;
    Ok([run.clone(), run])
}

/// Maps a [`inferspec_gen::MaterializeError`] to a typed [`ExecutorError`].
///
/// Materialization is a generation/provenance step; a failure here is an
/// adapter-evidence failure (the fixture could not be staged for execution).
#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
fn materialize_to_executor(error: inferspec_gen::MaterializeError) -> ExecutorError {
    let _ = error;
    ExecutorError::AdapterFailure
}

/// Maps a [`inferspec_fixture::BundleError`] to a typed [`ExecutorError`].
///
/// A bundle publication/open failure is an adapter-evidence failure.
#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
fn bundle_to_executor(error: inferspec_fixture::BundleError) -> ExecutorError {
    let _ = error;
    ExecutorError::AdapterFailure
}

/// Maps a constructed-workload construction error to a typed [`ExecutorError`].
#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
fn constructed_to_executor(error: inferspec_schema::ComparisonCalibrationError) -> ExecutorError {
    let _ = error;
    ExecutorError::AdapterFailure
}

/// Maps a runner [`inferspec_runner::RunFailure`] to a typed [`ExecutorError`].
#[expect(
    clippy::needless_pass_by_value,
    reason = "the error is consumed by the match"
)]
fn run_failure_to_executor(error: inferspec_runner::RunFailure) -> ExecutorError {
    match error {
        inferspec_runner::RunFailure::Timeout => ExecutorError::Timeout,
        inferspec_runner::RunFailure::TempLimit
        | inferspec_runner::RunFailure::OutputLimit { .. } => ExecutorError::ResourceExhaustion,
        inferspec_runner::RunFailure::Fixture => ExecutorError::FixtureChanged,
        // Spawn, crash, malformed, partial, blob, cleanup, containment, adapter
        // error, and temp failures are all adapter-evidence failures.
        _ => ExecutorError::AdapterFailure,
    }
}

/// The recorded build/toolchain provenance digests bound to every normalized
/// run in this WP-04 collection.
///
/// `environment_digest` and `dispatch_digest` are the two opaque identity
/// inputs to [`inferspec_normalize::Normalizer::new`]. Per the WP-04 plan, they
/// must come from a **recorded** build/toolchain identity, not an invented
/// constant. This resolves them from the source-controlled reviewed execution
/// profile: the reviewed profile id, its reviewed generator identity (a
/// content-addressed digest derived from `rust-toolchain.toml`-controlled
/// reviewed machinery), and its ordered build lanes are all recorded,
/// immutable, source-controlled values. The two digests are domain-separated
/// so they are distinct and stable across collections.
///
/// This is a real recorded identity, not a fabricated attestation: it carries
/// no claim of a local build match or execution authority. It records the
/// reviewed identity the collection was bound to, which is exactly what the
/// WP-04 transcript must record.
pub(crate) struct RecordedProvenance {
    pub(crate) environment_digest: BlobDigest,
    pub(crate) dispatch_digest: BlobDigest,
}

impl RecordedProvenance {
    /// Resolves the recorded provenance digests from the reviewed scalar
    /// reference profile.
    ///
    /// # Errors
    ///
    /// Returns a string error if the reviewed profile registry is unavailable.
    pub(crate) fn resolve() -> Result<Self, String> {
        use inferspec_provenance::reviewed_profile;
        let profile_id = inferspec_schema::ReviewedProfileId::parse("reference.scalar.v0")
            .map_err(|source| format!("reviewed profile id: {source}"))?;
        let profile = reviewed_profile(&profile_id)
            .map_err(|source| format!("reviewed profile lookup: {source}"))?;
        // Build a canonical record of the reviewed, source-controlled identity
        // facts reachable from the profile: the profile id, the reviewed
        // generator identity (kind/version/identity digest), and the ordered
        // build lanes. Every field is recorded and immutable.
        let generation = profile.generation_identity();
        let record = RecordedIdentityRecord {
            schema: "inferspec.calibration.provenance",
            version: 0,
            profile_id: profile.id().as_str(),
            generation: RecordedGeneration {
                kind: format!("{:?}", generation.kind),
                version: generation.version,
                identity: generation.identity.to_string(),
            },
            build_lanes: profile
                .build_lanes()
                .iter()
                .map(|lane| format!("{lane:?}"))
                .collect(),
        };
        let identity_bytes = inferspec_schema::canonical_json::to_vec(&record)
            .map_err(|source| format!("provenance serialization: {source}"))?;
        let base = BlobDigest::digest(&identity_bytes);
        // Domain-separate into environment and dispatch digests so they are
        // distinct and stable.
        let environment_digest = BlobDigest::digest(
            &[
                b"inferspec.calibration.environment.v0".as_slice(),
                base.as_bytes(),
            ]
            .concat(),
        );
        let dispatch_digest = BlobDigest::digest(
            &[
                b"inferspec.calibration.dispatch.v0".as_slice(),
                base.as_bytes(),
            ]
            .concat(),
        );
        Ok(Self {
            environment_digest,
            dispatch_digest,
        })
    }

    /// Returns the environment digest bound to the reviewed profile.
    #[must_use]
    pub(crate) const fn environment_digest(&self) -> BlobDigest {
        self.environment_digest
    }

    /// Returns the dispatch digest bound to the reviewed profile.
    #[must_use]
    pub(crate) const fn dispatch_digest(&self) -> BlobDigest {
        self.dispatch_digest
    }
}

/// Canonical record of the reviewed identity facts a collection was bound to.
///
/// Serialized through [`inferspec_schema::canonical_json`] (strict RFC-8785)
/// so the base digest is canonical and reproducible. Every field is a
/// recorded, source-controlled value from the reviewed profile registry.
#[derive(serde::Serialize)]
struct RecordedIdentityRecord<'a> {
    schema: &'a str,
    version: u32,
    profile_id: &'a str,
    generation: RecordedGeneration,
    build_lanes: Vec<String>,
}

/// The reviewed generator identity recorded in a collection's provenance.
#[derive(serde::Serialize)]
struct RecordedGeneration {
    kind: String,
    version: u32,
    identity: String,
}

/// Resolves a user-supplied adapter path to an absolute, existing executable.
///
/// The runner rejects relative executable paths, so a relative path is
/// joined to the current working directory. Existence is verified here so the
/// command fails fast with a typed configuration error rather than per-slot.
fn resolve_adapter_path(path: &Path) -> Result<PathBuf, CollectorError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|source| CollectorError::InvalidConfiguration(source.to_string()))?
            .join(path)
    };
    if !absolute.exists() {
        return Err(CollectorError::InvalidConfiguration(format!(
            "adapter binary not found: {}",
            absolute.display()
        )));
    }
    Ok(absolute)
}

fn exit_code_for(error: &CollectorError) -> CalibrationExitCode {
    match error {
        CollectorError::InvalidConfiguration(_) => CalibrationExitCode::InvalidConfiguration,
        CollectorError::Io(_) => CalibrationExitCode::RunnerFailure,
        CollectorError::InternalInvariant(_) => CalibrationExitCode::InternalInvariant,
        CollectorError::Excluded { .. } => CalibrationExitCode::IncompleteRoster,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferspec_normalize::ExecutionContainment;
    use std::str::FromStr;

    fn test_profile_id() -> ProfileId {
        ProfileId::from_canonical_bytes(
            br#"{"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#,
        )
        .expect("profile id")
    }

    fn tempdir(prefix: &str) -> tempfile::TempDir {
        tempfile::Builder::new()
            .prefix(prefix)
            .tempdir()
            .expect("temp dir")
    }

    /// Hermetic executor: deterministic runs, no subprocess or network.
    ///
    /// `failure`, when `Some`, is injected on the next `run_empirical` call
    /// for `target_seed` (and consumed), exercising every `ExecutorError`
    /// exclusion mapping. `derive_failure` produces runs that make the WP-02
    /// derivation reject them, exercising the `CalibrationDerivationError`
    /// exclusion mappings.
    struct StubExecutor {
        target_seed: u64,
        failure: Option<ExecutorError>,
    }

    impl StubExecutor {
        fn new() -> Self {
            Self {
                target_seed: 0,
                failure: None,
            }
        }

        /// Fail the next `run_empirical` for `seed` with `error`.
        fn fail_next(&mut self, seed: u64, error: ExecutorError) {
            self.target_seed = seed;
            self.failure = Some(error);
        }

        fn make_run(adapter_id: &str, token: u32, logits: Vec<f64>) -> NormalizedRun {
            NormalizedRun::for_testing(
                inferspec_schema::FixtureId::from_canonical_bytes(
                    br#"{"fixture":"inferspec.calibration.v0"}"#,
                )
                .expect("fixture id"),
                test_profile_id(),
                &inferspec_schema::ScenarioSpec::prefill(vec![1, 2, 3]).expect("scenario"),
                inferspec_schema::BlobDigest::digest(b"calibration-environment"),
                inferspec_schema::BlobDigest::digest(b"calibration-dispatch"),
                adapter_id,
                &format!("{adapter_id}.evaluator.v0"),
                ExecutionContainment::ProcessGroup,
                1,
                vec![token],
                logits,
            )
            .expect("normalized run")
        }

        fn empirical_logits(seed: u64, _repetition: usize) -> Vec<f64> {
            let base = 1.0 + f64::from(u8::try_from(seed % 8).unwrap_or(0));
            // Identical across repetitions so every run in one empirical subject
            // shares one RunId (stable repetition, one representative RunId).
            vec![base, base * 2.0, base / 2.0]
        }
    }

    impl CalibrationExecutor for StubExecutor {
        fn run_empirical(
            &mut self,
            adapter_id: &str,
            seed: u64,
            repetitions: usize,
        ) -> Result<Vec<NormalizedRun>, ExecutorError> {
            if self.failure.is_some() && seed == self.target_seed {
                return Err(self.failure.take().expect("checked Some"));
            }
            let mut runs = Vec::with_capacity(repetitions);
            for repetition in 0..repetitions {
                runs.push(Self::make_run(
                    adapter_id,
                    token_of(seed),
                    Self::empirical_logits(seed, repetition),
                ));
            }
            Ok(runs)
        }

        fn run_constructed(
            &mut self,
            values: &[ExactF64],
        ) -> Result<[NormalizedRun; 2], ExecutorError> {
            let logits: Vec<f64> = values.iter().map(|v| v.value()).collect();
            Ok([
                Self::make_run("constructed.v0", 0, logits.clone()),
                Self::make_run("constructed.v0", 1, logits),
            ])
        }
    }

    fn token_of(seed: u64) -> u32 {
        u32::try_from(seed % u64::from(u32::MAX)).unwrap_or(0)
    }

    /// Collects once and returns the parsed spec, for exclusion-mapping tests.
    fn collect_once(executor: &mut StubExecutor) -> ComparisonCalibrationSpec {
        let out = tempdir("calib-map");
        let outcome = collect_calibration(
            executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("collect");
        ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed")
    }

    /// The excluded entry at `ordinal`, asserting it is excluded.
    fn excluded_at(spec: &ComparisonCalibrationSpec, ordinal: u64) -> ComparisonCalibrationEntry {
        spec.entries()
            .iter()
            .find(|e| e.ordinal() == ordinal)
            .unwrap_or_else(|| panic!("ordinal {ordinal} present"))
            .clone()
    }

    #[test]
    fn complete_roster_emits_thirty_eight_slots_and_round_trips() {
        let out = tempdir("calib-complete");
        let output = out.path().join("manifest");
        let mut executor = StubExecutor::new();
        let options = CollectCalibrationOptions {
            output: output.clone(),
            profile_id: test_profile_id(),
        };
        let outcome = collect_calibration(&mut executor, &options).expect("collect");
        assert_eq!(outcome.summary.excluded, 0, "no slots excluded");
        let reparsed =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        assert_eq!(
            reparsed.entries().len(),
            inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS,
            "exactly 38 slots"
        );
        PreregisteredCalibrationRosterV0::from_spec(&reparsed).expect("roster");
        let written = std::fs::read(&outcome.path).expect("manifest file");
        assert_eq!(written, outcome.bytes, "atomic write wrote canonical bytes");
    }

    #[test]
    fn manifest_is_deterministic_across_collections() {
        let mut executor = StubExecutor::new();
        let first = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: tempdir("calib-det-a").path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("first");
        let mut executor = StubExecutor::new();
        let second = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: tempdir("calib-det-b").path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("second");
        assert_eq!(first.bytes, second.bytes, "canonical bytes identical");
        assert_eq!(first.identity, second.identity, "identity identical");
    }

    #[test]
    fn slot_ordinals_are_contiguous_and_in_arm_order() {
        let out = tempdir("calib-order");
        let mut executor = StubExecutor::new();
        let outcome = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("collect");
        let reparsed =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        let ordinals: Vec<u64> = reparsed
            .entries()
            .iter()
            .map(inferspec_schema::ComparisonCalibrationEntry::ordinal)
            .collect();
        let expected: Vec<u64> =
            (0..inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS as u64).collect();
        assert_eq!(ordinals, expected, "ordinals are 0..38 contiguous");
    }

    #[test]
    fn constructed_mechanics_slots_are_collected_not_excluded() {
        let out = tempdir("calib-mech");
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::Timeout);
        let outcome = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("collect");
        let reparsed =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        for ordinal in 24u64..33 {
            let entry = reparsed
                .entries()
                .iter()
                .find(|e| e.ordinal() == ordinal)
                .expect("tie slot present");
            assert!(
                !entry.is_excluded(),
                "constructed mechanics slot {ordinal} must not be excluded"
            );
            assert!(
                matches!(
                    entry.intended_arm(),
                    IntendedArm::ExactTieControl | IntendedArm::ConstructedNearTieControl
                ),
                "constructed slot {ordinal} has a mechanics arm"
            );
        }
        assert!(
            outcome.summary.excluded > 0,
            "at least one empirical slot excluded"
        );
    }

    #[test]
    fn runner_failure_records_excluded_entry_not_hard_error() {
        let out = tempdir("calib-excl");
        let mut executor = StubExecutor::new();
        executor.fail_next(42, ExecutorError::Timeout);
        let outcome = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("collect");
        let reparsed =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        let excluded_8 = reparsed
            .entries()
            .iter()
            .find(|e| e.ordinal() == 8)
            .expect("ordinal 8");
        assert!(excluded_8.is_excluded(), "ordinal 8 excluded on timeout");
        PreregisteredCalibrationRosterV0::from_spec(&reparsed).expect("roster accepts exclusions");
    }

    #[test]
    fn empty_output_path_is_rejected() {
        let mut executor = StubExecutor::new();
        let error = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: PathBuf::new(),
                profile_id: test_profile_id(),
            },
        )
        .expect_err("rejected");
        assert!(
            matches!(error, CollectorError::InvalidConfiguration(_)),
            "empty output rejected as invalid configuration"
        );
    }

    #[test]
    fn existing_output_path_is_rejected_no_clobber() {
        let out = tempdir("calib-noclobber");
        let existing = out.path().join("manifest");
        std::fs::create_dir_all(&existing).expect("pre-create");
        let mut executor = StubExecutor::new();
        let error = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: existing,
                profile_id: test_profile_id(),
            },
        )
        .expect_err("rejected");
        assert!(
            matches!(error, CollectorError::InvalidConfiguration(_)),
            "existing output rejected as invalid configuration"
        );
    }

    #[test]
    fn exit_codes_are_stable() {
        assert_eq!(CalibrationExitCode::Success.code(), 0);
        assert_eq!(CalibrationExitCode::IncompleteRoster.code(), 10);
        assert_eq!(CalibrationExitCode::InvalidConfiguration.code(), 20);
        assert_eq!(CalibrationExitCode::RunnerFailure.code(), 30);
        assert_eq!(CalibrationExitCode::InternalInvariant.code(), 40);
    }

    #[test]
    fn roster_v0_slots_enumerate_thirty_eight() {
        let slots = CalibrationRosterV0::slots();
        assert_eq!(
            slots.len(),
            inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS,
            "38 slots"
        );
        for (index, slot) in slots.iter().enumerate() {
            assert_eq!(slot.ordinal(), index as u64, "ordinal matches index");
        }
    }

    #[test]
    fn empirical_and_constructed_workloads_have_distinct_identities() {
        let profile = test_profile_id();
        let empirical = ComparisonWorkload::empirical(
            inferspec_schema::GenerationIdentity {
                kind: GeneratorKind::SeededChoiceSequence,
                version: 0,
                identity: inferspec_schema::BlobDigest::digest(
                    b"inferspec.calibration.generation.v0",
                ),
            },
            FullRangeU64::new(0),
            inferspec_schema::BlobDigest::digest(b"inferspec.calibration.choices.v0"),
            inferspec_schema::FixtureId::from_canonical_bytes(
                br#"{"fixture":"inferspec.calibration.v0"}"#,
            )
            .expect("fixture"),
            inferspec_schema::BlobDigest::digest(b"inferspec.calibration.scenario.v0"),
            profile,
        )
        .expect("empirical workload");
        let constructed = ComparisonWorkload::constructed(
            "control.v0",
            vec![
                ExactF64::from_f64(1.0).unwrap(),
                ExactF64::from_f64(2.0).unwrap(),
            ],
            profile,
        )
        .expect("constructed workload");
        assert_ne!(
            empirical.identity().expect("empirical id"),
            constructed.identity().expect("constructed id"),
            "empirical and constructed workloads are distinct"
        );
    }

    // -- Exclusion-mapping coverage (GATE_A WP-03 "Tests:" line) ---------------

    /// Each `ExecutorError` maps to a distinct closed `ExclusionReason`. Seed 0
    /// is ordinal 0 (same-engine); a failure there excludes ordinal 0.
    #[test]
    fn executor_error_timeout_maps_to_timeout_reason() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::Timeout);
        let spec = collect_once(&mut executor);
        let entry = excluded_at(&spec, 0);
        assert_eq!(entry.exclusion_reason(), Some(ExclusionReason::Timeout));
    }

    #[test]
    fn executor_error_resource_exhaustion_maps_to_resource_exhaustion() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::ResourceExhaustion);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::ResourceExhaustion)
        );
    }

    #[test]
    fn executor_error_adapter_failure_maps_to_adapter_failure() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::AdapterFailure);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::AdapterFailure)
        );
    }

    #[test]
    fn executor_error_fixture_changed_maps_to_invalid_input() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::FixtureChanged);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::InvalidInput)
        );
    }

    #[test]
    fn executor_error_normalization_maps_to_invalid_input() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::Normalization);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::InvalidInput)
        );
    }

    #[test]
    fn executor_error_unavailable_provenance_maps_to_unavailable_provenance() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::UnavailableProvenance);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::UnavailableProvenance)
        );
    }

    #[test]
    fn executor_error_insufficient_runs_maps_to_insufficient_runs() {
        let mut executor = StubExecutor::new();
        executor.fail_next(0, ExecutorError::InsufficientRuns);
        let spec = collect_once(&mut executor);
        assert_eq!(
            excluded_at(&spec, 0).exclusion_reason(),
            Some(ExclusionReason::InsufficientRuns)
        );
    }

    // -- Derivation-error → exclusion-reason mappings (direct, exhaustive) -----
    //
    // The `derivation_to_reason` table is the only place a WP-02
    // `CalibrationDerivationError` becomes a closed `ExclusionReason`; these
    // tests prove each variant maps to the documented reason without going
    // through the executor (the executor-error mappings are covered above).

    use inferspec_oracles::{MetricError, TieClassificationError};

    #[test]
    fn derivation_insufficient_runs_maps_to_insufficient_runs() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::InsufficientRuns {
                required: 2,
                actual: 1,
            }),
            ExclusionReason::InsufficientRuns
        );
    }

    #[test]
    fn derivation_context_mismatch_maps_to_context_mismatch() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::ContextMismatch),
            ExclusionReason::ContextMismatch
        );
    }

    #[test]
    fn derivation_workload_kind_maps_to_workload_mismatch() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::WorkloadKind {
                expected: "constructed",
            }),
            ExclusionReason::WorkloadMismatch
        );
    }

    #[test]
    fn derivation_vector_length_mismatch_maps_to_vector_length_mismatch() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::VectorLengthMismatch {
                left_len: 3,
                right_len: 2,
            }),
            ExclusionReason::VectorLengthMismatch
        );
    }

    #[test]
    fn derivation_constructed_vector_mismatch_maps_to_invalid_input() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::ConstructedVectorMismatch),
            ExclusionReason::InvalidInput
        );
    }

    #[test]
    fn derivation_tie_missing_final_position_maps_to_missing_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::MissingFinalPosition
            )),
            ExclusionReason::MissingFinalLogits
        );
    }

    #[test]
    fn derivation_tie_final_logits_unavailable_maps_to_missing_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::FinalLogitsUnavailable
            )),
            ExclusionReason::MissingFinalLogits
        );
    }

    #[test]
    fn derivation_tie_final_logits_missing_maps_to_missing_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::FinalLogitsMissing
            )),
            ExclusionReason::MissingFinalLogits
        );
    }

    #[test]
    fn derivation_tie_empty_final_logits_maps_to_empty_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::EmptyFinalLogits
            )),
            ExclusionReason::EmptyFinalLogits
        );
    }

    #[test]
    fn derivation_tie_nonfinite_logit_maps_to_nonfinite_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::NonFiniteLogit { token_id: 0 }
            )),
            ExclusionReason::NonFiniteFinalLogits
        );
    }

    #[test]
    fn derivation_tie_token_id_overflow_maps_to_invalid_input() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::TieClassification(
                TieClassificationError::TokenIdOverflow
            )),
            ExclusionReason::InvalidInput
        );
    }

    #[test]
    fn derivation_metric_nonfinite_maps_to_nonfinite_final_logits() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::Metric(MetricError::NonFinite {
                side: inferspec_oracles::MetricSide::Reference,
                index: 1,
            })),
            ExclusionReason::NonFiniteFinalLogits
        );
    }

    #[test]
    fn derivation_metric_other_maps_to_invalid_input() {
        assert_eq!(
            derivation_to_reason(CalibrationDerivationError::Metric(MetricError::EmptyInput)),
            ExclusionReason::InvalidInput
        );
    }

    /// Interrupted atomic write: an existing output path is refused (the
    /// staging directory is never renamed over an existing artifact).
    #[test]
    fn interrupted_atomic_write_refuses_existing_output() {
        let out = tempdir("calib-interrupt");
        let existing = out.path().join("manifest");
        std::fs::create_dir_all(&existing).expect("pre-create");
        // A crash between staging and rename leaves the existing dir intact;
        // the collector must refuse rather than clobber.
        std::fs::write(existing.join("leftover.canonical.json"), b"stale").expect("leftover");
        let mut executor = StubExecutor::new();
        let error = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: existing.clone(),
                profile_id: test_profile_id(),
            },
        )
        .expect_err("refused");
        assert!(matches!(error, CollectorError::InvalidConfiguration(_)));
        assert!(
            std::fs::read(existing.join("leftover.canonical.json")).is_ok(),
            "existing artifact untouched"
        );
    }

    // -- WP-04 real-adapter collection (scalar-only path) ---------------------
    //
    // Drives the REAL `RealExecutor` against the built scalar reference
    // adapter (the same binary the normalization contract uses), gated so it
    // only runs when the dev-dependency binary is present. The scalar-only
    // path supplies the reference adapter but no candidate adapter, so the
    // five clean-cross slots (roster ordinals 33–37) are excluded with a typed
    // `UnavailableProvenance` and the remaining 33 slots are collected. This is
    // a valid typed incomplete roster, never a hard error.

    /// Returns the path to the built scalar reference adapter binary, when the
    /// dev-dependency built it. The reference adapter is a *dependency* binary
    /// (not a bin target of this crate), so Cargo does not set a
    /// `CARGO_BIN_EXE_inferspec-reference-adapter` variable here. Instead the
    /// dev-dependency build places `inferspec-reference-adapter` in the shared
    /// workspace `target/` directory, located relative to this crate's
    /// `CARGO_MANIFEST_DIR`. Both the `debug` (test/dev) and `release` profiles
    /// are probed. `None` when the binary is absent (the test is then skipped,
    /// matching the gated `CARGO_BIN_EXE_*` convention used by
    /// `normalization_contract.rs`).
    fn reference_adapter_binary() -> Option<PathBuf> {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let target = manifest_dir.parent()?.parent()?.join("target");
        for profile in ["debug", "release"] {
            let candidate = target.join(profile).join("inferspec-reference-adapter");
            if candidate.exists() {
                return Some(candidate);
            }
        }
        None
    }

    /// Runs the real scalar-only collection and returns the parsed spec, the
    /// outcome, and the temp directory holding the written manifest. The temp
    /// directory is returned (not dropped) so callers can read the manifest
    /// file from `outcome.path` after this helper returns; dropping it early
    /// would delete the manifest before the caller's atomic-write check.
    fn real_scalar_only_collect() -> (ComparisonCalibrationSpec, CollectOutcome, tempfile::TempDir)
    {
        let Some(reference) = reference_adapter_binary() else {
            eprintln!("skipped: reference adapter binary not built");
            // Returning a sentinel is not possible without a spec; the callers
            // gate on `reference_adapter_binary()` themselves via this same
            // helper, so we surface the skip by panicking with a clear message
            // only when invoked without a binary. Instead, mirror the skip here:
            // callers must call `reference_adapter_binary()` first.
            panic!("real_scalar_only_collect invoked without the reference adapter binary");
        };
        let provenance = RecordedProvenance::resolve().expect("recorded provenance");
        let mut executor = RealExecutor::new(
            reference,
            None,
            test_profile_id(),
            provenance.environment_digest,
            provenance.dispatch_digest,
        );
        let out = tempdir("calib-real-scalar");
        let outcome = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("real scalar-only collection succeeds");
        let spec =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        (spec, outcome, out)
    }

    /// Split by arm: the load-independent invariants the collection always
    /// satisfies, regardless of host load. This test runs in the default gate.
    #[test]
    fn real_roster_load_independent_contract_always_holds() {
        let Some(_reference) = reference_adapter_binary() else {
            eprintln!("skipped: reference adapter binary not built");
            return;
        };
        let (spec, outcome, _out) = real_scalar_only_collect();
        assert_eq!(
            spec.entries().len(),
            inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS,
            "exactly 38 slots"
        );
        PreregisteredCalibrationRosterV0::from_spec(&spec).expect("roster accepts the artifact");
        // The five clean-cross slots (33–37) MUST be excluded with
        // `UnavailableProvenance`: no candidate adapter was supplied. This is a
        // load-independent, structural contract.
        let clean_cross_excluded: Vec<_> = spec
            .entries()
            .iter()
            .filter(|entry| entry.is_excluded())
            .filter(|entry| entry.intended_arm() == IntendedArm::CleanCrossImplementationControl)
            .collect();
        assert_eq!(
            clean_cross_excluded.len(),
            5,
            "exactly the five clean-cross slots are excluded"
        );
        for entry in &clean_cross_excluded {
            assert_eq!(
                entry.exclusion_reason(),
                Some(ExclusionReason::UnavailableProvenance),
                "clean-cross exclusion is typed unavailable-provenance"
            );
        }
        // The nine constructed-mechanics slots (24–32) spawn no subprocess —
        // they carry the preregistered exact vector by construction — so they
        // are load-independent and MUST always be collected.
        for ordinal in 24u64..33 {
            let entry = spec
                .entries()
                .iter()
                .find(|e| e.ordinal() == ordinal)
                .expect("constructed slot present");
            assert!(
                !entry.is_excluded(),
                "constructed mechanics slot {ordinal} is load-independent and must be collected"
            );
        }
        // The load-independent logical contract for scalar slots: a scalar
        // exclusion can NEVER be `UnavailableProvenance`. That reason can only
        // arise from a missing adapter path (a logic/config condition), never
        // from the environment — scalar slots were supplied the reference
        // adapter binary, so they have provenance. Every other exclusion reason
        // (timeout, adapter crash, fixture/normalization under load) is
        // environmental and is permitted to vary; `UnavailableProvenance` is not.
        let scalar_excluded: Vec<_> = spec
            .entries()
            .iter()
            .filter(|entry| entry.is_excluded())
            .filter(|entry| entry.intended_arm() != IntendedArm::CleanCrossImplementationControl)
            .collect();
        for entry in &scalar_excluded {
            let reason = entry
                .exclusion_reason()
                .expect("excluded entry has a reason");
            assert_ne!(
                reason,
                ExclusionReason::UnavailableProvenance,
                "scalar slot {} has the reference adapter, so it can never be \
                 unavailable-provenance; {reason:?} indicates a logic/config bug",
                entry.ordinal()
            );
        }
        let written = std::fs::read(&outcome.path).expect("manifest file");
        assert_eq!(written, outcome.bytes, "atomic write wrote canonical bytes");
    }

    /// The strict quiet-host contract: exactly 33 collected and 5 excluded, all
    /// scalar slots collected. This is the deterministic contract that holds on
    /// a quiet system; it is `#[ignore]`-by-default so it never flakes the gate
    /// under concurrent load. Run it explicitly on a quiet host / CI:
    /// `cargo test -p inferspec-cli -- --ignored real_roster_strict_quiet_host_contract`.
    #[test]
    #[ignore = "quiet-host strict contract: run with --ignored on a quiet system"]
    fn real_roster_strict_quiet_host_contract() {
        let Some(_reference) = reference_adapter_binary() else {
            eprintln!("skipped: reference adapter binary not built");
            return;
        };
        let (spec, outcome, _out) = real_scalar_only_collect();
        assert_eq!(
            spec.entries().len(),
            inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS,
            "exactly 38 slots"
        );
        assert_eq!(
            outcome.summary.excluded, 5,
            "strict quiet-host contract: exactly five slots excluded"
        );
        for ordinal in 0u64..33 {
            let entry = spec
                .entries()
                .iter()
                .find(|e| e.ordinal() == ordinal)
                .expect("slot present");
            assert!(
                !entry.is_excluded(),
                "slot {ordinal} collected on a quiet host"
            );
        }
        for ordinal in 33u64..38 {
            let entry = spec
                .entries()
                .iter()
                .find(|e| e.ordinal() == ordinal)
                .expect("clean-cross slot present");
            assert!(
                entry.is_excluded(),
                "clean-cross slot {ordinal} excluded (no candidate adapter)"
            );
            assert_eq!(
                entry.exclusion_reason(),
                Some(ExclusionReason::UnavailableProvenance)
            );
        }
    }

    // -- WP-04 constructed-controls reproducibility anchor -------------------
    //
    // The full 38-slot W1.P v0 manifest is load-sensitive: a scalar reference
    // subprocess can exceed its wall-clock budget under concurrent build load
    // (the WP-04 transcript records this), so its identity
    // `c824a9b4...81378` (33 included / 5 excluded, 55 582 bytes) is recorded
    // only as a NON-asserted reference below and is anchored separately by the
    // `#[ignore]` quiet-host strict contract above.
    //
    // The constructed-controls SUB-IDENTITY, by contrast, is load-
    // INDEPENDENT: the nine constructed mechanics slots (ordinals 24–32) are
    // carried by `NormalizedRun::for_constructed_control`, which spawns NO
    // subprocess and is a pure function of `(workload, profile, env/dispatch
    // digests, adapter id)`. Their stored canonical form depends only on the
    // preregistered exact vector bits and profile binding (the run is used only
    // as a deterministic validation gate), so the sub-identity is reproducible
    // on any host under any load. This test turns the transcript's prose
    // reproducibility claim into a machine-checked invariant for that subset by
    // collecting ONLY the constructed controls through a hermetic executor
    // double that mirrors `RealExecutor::run_constructed` exactly (no binary,
    // no subprocess) and asserting a checked-in DERIVED identity.

    /// Full-manifest identity recorded by the WP-04 transcript. This is
    /// load-sensitive (scalar subprocess slots can time out) and is NOT
    /// asserted here; the strict full-manifest contract is the `#[ignore]`
    /// `real_roster_strict_quiet_host_contract` test. Recorded for reference.
    const WP04_FULL_MANIFEST_IDENTITY_REFERENCE: &str =
        "c824a9b45aa0635f4a0ff36826a2b8aece0d15be270b3a66e1c18989b7281378";

    /// The checked-in reproducibility anchor for the load-independent
    /// constructed-controls sub-identity (roster ordinals 24–32). This is a
    /// DERIVED identity — the canonical JSON of a `ComparisonCalibrationSpec`
    /// containing exactly the nine constructed mechanics entries (renumbered
    /// to ordinals 0–8, since the schema requires consecutive-from-zero
    /// ordinals), fed through `ComparisonCalibrationSpec::identity()`. It was
    /// derived empirically from a collection through the hermetic
    /// `ConstructedOnlyExecutor` and then frozen as a constant; the test asserts
    /// every fresh collection reproduces it. If this constant becomes unstable,
    /// that is a real regression in the constructed-control construction, not a
    /// test artifact — investigate, do not update it blindly.
    const CONSTRUCTED_CONTROLS_SUB_IDENTITY: &str =
        "1f2a468337281c904eddd5f25cace10d90dc9242e63109c648eb0cdeccb16436";

    /// Hermetic executor double isolating the load-independent constructed-
    /// controls subset. `run_empirical` returns `UnavailableProvenance`, so the
    /// 29 empirical slots (ordinals 0–23 and 33–37) become typed
    /// `UnavailableProvenance` exclusions — a valid incomplete roster, never a
    /// hard error. `run_constructed` mirrors `RealExecutor::run_constructed`
    /// EXACTLY by delegating to the shared `constructed_control_runs` helper
    /// (the same production path) bound to the real `RecordedProvenance`
    /// digests and `SCALAR_REFERENCE_ADAPTER_ID`. No binary, no subprocess.
    struct ConstructedOnlyExecutor {
        profile_id: ProfileId,
        environment_digest: BlobDigest,
        dispatch_digest: BlobDigest,
    }

    impl ConstructedOnlyExecutor {
        /// Builds the double bound to the real recorded provenance, mirroring
        /// `RealExecutor::new`'s constructed-control binding exactly.
        fn new() -> Self {
            let provenance = RecordedProvenance::resolve().expect("recorded provenance resolves");
            Self {
                profile_id: test_profile_id(),
                environment_digest: provenance.environment_digest,
                dispatch_digest: provenance.dispatch_digest,
            }
        }
    }

    impl CalibrationExecutor for ConstructedOnlyExecutor {
        fn run_empirical(
            &mut self,
            _adapter_id: &str,
            _seed: u64,
            _repetitions: usize,
        ) -> Result<Vec<NormalizedRun>, ExecutorError> {
            // The 29 empirical slots are out of scope for this anchor. They are
            // excluded with a typed `UnavailableProvenance` (valid incomplete
            // roster), not a hard error — exactly the structural exclusion the
            // real path records when a required adapter binary is absent.
            Err(ExecutorError::UnavailableProvenance)
        }

        fn run_constructed(
            &mut self,
            values: &[ExactF64],
        ) -> Result<[NormalizedRun; 2], ExecutorError> {
            constructed_control_runs(
                self.profile_id,
                self.environment_digest,
                self.dispatch_digest,
                values,
            )
        }
    }

    /// The roster ordinals of the nine constructed mechanics slots.
    const CONSTRUCTED_ORDINALS: [u64; 9] = [24, 25, 26, 27, 28, 29, 30, 31, 32];

    /// Builds one constructed mechanics `ComparisonCalibrationEntry` at
    /// `ordinal` from the preregistered roster slot, reusing the public schema
    /// constructors (the same constructors the production `build_exact_tie` /
    /// `build_near_tie` path calls). `ordinal` may renumber the slot for a
    /// sub-spec; the workload and mechanics fields are unchanged.
    fn constructed_entry_at(
        slot: &CalibrationRosterV0Slot,
        ordinal: u64,
        profile_id: ProfileId,
    ) -> ComparisonCalibrationEntry {
        match slot.kind() {
            CalibrationRosterV0SlotKind::ExactTie {
                values,
                tied_token_ids,
                winner_token_id,
            } => ComparisonCalibrationEntry::exact_tie_control(
                ordinal,
                ComparisonWorkload::constructed("control.v0", values.clone(), profile_id)
                    .expect("constructed workload"),
                tied_token_ids.clone(),
                *winner_token_id,
                2,
            )
            .expect("exact-tie entry"),
            CalibrationRosterV0SlotKind::NearTie {
                values,
                winner_token_id,
                runner_up_token_id,
                margin,
            } => ComparisonCalibrationEntry::constructed_near_tie_control(
                ordinal,
                ComparisonWorkload::constructed("control.v0", values.clone(), profile_id)
                    .expect("constructed workload"),
                *winner_token_id,
                *runner_up_token_id,
                *margin,
                2,
            )
            .expect("near-tie entry"),
            CalibrationRosterV0SlotKind::SameEngine { .. }
            | CalibrationRosterV0SlotKind::SameComputePath { .. }
            | CalibrationRosterV0SlotKind::CleanCross { .. } => {
                panic!(
                    "constructed_entry_at called on a non-constructed slot {}",
                    slot.ordinal()
                );
            }
        }
    }

    /// Collects the constructed-only manifest through the hermetic double and
    /// returns the parsed spec, canonical bytes, and identity.
    fn collect_constructed_only() -> (
        ComparisonCalibrationSpec,
        Vec<u8>,
        inferspec_schema::ComparisonCalibrationId,
    ) {
        let mut executor = ConstructedOnlyExecutor::new();
        let out = tempdir("calib-constructed-only");
        let outcome = collect_calibration(
            &mut executor,
            &CollectCalibrationOptions {
                output: out.path().join("manifest"),
                profile_id: test_profile_id(),
            },
        )
        .expect("constructed-only collection succeeds");
        let spec =
            ComparisonCalibrationSpec::from_canonical_json(&outcome.bytes).expect("reparsed");
        (spec, outcome.bytes, outcome.identity)
    }

    /// Derives the constructed-controls sub-identity from the nine
    /// preregistered constructed roster slots: build a 9-entry
    /// `ComparisonCalibrationSpec` (ordinals 0–8) and compute its identity.
    /// The entries are rebuilt from the roster's preregistered bits via the
    /// public schema constructors, so no construction logic is duplicated.
    fn constructed_controls_sub_identity(
        profile_id: ProfileId,
    ) -> inferspec_schema::ComparisonCalibrationId {
        let slots = CalibrationRosterV0::slots();
        let mut sub_entries = Vec::with_capacity(CONSTRUCTED_ORDINALS.len());
        for (sub_ordinal, roster_ordinal) in CONSTRUCTED_ORDINALS.iter().copied().enumerate() {
            let slot = slots
                .iter()
                .find(|slot| slot.ordinal() == roster_ordinal)
                .expect("constructed roster slot present");
            sub_entries.push(constructed_entry_at(slot, sub_ordinal as u64, profile_id));
        }
        let sub_spec = ComparisonCalibrationSpec::new(sub_entries).expect("9-entry sub-spec");
        sub_spec.identity().expect("sub-spec identity")
    }

    /// The collected manifest's nine constructed entries (ordinals 24–32).
    fn collected_constructed_entries(
        spec: &ComparisonCalibrationSpec,
    ) -> Vec<ComparisonCalibrationEntry> {
        CONSTRUCTED_ORDINALS
            .iter()
            .map(|&ordinal| {
                spec.entries()
                    .iter()
                    .find(|entry| entry.ordinal() == ordinal)
                    .expect("constructed slot present in manifest")
                    .clone()
            })
            .collect()
    }

    /// Anchors the load-INDEPENDENT constructed-controls sub-identity as a
    /// checked-in, machine-checked invariant.
    ///
    /// (a) The full collected manifest round-trips through
    /// `ComparisonCalibrationSpec::from_canonical_json` and
    /// `PreregisteredCalibrationRosterV0::from_spec`; its nine constructed
    /// slots are collected (not excluded) and its 29 empirical slots are typed
    /// `UnavailableProvenance` exclusions. (b) Two independent collections in
    /// two temp dirs produce byte-identical canonical bytes and identical
    /// identities (determinism). (c) The constructed-controls sub-identity —
    /// derived from the nine roster slots — equals the checked-in
    /// `CONSTRUCTED_CONTROLS_SUB_IDENTITY` constant and is reproduced by both
    /// collections. No subprocess is spawned in the constructed path.
    #[test]
    fn constructed_controls_sub_identity_is_a_checked_in_reproducibility_anchor() {
        // (a) Collect once and round-trip the full manifest.
        let (spec, bytes, identity) = collect_constructed_only();
        assert_eq!(
            spec.entries().len(),
            inferspec_schema::PREREGISTERED_ROSTER_V0_SLOTS,
            "exactly 38 slots"
        );
        let reparsed =
            ComparisonCalibrationSpec::from_canonical_json(&bytes).expect("round-trip parse");
        let roster = PreregisteredCalibrationRosterV0::from_spec(&reparsed)
            .expect("roster accepts the constructed-only manifest");
        assert_eq!(
            roster.identity().expect("roster identity"),
            identity,
            "roster identity matches the collected identity"
        );

        // The 29 empirical slots are typed `UnavailableProvenance` exclusions
        // (valid incomplete roster), and the nine constructed mechanics slots
        // are collected. The empirical exclusions are NOT a hard error.
        let empirical_ordinals: [u64; 29] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            33, 34, 35, 36, 37,
        ];
        for ordinal in empirical_ordinals {
            let entry = spec
                .entries()
                .iter()
                .find(|entry| entry.ordinal() == ordinal)
                .expect("empirical slot present");
            assert!(
                entry.is_excluded(),
                "empirical slot {ordinal} excluded under the constructed-only double"
            );
            assert_eq!(
                entry.exclusion_reason(),
                Some(ExclusionReason::UnavailableProvenance),
                "empirical slot {ordinal} is a typed unavailable-provenance exclusion"
            );
        }
        for ordinal in CONSTRUCTED_ORDINALS {
            let entry = spec
                .entries()
                .iter()
                .find(|entry| entry.ordinal() == ordinal)
                .expect("constructed slot present");
            assert!(
                !entry.is_excluded(),
                "constructed mechanics slot {ordinal} is collected (load-independent)"
            );
        }

        // The reconstructed (roster-derived) nine entries at ordinals 24–32 are
        // bit-identical to the production-collected entries, proving the
        // sub-identity is derived from the actual collected controls and not
        // an independently authored artifact.
        let collected = collected_constructed_entries(&spec);
        let profile = test_profile_id();
        let slots = CalibrationRosterV0::slots();
        for (roster_ordinal, collected_entry) in CONSTRUCTED_ORDINALS.iter().zip(&collected) {
            let slot = slots
                .iter()
                .find(|slot| slot.ordinal() == *roster_ordinal)
                .expect("roster slot");
            let reconstructed = constructed_entry_at(slot, *roster_ordinal, profile);
            assert_eq!(
                reconstructed, *collected_entry,
                "roster-derived entry at ordinal {roster_ordinal} matches the collected entry"
            );
        }

        // (b) Determinism: a second, independent collection produces
        // byte-identical canonical bytes and an identical identity.
        let (spec_b, bytes_b, identity_b) = collect_constructed_only();
        assert_eq!(
            bytes, bytes_b,
            "canonical bytes byte-identical across collections"
        );
        assert_eq!(
            identity, identity_b,
            "identity identical across collections"
        );
        let _ = spec_b;

        // (c) The constructed-controls sub-identity equals the checked-in
        // anchor and is reproduced by both collections' derived sub-identities.
        let sub_identity = constructed_controls_sub_identity(profile);
        let sub_identity_b = constructed_controls_sub_identity(profile);
        assert_eq!(
            sub_identity, sub_identity_b,
            "sub-identity is deterministic across independent derivations"
        );
        let anchor =
            inferspec_schema::ComparisonCalibrationId::from_str(CONSTRUCTED_CONTROLS_SUB_IDENTITY)
                .expect("checked-in anchor parses as a calibration identity");
        assert_eq!(
            sub_identity, anchor,
            "constructed-controls sub-identity matches the checked-in reproducibility anchor"
        );

        // The full-manifest identity from the transcript is load-sensitive and
        // is recorded as a NON-asserted reference here. Confirm it parses (so
        // the reference constant stays well-formed) but never block on it.
        let _full_reference = inferspec_schema::ComparisonCalibrationId::from_str(
            WP04_FULL_MANIFEST_IDENTITY_REFERENCE,
        )
        .expect("transcript full-manifest identity reference is well-formed");
        // Sanity: the sub-identity is distinct from the full-manifest
        // reference (they are different artifacts by construction).
        assert_ne!(
            sub_identity.to_string(),
            WP04_FULL_MANIFEST_IDENTITY_REFERENCE,
            "sub-identity is a distinct artifact from the full manifest"
        );
    }
}
