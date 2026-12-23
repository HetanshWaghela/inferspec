//! `inferspec replay` subcommand: trusted private-copy replay (WP-06).
//!
//! Runs one reviewed executable from the sealed allowlist over a private copy
//! of a previously published fixture and emits a schema-valid [`ReplayResult`]
//! carrier. The carrier never states a verdict; it exposes the normalized
//! [`RunId`] for equality comparison and a closed set of no-verdict reasons.

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use inferspec_fixture::{CONFIG_JSON, FixtureStore, SCENARIO_CANONICAL_JSON};
use inferspec_normalize::{NormalizeError, Normalizer};
use inferspec_runner::{ReviewedAdapterAllowlist, ReviewedExecutionFailure, Runner, RunnerLimits};
use inferspec_schema::canonical_json;
use inferspec_schema::{
    BlobDigest, CaseSpec, ExecutionProvenance, FixtureId, ModelSpec, ProfileId,
    RepeatabilityContext, ReplayNoVerdict, ReplayNormalizeCategory, ReplayResult,
    ReplayRunCategory, ReviewedExecutableId, ReviewedProfileId, RunId, ScenarioSpec,
};

/// Wall-clock ceiling for a replay run.
const REPLAY_WALL_TIME: Duration = Duration::from_secs(60);
/// Bounded output ceilings for a replay run.
const REPLAY_STDOUT_BYTES: u64 = 64 * 1024;
const REPLAY_STDERR_BYTES: u64 = 64 * 1024;
const REPLAY_FRAME_BYTES: u64 = 64 * 1024;
const REPLAY_BLOB_BYTES: u64 = 16 * 1024 * 1024;
const REPLAY_TEMP_BYTES: u64 = 64 * 1024 * 1024;

/// The reviewed profile id carried by the single allowlisted entry.
const REFERENCE_SCALAR_V0: &str = "reference.scalar.v0";

/// The fixed comparison-profile record that the replay binds to, matching the
/// calibration collection path so a replayed run id is directly comparable.
const COMPARISON_PROFILE_RECORD: &[u8] =
    br#"{"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}"#;

/// Parsed `inferspec replay` options.
struct ReplayOptions {
    store: PathBuf,
    fixture_id: FixtureId,
    reviewed_executable: ReviewedExecutableId,
}

/// Internal errors that abort the CLI with a nonzero exit code. Typed replay
/// no-verdicts are NOT errors here: they are emitted as a successful
/// `ReplayResult` and the CLI exits 0.
enum ReplayError {
    FixtureOpen(String),
    ExecutableNotReviewed,
    RunnerInternal(String),
}

impl std::fmt::Display for ReplayError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReplayError::FixtureOpen(error) => {
                write!(formatter, "fixture open failed: {error}")
            }
            ReplayError::ExecutableNotReviewed => {
                write!(formatter, "reviewed executable is not on the allowlist")
            }
            ReplayError::RunnerInternal(error) => {
                write!(formatter, "replay internal failure: {error}")
            }
        }
    }
}

/// Entry point for `inferspec replay`.
pub(crate) fn run_replay_cli(arguments: &[OsString]) -> ExitCode {
    let Ok(options) = parse_replay_options(arguments) else {
        eprintln!("{REPLAY_USAGE}");
        return ExitCode::from(2);
    };
    match replay(&options) {
        Ok(result) => {
            let json = match result.to_canonical_json() {
                Ok(bytes) => bytes,
                Err(error) => {
                    eprintln!("replay serialization failed: {error}");
                    return ExitCode::from(1);
                }
            };
            let stdout = std::io::stdout();
            let mut stdout = stdout.lock();
            if let Err(error) = stdout.write_all(&json).and_then(|()| stdout.flush()) {
                eprintln!("replay write failed: {error}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("replay failed: {error}");
            ExitCode::from(1)
        }
    }
}

const REPLAY_USAGE: &str =
    "usage: inferspec replay --store <PATH> --fixture <FIXTURE_ID> --reviewed-executable <PATH>";

fn parse_replay_options(arguments: &[OsString]) -> Result<ReplayOptions, ()> {
    let mut store: Option<PathBuf> = None;
    let mut fixture: Option<String> = None;
    let mut reviewed_executable: Option<PathBuf> = None;
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].to_str() {
            Some("--store") if index + 1 < arguments.len() => {
                store = Some(PathBuf::from(&arguments[index + 1]));
                index += 2;
            }
            Some("--fixture") if index + 1 < arguments.len() => {
                fixture = Some(arguments[index + 1].to_string_lossy().into_owned());
                index += 2;
            }
            Some("--reviewed-executable") if index + 1 < arguments.len() => {
                reviewed_executable = Some(PathBuf::from(&arguments[index + 1]));
                index += 2;
            }
            _ => return Err(()),
        }
    }
    let store = store.ok_or(())?;
    let fixture = fixture.ok_or(())?;
    let executable_path = reviewed_executable.ok_or(())?;
    let fixture_id = fixture.parse().map_err(|_| ())?;
    let reviewed_profile = ReviewedProfileId::parse(REFERENCE_SCALAR_V0).map_err(|_| ())?;
    let reviewed_executable = ReviewedExecutableId::new(
        reviewed_profile,
        executable_path.to_string_lossy().into_owned(),
    );
    Ok(ReplayOptions {
        store,
        fixture_id,
        reviewed_executable,
    })
}

/// Runs one trusted private-copy replay and returns the schema-valid result.
///
/// On every typed failure this builds a no-verdict [`ReplayResult`] and returns
/// it as `Ok`; it only returns [`Err`] for fixture-open or internal invariant
/// failures. It never coerces a no-verdict into a success.
fn replay(options: &ReplayOptions) -> Result<ReplayResult, ReplayError> {
    let store = FixtureStore::new(options.store.clone())
        .map_err(|error| ReplayError::FixtureOpen(error.to_string()))?;
    let bundle = store
        .open_by_id(&options.fixture_id)
        .map_err(|error| ReplayError::FixtureOpen(error.to_string()))?;
    let fixture_id = bundle.id();

    let Ok(provenance) = bundle.execution_provenance() else {
        return no_verdict(
            options,
            fixture_id,
            ReplayNoVerdict::FixtureUnadmitted {
                category: inferspec_schema::FixtureAdmissionCategory::MalformedProvenance,
            },
            identity_context(),
        );
    };
    if provenance.reviewed_profile_id().as_str() != REFERENCE_SCALAR_V0 {
        return no_verdict(
            options,
            fixture_id,
            ReplayNoVerdict::FixtureUnadmitted {
                category: inferspec_schema::FixtureAdmissionCategory::ProfileMismatch,
            },
            provenance_context(&provenance)?,
        );
    }

    let context = provenance_context(&provenance)?;
    run_reviewed(options, &bundle, fixture_id, context)
}

/// Builds a no-verdict result carrier.
fn no_verdict(
    options: &ReplayOptions,
    fixture_id: FixtureId,
    reason: ReplayNoVerdict,
    context: RepeatabilityContext,
) -> Result<ReplayResult, ReplayError> {
    ReplayResult::no_verdict(
        fixture_id,
        options.reviewed_executable.clone(),
        reason,
        context,
    )
    .map_err(|error| ReplayError::RunnerInternal(error.to_string()))
}

/// Derives the repeatability context from the fixture's provenance.
fn provenance_context(
    provenance: &ExecutionProvenance,
) -> Result<RepeatabilityContext, ReplayError> {
    let requirements_digest = provenance
        .requirements_digest()
        .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;
    Ok(RepeatabilityContext::new(
        profile_identity(),
        requirements_digest,
    ))
}

/// Derives the repeatability context from the reviewed profile identity only
/// (used when the fixture's provenance is unparseable).
fn identity_context() -> RepeatabilityContext {
    RepeatabilityContext::new(
        profile_identity(),
        BlobDigest::digest(b"inferspec.replay.unknown-requirements.v0"),
    )
}

/// The fixed comparison profile id bound to every replay, matching the
/// calibration collection path.
fn profile_identity() -> ProfileId {
    ProfileId::from_canonical_bytes(COMPARISON_PROFILE_RECORD)
        .expect("comparison profile record is canonical")
}

/// Resolves the canonical reviewed executable for `reference.scalar.v0` as
/// the sibling `inferspec-reference-adapter` next to this CLI binary.
///
/// The allowlist records this canonical location so an operator-supplied
/// `--reviewed-executable` that points elsewhere is reported as
/// [`ReplayNoVerdict::ExecutableNotReviewed`].
fn resolve_canonical_reviewed_executable() -> PathBuf {
    let current = std::env::current_exe().expect("cli binary path is resolvable");
    current
        .parent()
        .expect("cli binary has a parent directory")
        .join("inferspec-reference-adapter")
}

/// Runs the allowlisted adapter over the admitted bundle and normalizes the
/// captured run, mapping every failure to a closed no-verdict reason.
fn run_reviewed(
    options: &ReplayOptions,
    bundle: &inferspec_fixture::FixtureBundle,
    fixture_id: FixtureId,
    context: RepeatabilityContext,
) -> Result<ReplayResult, ReplayError> {
    let allowlist = ReviewedAdapterAllowlist::reference_scalar_v0(
        resolve_canonical_reviewed_executable(),
        std::iter::empty::<&str>(),
    )
    .map_err(|_| ReplayError::ExecutableNotReviewed)?;
    let runner = Runner::new(
        RunnerLimits::new(
            REPLAY_WALL_TIME,
            REPLAY_STDOUT_BYTES,
            REPLAY_STDERR_BYTES,
            REPLAY_FRAME_BYTES,
            REPLAY_BLOB_BYTES,
            REPLAY_TEMP_BYTES,
        )
        .expect("replay runner limits are nonzero"),
    );

    let case = case_spec(bundle)?;
    let recorded =
        crate::calibration::RecordedProvenance::resolve().map_err(ReplayError::RunnerInternal)?;
    let normalizer = Normalizer::new(
        bundle,
        &case,
        profile_identity(),
        recorded.environment_digest(),
        recorded.dispatch_digest(),
    )
    .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;

    let success = match inferspec_runner::execute_reviewed(
        &runner,
        &allowlist,
        &options.reviewed_executable,
        bundle,
    ) {
        Ok(success) => success,
        Err(ReviewedExecutionFailure::NotReviewed) => {
            return no_verdict(
                options,
                fixture_id,
                ReplayNoVerdict::ExecutableNotReviewed,
                context,
            );
        }
        Err(ReviewedExecutionFailure::Run(inferspec_runner::RunFailure::Fixture)) => {
            return no_verdict(
                options,
                fixture_id,
                ReplayNoVerdict::FixtureReverifyFailed,
                context,
            );
        }
        Err(ReviewedExecutionFailure::Run(failure)) => {
            return no_verdict(
                options,
                fixture_id,
                ReplayNoVerdict::RunFailure {
                    category: map_run_failure(&failure),
                },
                context,
            );
        }
    };
    if success.fixture_id() != fixture_id {
        return no_verdict(
            options,
            fixture_id,
            ReplayNoVerdict::FixtureReverifyFailed,
            context,
        );
    }

    let run = match normalizer.normalize(&success) {
        Ok(run) => run,
        Err(NormalizeError::Extent | NormalizeError::Inventory) => {
            return no_verdict(
                options,
                fixture_id,
                ReplayNoVerdict::PartialCanonicalOutput,
                context,
            );
        }
        Err(error) => {
            return no_verdict(
                options,
                fixture_id,
                ReplayNoVerdict::NormalizationFailed {
                    category: map_normalize_error(error),
                },
                context,
            );
        }
    };

    let run_id: RunId = run.run_id();
    ReplayResult::success(
        fixture_id,
        options.reviewed_executable.clone(),
        run_id,
        context,
    )
    .map_err(|error| ReplayError::RunnerInternal(error.to_string()))
}

/// Maps a runner failure to its closed replay category.
fn map_run_failure(failure: &inferspec_runner::RunFailure) -> ReplayRunCategory {
    use inferspec_runner::RunFailure;
    match failure {
        RunFailure::Spawn => ReplayRunCategory::Spawn,
        RunFailure::ContainmentUnavailable { .. } => ReplayRunCategory::ContainmentUnavailable,
        RunFailure::Timeout => ReplayRunCategory::Timeout,
        RunFailure::OutputLimit { .. } => ReplayRunCategory::OutputLimit,
        RunFailure::TempLimit => ReplayRunCategory::TempLimit,
        RunFailure::Temp => ReplayRunCategory::Temp,
        RunFailure::Fixture => ReplayRunCategory::Fixture,
        RunFailure::Crash { .. } => ReplayRunCategory::Crash,
        RunFailure::Malformed => ReplayRunCategory::Malformed,
        RunFailure::Partial => ReplayRunCategory::Partial,
        RunFailure::Adapter { .. } => ReplayRunCategory::Adapter,
        RunFailure::Blob => ReplayRunCategory::Blob,
        RunFailure::Cleanup => ReplayRunCategory::Cleanup,
    }
}

/// Maps a normalize error to its closed replay category.
fn map_normalize_error(error: NormalizeError) -> ReplayNormalizeCategory {
    match error {
        NormalizeError::Extent => ReplayNormalizeCategory::Extent,
        NormalizeError::Inventory => ReplayNormalizeCategory::Inventory,
        NormalizeError::Fixture => ReplayNormalizeCategory::CaseResolution,
        _ => ReplayNormalizeCategory::Other,
    }
}

/// Reconstructs the case spec from the verified bundle's control documents.
fn case_spec(bundle: &inferspec_fixture::FixtureBundle) -> Result<CaseSpec, ReplayError> {
    let config = std::fs::read(bundle.path().join(CONFIG_JSON))
        .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;
    let scenario = std::fs::read(bundle.path().join(SCENARIO_CANONICAL_JSON))
        .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;
    let model = canonical_json::from_slice::<ModelSpec>(&config)
        .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;
    let scenario = canonical_json::from_slice::<ScenarioSpec>(&scenario)
        .map_err(|error| ReplayError::RunnerInternal(error.to_string()))?;
    CaseSpec::new(model, scenario).map_err(|error| ReplayError::RunnerInternal(error.to_string()))
}
