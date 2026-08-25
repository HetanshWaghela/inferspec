//! `InferSpec` command-line entry point.

mod calibration;
mod replay;

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use inferspec_fixture::{FixtureBundle, FixtureStore};
use inferspec_gen::{GENERATOR_VERSION, Generator, RNG_ALGORITHM, materialize};
use inferspec_ground_truth::derive_ground_truth_campaign;
use inferspec_schema::canonical_json;
use inferspec_schema::{
    BlobDigest, GroundTruthCampaignSpec, GroundTruthSpec, SemanticFaultKind, ValidationCode,
};
use serde::Serialize;

const NO_CLAIMS_LINE: &str = "InferSpec proof phase: no conformance claims are available yet";
const USAGE: &str = "usage: inferspec [generate --count <N> --seed <SEED> --store <PATH> | ground-truth --count <N> --seed <SEED> --store <PATH> --artifacts <PATH> | verify-ground-truth --artifacts <PATH>]";
const GENERATE_USAGE: &str = "usage: inferspec generate --count <N> --seed <SEED> --store <PATH>";
const GROUND_TRUTH_USAGE: &str =
    "usage: inferspec ground-truth --count <N> --seed <SEED> --store <PATH> --artifacts <PATH>";
const VERIFY_GROUND_TRUTH_USAGE: &str = "usage: inferspec verify-ground-truth --artifacts <PATH>";
const CAMPAIGN_SUMMARY_SCHEMA: &str = "inferspec.generation-campaign";
const CAMPAIGN_SUMMARY_VERSION: u32 = 0;

/// Maximum bytes admitted for the detached campaign manifest verifier.
const VERIFY_MANIFEST_MAX_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum bytes admitted for each detached ground-truth artifact.
const VERIFY_ARTIFACT_MAX_BYTES: u64 = 64 * 1024;

// Keep the filename order local to the CLI until the schema exposes its
// closed campaign-kind list. The order is part of the v0 artifact contract.
const GROUND_TRUTH_FAULT_KINDS: [SemanticFaultKind; 5] = [
    SemanticFaultKind::RopePosition,
    SemanticFaultKind::WeightTransposition,
    SemanticFaultKind::KvKeyPositionAdvance,
    SemanticFaultKind::MlpOutputContributionOmission,
    SemanticFaultKind::AttentionSelfOnlyMask,
];

/// Gate-A-oriented campaign cap. Keeping this bound explicit prevents an
/// accidental unbounded campaign from exhausting local disk or memory.
const MAX_GENERATE_COUNT: u64 = 1_000;

/// Domain tag for the aggregate identity of one published fixture corpus.
const CORPUS_IDENTITY_DOMAIN: &[u8] = b"inferspec.corpus.identity.v0\0";

fn main() -> ExitCode {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    match arguments.first() {
        None => {
            println!("{NO_CLAIMS_LINE}");
            ExitCode::SUCCESS
        }
        Some(command) if command == OsStr::new("generate") => run_generate(&arguments[1..]),
        Some(command) if command == OsStr::new("ground-truth") => run_ground_truth(&arguments[1..]),
        Some(command) if command == OsStr::new("verify-ground-truth") => {
            run_verify_ground_truth(&arguments[1..])
        }
        Some(command) if command == OsStr::new("calibration-collect") => {
            calibration::run_calibration_collect_cli(&arguments[1..])
        }
        Some(command) if command == OsStr::new("replay") => replay::run_replay_cli(&arguments[1..]),
        Some(_) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// One typed per-fixture structural failure recorded in the campaign summary.
#[derive(Debug, Serialize)]
struct FailureRecord {
    /// Seed of the fixture that failed structural validation.
    seed: String,
    /// Stable schema path at which validation failed.
    path: String,
    /// Stable schema validation code.
    code: String,
}

/// The canonical, descriptive campaign summary document.
#[derive(Debug, Serialize)]
struct CampaignSummary {
    /// Stable schema identifier for this descriptive summary.
    schema: &'static str,
    /// Schema version.
    version: u32,
    /// Generator format version.
    generator_version: u32,
    /// Pinned random-number generator algorithm.
    rng_algorithm: &'static str,
    /// User-provided campaign seed, encoded as decimal text for all `u64`s.
    base_seed: String,
    /// Checked derivation of each fixture seed from the base seed.
    seed_derivation: &'static str,
    /// Number of requested fixture attempts.
    attempted: u64,
    /// Number of attempts passing structural validation.
    structurally_valid: u64,
    /// Number of successful publications; intentionally separate from identity
    /// cardinality because publication may reuse an existing content identity.
    published: u64,
    /// Number of distinct published fixture identities.
    unique_fixtures: u64,
    /// Domain-separated identity over the ordered published fixture IDs,
    /// including multiplicity.
    corpus_identity: String,
    /// Deterministically sorted structural validation failures.
    failures: Vec<FailureRecord>,
}

struct GenerateOptions {
    count: u64,
    base_seed: u64,
    store: PathBuf,
}

struct GroundTruthOptions {
    count: u64,
    base_seed: u64,
    store: PathBuf,
    artifacts: PathBuf,
}

struct VerifyGroundTruthOptions {
    artifacts: PathBuf,
}

struct ParsedCampaignOptions {
    count: u64,
    base_seed: u64,
    store: PathBuf,
    artifacts: Option<PathBuf>,
}

fn run_generate(arguments: &[OsString]) -> ExitCode {
    let Ok(options) = parse_generate_options(arguments) else {
        eprintln!("{GENERATE_USAGE}");
        return ExitCode::from(2);
    };

    match campaign(&options) {
        Ok(summary_bytes) => {
            let stdout = std::io::stdout();
            let mut stdout = stdout.lock();
            if let Err(error) = stdout
                .write_all(&summary_bytes)
                .and_then(|()| stdout.flush())
            {
                eprintln!("summary write failed: {error}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("campaign failed: {error}");
            ExitCode::from(1)
        }
    }
}

fn run_ground_truth(arguments: &[OsString]) -> ExitCode {
    let Ok(options) = parse_ground_truth_options(arguments) else {
        eprintln!("{GROUND_TRUTH_USAGE}");
        return ExitCode::from(2);
    };

    match ground_truth_campaign(&options) {
        Ok(manifest_bytes) => {
            let stdout = std::io::stdout();
            let mut stdout = stdout.lock();
            if let Err(error) = stdout
                .write_all(&manifest_bytes)
                .and_then(|()| stdout.flush())
            {
                eprintln!("ground-truth manifest write failed: {error}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("ground-truth campaign failed: {error}");
            ExitCode::from(1)
        }
    }
}

fn run_verify_ground_truth(arguments: &[OsString]) -> ExitCode {
    let Ok(options) = parse_verify_ground_truth_options(arguments) else {
        eprintln!("{VERIFY_GROUND_TRUTH_USAGE}");
        return ExitCode::from(2);
    };

    match verify_ground_truth_artifacts(&options.artifacts) {
        Ok(manifest_bytes) => {
            let stdout = std::io::stdout();
            let mut stdout = stdout.lock();
            if let Err(error) = stdout
                .write_all(&manifest_bytes)
                .and_then(|()| stdout.flush())
            {
                eprintln!("ground-truth verification output failed: {error}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("ground-truth verification failed: {error}");
            ExitCode::from(1)
        }
    }
}

fn parse_generate_options(arguments: &[OsString]) -> Result<GenerateOptions, ()> {
    let options = parse_campaign_options(arguments, false)?;
    Ok(GenerateOptions {
        count: options.count,
        base_seed: options.base_seed,
        store: options.store,
    })
}

fn parse_ground_truth_options(arguments: &[OsString]) -> Result<GroundTruthOptions, ()> {
    let options = parse_campaign_options(arguments, true)?;
    Ok(GroundTruthOptions {
        count: options.count,
        base_seed: options.base_seed,
        store: options.store,
        artifacts: options.artifacts.ok_or(())?,
    })
}

fn parse_verify_ground_truth_options(
    arguments: &[OsString],
) -> Result<VerifyGroundTruthOptions, ()> {
    if arguments.len() != 2 || arguments[0] != OsStr::new("--artifacts") {
        return Err(());
    }
    if arguments[1] == OsStr::new("") {
        return Err(());
    }
    Ok(VerifyGroundTruthOptions {
        artifacts: PathBuf::from(&arguments[1]),
    })
}

fn parse_campaign_options(
    arguments: &[OsString],
    require_artifacts: bool,
) -> Result<ParsedCampaignOptions, ()> {
    let mut count = None::<u64>;
    let mut base_seed = None::<u64>;
    let mut store = None::<PathBuf>;
    let mut artifacts = None::<PathBuf>;
    let mut index = 0_usize;

    while index < arguments.len() {
        let flag = arguments.get(index).ok_or(())?.to_str().ok_or(())?;
        let value = arguments.get(index + 1).ok_or(())?;
        match flag {
            "--count" => {
                if count.is_some() {
                    return Err(());
                }
                let value = value.to_str().ok_or(())?;
                count = Some(parse_decimal_u64(value)?);
            }
            "--seed" => {
                if base_seed.is_some() {
                    return Err(());
                }
                let value = value.to_str().ok_or(())?;
                base_seed = Some(parse_decimal_u64(value)?);
            }
            "--store" => {
                if store.is_some() || value == OsStr::new("") {
                    return Err(());
                }
                store = Some(PathBuf::from(value));
            }
            "--artifacts" if require_artifacts => {
                if artifacts.is_some() || value == OsStr::new("") {
                    return Err(());
                }
                artifacts = Some(PathBuf::from(value));
            }
            _ => return Err(()),
        }
        index += 2;
    }

    let count = count.ok_or(())?;
    let base_seed = base_seed.ok_or(())?;
    if !(1..=MAX_GENERATE_COUNT).contains(&count) {
        return Err(());
    }
    // The campaign seed sequence is inclusive of base_seed + count - 1. Do
    // this check before touching the store so overflow is a usage failure and
    // never wraps into a different campaign.
    base_seed.checked_add(count - 1).ok_or(())?;

    if require_artifacts != artifacts.is_some() {
        return Err(());
    }

    Ok(ParsedCampaignOptions {
        count,
        base_seed,
        store: store.ok_or(())?,
        artifacts,
    })
}

fn parse_decimal_u64(value: &str) -> Result<u64, ()> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(());
    }
    value.parse().map_err(|_| ())
}

fn campaign(options: &GenerateOptions) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    ensure_store_outside_workspace(&options.store)?;
    let store = FixtureStore::new(options.store.clone())?;
    let generator = Generator::new();
    let mut failures = Vec::<(u64, String, String)>::new();
    let mut fixture_ids = Vec::<[u8; 32]>::with_capacity(usize::try_from(options.count)?);
    let mut unique_fixture_ids = BTreeSet::<[u8; 32]>::new();
    let mut structurally_valid = 0_u64;
    let mut published = 0_u64;

    // `materialize` overwrites these fixed names on every iteration, and the
    // store publishes/copies them before the next iteration. One scratch
    // directory therefore keeps campaign storage bounded independently of N.
    let staging = tempfile::tempdir()?;
    for index in 0..options.count {
        let fixture_seed = options
            .base_seed
            .checked_add(index)
            .ok_or_else(|| std::io::Error::other("fixture seed range overflowed"))?;
        let fixture = generator.generate(fixture_seed);
        if let Err(errors) = fixture.case_spec() {
            for error in errors.iter() {
                failures.push((
                    fixture_seed,
                    error.path().to_owned(),
                    validation_code_name(error.code()).to_owned(),
                ));
            }
            continue;
        }
        structurally_valid += 1;

        let sources = materialize(&fixture, staging.path())?;
        let handle = store.publish(&sources)?;
        published += 1;
        let fixture_id = *handle.id().as_bytes();
        fixture_ids.push(fixture_id);
        unique_fixture_ids.insert(fixture_id);
    }

    failures.sort();
    let failures = failures
        .into_iter()
        .map(|(seed, path, code)| FailureRecord {
            seed: seed.to_string(),
            path,
            code,
        })
        .collect();
    let unique_fixtures = u64::try_from(unique_fixture_ids.len())?;
    let summary = CampaignSummary {
        schema: CAMPAIGN_SUMMARY_SCHEMA,
        version: CAMPAIGN_SUMMARY_VERSION,
        generator_version: GENERATOR_VERSION,
        rng_algorithm: RNG_ALGORITHM,
        base_seed: options.base_seed.to_string(),
        seed_derivation: "base_seed + index (checked)",
        attempted: options.count,
        structurally_valid,
        published,
        unique_fixtures,
        corpus_identity: corpus_identity(&fixture_ids),
        failures,
    };
    Ok(canonical_json::to_vec(&summary)?)
}

fn ground_truth_campaign(
    options: &GroundTruthOptions,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (store_path, artifacts_path) =
        ensure_ground_truth_paths(&options.store, &options.artifacts)?;
    let store = FixtureStore::new(store_path)?;
    let generator = Generator::new();
    let staging = tempfile::tempdir()?;
    let mut fixtures = Vec::<(u64, FixtureBundle)>::with_capacity(usize::try_from(options.count)?);

    for index in 0..options.count {
        let fixture_seed = options
            .base_seed
            .checked_add(index)
            .ok_or_else(|| std::io::Error::other("fixture seed range overflowed"))?;
        let fixture = generator.generate(fixture_seed);
        let sources = materialize(&fixture, staging.path())?;
        let handle = store.publish(&sources)?;
        let bundle = FixtureBundle::open(handle.path())?;
        fixtures.push((fixture_seed, bundle));
    }

    let campaign = derive_ground_truth_campaign(&fixtures)?;
    let manifest_bytes = campaign.manifest().canonical_json()?;
    persist_ground_truth_artifacts(&artifacts_path, &manifest_bytes, &campaign)?;
    Ok(manifest_bytes)
}

/// Verifies one already-published ground-truth artifact tree without loading
/// the fixture store or replaying any fixture.
fn verify_ground_truth_artifacts(root: &Path) -> io::Result<Vec<u8>> {
    // `symlink_metadata` is deliberate throughout this inventory walk: this
    // is trusted-workflow integrity checking, not same-UID adversarial
    // filesystem race isolation. The verifier rejects symlinks present when
    // each path is inspected and bounds all file reads below.
    require_directory(root, "artifact root")?;
    verify_root_inventory(root)?;

    let manifest_path = root.join("manifest.canonical.json");
    let manifest_bytes = read_bounded_regular_file(
        &manifest_path,
        VERIFY_MANIFEST_MAX_BYTES,
        "manifest.canonical.json",
    )?;
    let manifest = GroundTruthCampaignSpec::from_canonical_json(&manifest_bytes)
        .map_err(|error| io::Error::other(format!("manifest is invalid: {error}")))?;

    let detached = verify_detached_artifact_inventory(root, &manifest)?;
    manifest
        .verify_artifacts(&detached)
        .map_err(|error| io::Error::other(format!("artifact binding failed: {error}")))?;

    Ok(manifest_bytes)
}

fn verify_root_inventory(root: &Path) -> io::Result<()> {
    let mut manifest_seen = false;
    let mut artifacts_seen = false;
    for entry in fs::read_dir(root)
        .map_err(|error| io::Error::other(format!("cannot read artifact root: {error}")))?
    {
        let entry = entry
            .map_err(|error| io::Error::other(format!("cannot inspect artifact root: {error}")))?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            io::Error::other(format!(
                "cannot inspect root entry {}: {error}",
                path.display()
            ))
        })?;
        if metadata.file_type().is_symlink() {
            return Err(io::Error::other(format!(
                "root entry {} must not be a symlink",
                path.display()
            )));
        }
        match entry.file_name().as_os_str() {
            name if name == OsStr::new("manifest.canonical.json") => {
                if manifest_seen {
                    return Err(io::Error::other(
                        "artifact root contains duplicate manifest.canonical.json",
                    ));
                }
                manifest_seen = true;
                if !metadata.file_type().is_file() {
                    return Err(io::Error::other(
                        "manifest.canonical.json must be a regular file",
                    ));
                }
            }
            name if name == OsStr::new("artifacts") => {
                if artifacts_seen {
                    return Err(io::Error::other(
                        "artifact root contains duplicate artifacts directory",
                    ));
                }
                artifacts_seen = true;
                if !metadata.file_type().is_dir() {
                    return Err(io::Error::other("artifacts must be a directory"));
                }
            }
            _ => {
                return Err(io::Error::other(format!(
                    "artifact root contains unexpected entry {}",
                    path.display()
                )));
            }
        }
    }
    if !manifest_seen {
        return Err(io::Error::other(
            "artifact root is missing manifest.canonical.json",
        ));
    }
    if !artifacts_seen {
        return Err(io::Error::other(
            "artifact root is missing artifacts directory",
        ));
    }
    Ok(())
}

fn verify_detached_artifact_inventory(
    root: &Path,
    manifest: &GroundTruthCampaignSpec,
) -> io::Result<Vec<Vec<GroundTruthSpec>>> {
    let artifacts_root = root.join("artifacts");
    require_directory(&artifacts_root, "artifacts")?;

    let expected_ordinals: BTreeSet<OsString> = (0..manifest.entries().len())
        .map(|ordinal| OsString::from(format!("{ordinal:04}")))
        .collect();
    for entry in fs::read_dir(&artifacts_root)
        .map_err(|error| io::Error::other(format!("cannot read artifacts directory: {error}")))?
    {
        let entry = entry.map_err(|error| {
            io::Error::other(format!("cannot inspect artifacts directory: {error}"))
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            io::Error::other(format!(
                "cannot inspect ordinal entry {}: {error}",
                path.display()
            ))
        })?;
        if metadata.file_type().is_symlink() {
            return Err(io::Error::other(format!(
                "ordinal entry {} must not be a symlink",
                path.display()
            )));
        }
        if !expected_ordinals.contains(&entry.file_name()) {
            return Err(io::Error::other(format!(
                "artifacts directory contains unexpected entry {}",
                path.display()
            )));
        }
        if !metadata.file_type().is_dir() {
            return Err(io::Error::other(format!(
                "ordinal entry {} must be a directory",
                path.display()
            )));
        }
    }

    let mut detached = Vec::with_capacity(manifest.entries().len());
    for ordinal in 0..manifest.entries().len() {
        let ordinal_directory = artifacts_root.join(format!("{ordinal:04}"));
        require_directory(&ordinal_directory, &format!("ordinal {ordinal}"))?;
        detached.push(verify_ordinal_artifacts(&ordinal_directory, ordinal)?);
    }
    Ok(detached)
}

fn verify_ordinal_artifacts(directory: &Path, ordinal: usize) -> io::Result<Vec<GroundTruthSpec>> {
    let expected_names: BTreeSet<OsString> = GROUND_TRUTH_FAULT_KINDS
        .into_iter()
        .map(|kind| OsString::from(format!("{}.canonical.json", kind.as_str())))
        .collect();
    for entry in fs::read_dir(directory).map_err(|error| {
        io::Error::other(format!("cannot read ordinal {ordinal} directory: {error}"))
    })? {
        let entry = entry.map_err(|error| {
            io::Error::other(format!(
                "cannot inspect ordinal {ordinal} directory: {error}"
            ))
        })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            io::Error::other(format!(
                "cannot inspect artifact {}: {error}",
                path.display()
            ))
        })?;
        if metadata.file_type().is_symlink() {
            return Err(io::Error::other(format!(
                "artifact {} must not be a symlink",
                path.display()
            )));
        }
        if !expected_names.contains(&entry.file_name()) {
            return Err(io::Error::other(format!(
                "ordinal {ordinal} contains unexpected entry {}",
                path.display()
            )));
        }
        if !metadata.file_type().is_file() {
            return Err(io::Error::other(format!(
                "artifact {} must be a regular file",
                path.display()
            )));
        }
    }

    let mut detached = Vec::with_capacity(GROUND_TRUTH_FAULT_KINDS.len());
    for kind in GROUND_TRUTH_FAULT_KINDS {
        let filename = format!("{}.canonical.json", kind.as_str());
        let path = directory.join(&filename);
        let bytes = read_bounded_regular_file(
            &path,
            VERIFY_ARTIFACT_MAX_BYTES,
            &format!("ordinal {ordinal} artifact {filename}"),
        )?;
        let artifact = GroundTruthSpec::from_canonical_json(&bytes).map_err(|error| {
            io::Error::other(format!(
                "ordinal {ordinal} artifact {filename} is invalid: {error}"
            ))
        })?;
        detached.push(artifact);
    }
    Ok(detached)
}

fn require_directory(path: &Path, label: &str) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| io::Error::other(format!("{label} is unavailable: {error}")))?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::other(format!("{label} must not be a symlink")));
    }
    if !metadata.file_type().is_dir() {
        return Err(io::Error::other(format!("{label} must be a directory")));
    }
    Ok(())
}

fn read_bounded_regular_file(path: &Path, limit: u64, label: &str) -> io::Result<Vec<u8>> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| io::Error::other(format!("{label} is unavailable: {error}")))?;
    if metadata.file_type().is_symlink() {
        return Err(io::Error::other(format!("{label} must not be a symlink")));
    }
    if !metadata.file_type().is_file() {
        return Err(io::Error::other(format!("{label} must be a regular file")));
    }
    if metadata.len() > limit {
        return Err(io::Error::other(format!(
            "{label} exceeds the {limit}-byte read limit"
        )));
    }

    let file = fs::File::open(path)
        .map_err(|error| io::Error::other(format!("{label} cannot be opened: {error}")))?;
    let capacity = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
    let mut bytes = Vec::with_capacity(capacity.min(usize::try_from(limit).unwrap_or(usize::MAX)));
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| io::Error::other(format!("{label} cannot be read: {error}")))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
        return Err(io::Error::other(format!(
            "{label} exceeds the {limit}-byte read limit"
        )));
    }
    Ok(bytes)
}

fn validation_code_name(code: ValidationCode) -> &'static str {
    match code {
        ValidationCode::Zero => "zero",
        ValidationCode::Empty => "empty",
        ValidationCode::NotDivisible => "not_divisible",
        ValidationCode::NotEven => "not_even",
        ValidationCode::OutOfRange => "out_of_range",
        ValidationCode::NonFinite => "non_finite",
        ValidationCode::Overflow => "overflow",
        ValidationCode::TokenOutOfVocabulary => "token_out_of_vocabulary",
        ValidationCode::ContextExceeded => "context_exceeded",
    }
}

fn corpus_identity(fixture_ids: &[[u8; 32]]) -> String {
    let mut input = Vec::with_capacity(
        CORPUS_IDENTITY_DOMAIN
            .len()
            .saturating_add(8)
            .saturating_add(fixture_ids.len().saturating_mul(32)),
    );
    input.extend_from_slice(CORPUS_IDENTITY_DOMAIN);
    input.extend_from_slice(
        &u64::try_from(fixture_ids.len())
            .expect("campaign cap fits u64")
            .to_le_bytes(),
    );
    for fixture_id in fixture_ids {
        input.extend_from_slice(fixture_id);
    }
    BlobDigest::digest(&input).to_string()
}

/// Validates both external roots before creating either one.
///
/// The artifact root is a single-use output target.  Fixture-store
/// publications are intentionally content-addressed and resumable, so they
/// may remain after a later generation, binding, or artifact-write failure;
/// no manifest/artifact tree is published until every derivation and write has
/// completed successfully.
fn ensure_ground_truth_paths(store: &Path, artifacts: &Path) -> io::Result<(PathBuf, PathBuf)> {
    let workspace = workspace_root()?;
    if path_exists(artifacts)? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "artifact output path already exists",
        ));
    }

    let store_resolved = resolve_path(store)?;
    let artifacts_resolved = resolve_path(artifacts)?;
    if store_resolved.starts_with(&workspace)
        || artifacts_resolved.starts_with(&workspace)
        || store_resolved.file_name().is_none()
        || artifacts_resolved.file_name().is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "store and artifacts must be dedicated paths outside the source workspace",
        ));
    }
    if paths_overlap(&store_resolved, &artifacts_resolved) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "fixture store and artifact output paths must not overlap",
        ));
    }
    Ok((store_resolved, artifacts_resolved))
}

fn persist_ground_truth_artifacts(
    artifacts: &Path,
    manifest_bytes: &[u8],
    campaign: &inferspec_ground_truth::DerivedGroundTruthCampaign,
) -> io::Result<()> {
    let parent = artifacts
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| io::Error::other("artifact output path has no parent"))?;
    fs::create_dir_all(parent)?;
    if path_exists(artifacts)? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "artifact output path already exists",
        ));
    }

    let staging = tempfile::Builder::new()
        .prefix(".ground-truth-artifacts-")
        .tempdir_in(parent)?;
    fs::write(
        staging.path().join("manifest.canonical.json"),
        manifest_bytes,
    )?;

    let artifact_root = staging.path().join("artifacts");
    for (ordinal, entry) in campaign.entries().iter().enumerate() {
        let ordinal_directory = artifact_root.join(format!("{ordinal:04}"));
        fs::create_dir_all(&ordinal_directory)?;
        for artifact in entry.artifacts() {
            let filename = format!("{}.canonical.json", artifact.fault().kind().as_str());
            let bytes = artifact
                .canonical_json()
                .map_err(|error| io::Error::other(error.to_string()))?;
            fs::write(ordinal_directory.join(filename), bytes)?;
        }
    }

    // Recheck for an actionable early error, then use a no-replace rename for
    // the actual publication. The latter closes the race in which another
    // writer creates the target between this check and the rename.
    if path_exists(artifacts)? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "artifact output path already exists",
        ));
    }
    let staging_path = staging.keep();
    match publish_directory_noclobber(&staging_path, artifacts) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = fs::remove_dir_all(&staging_path);
            Err(error)
        }
    }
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
fn publish_directory_noclobber(staging: &Path, destination: &Path) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};

    renameat_with(CWD, staging, CWD, destination, RenameFlags::NOREPLACE).map_err(io::Error::from)
}

// `std::fs::rename` fails rather than replacing an existing destination on
// Windows, so it already provides the required no-clobber contract there.
#[cfg(windows)]
fn publish_directory_noclobber(staging: &Path, destination: &Path) -> io::Result<()> {
    fs::rename(staging, destination)
}

// Other targets have no safe, portable primitive for atomically publishing a
// nonempty directory without replacement. Fail closed instead of falling back
// to POSIX rename semantics that may overwrite an existing empty directory.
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
fn publish_directory_noclobber(_staging: &Path, _destination: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomic no-clobber directory publication is unsupported on this platform",
    ))
}

fn path_exists(path: &Path) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

fn paths_overlap(left: &Path, right: &Path) -> bool {
    left == right || left.starts_with(right) || right.starts_with(left)
}

fn ensure_store_outside_workspace(store: &Path) -> io::Result<()> {
    let workspace = workspace_root()?;
    let resolved = resolve_path(store)?;
    if resolved.starts_with(&workspace) || resolved.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "store must be a dedicated path outside the source workspace",
        ));
    }
    Ok(())
}

fn workspace_root() -> io::Result<PathBuf> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| io::Error::other("workspace root is unavailable"))?;
    fs::canonicalize(workspace)
}

fn resolve_path(path: &Path) -> io::Result<PathBuf> {
    let requested = normalize_absolute(&std::path::absolute(path)?);
    let mut existing_ancestor = requested.as_path();
    while !existing_ancestor.exists() {
        existing_ancestor = existing_ancestor.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "store path has no existing ancestor",
            )
        })?;
    }
    let canonical_ancestor = fs::canonicalize(existing_ancestor)?;
    let remainder = requested
        .strip_prefix(existing_ancestor)
        .map_err(io::Error::other)?;
    Ok(normalize_absolute(&canonical_ancestor.join(remainder)))
}

fn normalize_absolute(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(Component::Normal(_))
                ) {
                    normalized.pop();
                }
            }
            Component::Normal(segment) => normalized.push(segment),
        }
    }
    normalized
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::{
        ValidationCode, corpus_identity, parse_ground_truth_options, publish_directory_noclobber,
        validation_code_name,
    };

    #[test]
    fn validation_code_names_are_stable_and_exhaustive() {
        let names = [
            (ValidationCode::Zero, "zero"),
            (ValidationCode::Empty, "empty"),
            (ValidationCode::NotDivisible, "not_divisible"),
            (ValidationCode::NotEven, "not_even"),
            (ValidationCode::OutOfRange, "out_of_range"),
            (ValidationCode::NonFinite, "non_finite"),
            (ValidationCode::Overflow, "overflow"),
            (
                ValidationCode::TokenOutOfVocabulary,
                "token_out_of_vocabulary",
            ),
            (ValidationCode::ContextExceeded, "context_exceeded"),
        ];
        for (code, expected) in names {
            assert_eq!(validation_code_name(code), expected);
        }
    }

    #[test]
    fn corpus_identity_binds_order_and_multiplicity() {
        let first = [1_u8; 32];
        let second = [2_u8; 32];
        assert_ne!(
            corpus_identity(&[first, second]),
            corpus_identity(&[second, first])
        );
        assert_ne!(corpus_identity(&[first]), corpus_identity(&[first, first]));
    }

    #[test]
    fn ground_truth_parser_accepts_the_bounded_count_without_executing() {
        let arguments = [
            OsString::from("--count"),
            OsString::from("1000"),
            OsString::from("--seed"),
            OsString::from("0"),
            OsString::from("--store"),
            OsString::from("external-store"),
            OsString::from("--artifacts"),
            OsString::from("external-artifacts"),
        ];
        let options = parse_ground_truth_options(&arguments).expect("count cap parses");
        assert_eq!(options.count, 1_000);
        assert_eq!(options.base_seed, 0);
        assert_eq!(options.store, PathBuf::from("external-store"));
        assert_eq!(options.artifacts, PathBuf::from("external-artifacts"));
    }

    #[test]
    fn artifact_publication_never_replaces_an_existing_directory() {
        let parent = tempfile::tempdir().expect("temporary publication parent");
        let staging = parent.path().join("staging");
        let destination = parent.path().join("destination");
        std::fs::create_dir(&staging).expect("staging directory");
        std::fs::write(staging.join("new"), b"new").expect("staged artifact");
        std::fs::create_dir(&destination).expect("destination directory");
        std::fs::write(destination.join("sentinel"), b"preserve").expect("destination sentinel");

        assert!(publish_directory_noclobber(&staging, &destination).is_err());
        assert_eq!(
            std::fs::read(destination.join("sentinel")).unwrap(),
            b"preserve"
        );
        assert_eq!(std::fs::read(staging.join("new")).unwrap(), b"new");
    }
}
