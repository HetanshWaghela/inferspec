//! `InferSpec` command-line entry point.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::ExitCode;

use inferspec_fixture::FixtureStore;
use inferspec_gen::{GENERATOR_VERSION, Generator, RNG_ALGORITHM, materialize};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, ValidationCode};
use serde::Serialize;

const NO_CLAIMS_LINE: &str = "InferSpec proof phase: no conformance claims are available yet";
const USAGE: &str = "usage: inferspec [generate --count <N> --seed <SEED> --store <PATH>]";
const GENERATE_USAGE: &str = "usage: inferspec generate --count <N> --seed <SEED> --store <PATH>";
const CAMPAIGN_SUMMARY_SCHEMA: &str = "inferspec.generation-campaign";
const CAMPAIGN_SUMMARY_VERSION: u32 = 0;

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

fn parse_generate_options(arguments: &[OsString]) -> Result<GenerateOptions, ()> {
    let mut count = None::<u64>;
    let mut base_seed = None::<u64>;
    let mut store = None::<PathBuf>;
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

    Ok(GenerateOptions {
        count,
        base_seed,
        store: store.ok_or(())?,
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

fn ensure_store_outside_workspace(store: &Path) -> io::Result<()> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| io::Error::other("workspace root is unavailable"))?;
    let workspace = fs::canonicalize(workspace)?;
    let requested = normalize_absolute(&std::path::absolute(store)?);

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
    let resolved = normalize_absolute(&canonical_ancestor.join(remainder));
    if resolved.starts_with(&workspace) || resolved.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "store must be a dedicated path outside the source workspace",
        ));
    }
    Ok(())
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
    use super::{ValidationCode, corpus_identity, validation_code_name};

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
}
