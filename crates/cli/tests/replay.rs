//! Hermetic integration tests for `inferspec replay` (WP-06).
//!
//! These tests exercise every closed replay no-verdict mode plus two
//! successful replays whose normalized run ids are compared for equality.
//! They spawn the `inferspec` binary against a private fixture store and the
//! frozen scalar reference adapter binary; no network or shared state is
//! touched.

use std::path::PathBuf;
use std::process::Command;

use inferspec_fixture::{FixtureSources, FixtureStore};
use inferspec_gen::{Generator, materialize};
use inferspec_schema::canonical_json;
use inferspec_schema::{FixtureId, ReplayNoVerdict, ReplayOutcome, ReplayResult};
use serde_json::Value;

/// The `inferspec` CLI binary under test.
fn inferspec_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_inferspec"))
}

/// The frozen scalar reference adapter binary, the only reviewed executable.
///
/// The adapter is a dev-dependency bin built into the same target directory
/// as the `inferspec` CLI binary, so it is located next to it.
fn reference_adapter_bin() -> PathBuf {
    let inferspec = inferspec_bin();
    inferspec
        .parent()
        .expect("inferspec bin has a parent directory")
        .join("inferspec-reference-adapter")
}

/// Runs `inferspec replay` against `store` for `fixture_id` using `executable`.
fn run_replay(
    store: &std::path::Path,
    fixture_id: &str,
    executable: &std::path::Path,
) -> (bool, Vec<u8>, Vec<u8>) {
    let output = Command::new(inferspec_bin())
        .arg("replay")
        .arg("--store")
        .arg(store)
        .arg("--fixture")
        .arg(fixture_id)
        .arg("--reviewed-executable")
        .arg(executable)
        .output()
        .expect("inferspec replay spawns");
    (output.status.success(), output.stdout, output.stderr)
}

/// Staging file names written by [`inferspec_gen::materialize`].
const MODEL_SAFETENSORS: &str = "model.safetensors";
const CONFIG_JSON: &str = "config.json";
const TOKENIZER_JSON: &str = "tokenizer.json";
const WEIGHTS_BIN: &str = "weights.bin";

/// Generates and stages one fixture, returning the staging dir, the store
/// directory, and the canonical scenario bytes.
fn stage_fixture(
    root: &std::path::Path,
    seed: u64,
) -> (tempfile::TempDir, std::path::PathBuf, Vec<u8>) {
    let staging = tempfile::tempdir_in(root).expect("staging temp dir");
    let fixture = Generator::new().generate(seed);
    // `materialize` writes the control documents into `staging.path()`; the
    // returned `FixtureSources` references the same files, so we can rebuild
    // sources with an alternate provenance slot from these known paths.
    let _ = materialize(&fixture, staging.path()).expect("materialize");
    let scenario = canonical_json::to_vec(fixture.scenario()).expect("scenario canonical");
    let store_dir = root.join("store");
    (staging, store_dir, scenario)
}

/// Builds `FixtureSources` from a staging dir with a chosen provenance slot.
fn sources_from_staging(
    staging: &std::path::Path,
    scenario: Vec<u8>,
    provenance: Vec<u8>,
) -> FixtureSources {
    FixtureSources::new(
        staging.join(MODEL_SAFETENSORS),
        staging.join(CONFIG_JSON),
        staging.join(TOKENIZER_JSON),
        scenario,
        staging.join(WEIGHTS_BIN),
        provenance,
    )
}

/// Builds the canonical bytes of a strict v0 provenance with an arbitrary
/// reviewed profile. The generation identity and required pins are fixed
/// all-unavailable values that satisfy the strict v0 contract; only the
/// reviewed profile varies between fixtures.
fn strict_provenance_with_profile(profile: &str) -> Vec<u8> {
    let unavailable = serde_json::json!({
        "state": "unavailable",
        "reason": "not_audited",
    });
    let generation = serde_json::json!({
        "kind": "seeded_choice_sequence",
        "version": 0,
        "identity": "0000000000000000000000000000000000000000000000000000000000000000",
    });
    let value = serde_json::json!({
        "schema": "inferspec.execution-provenance",
        "version": 0,
        "generation": generation,
        "reviewed_profile": profile,
        "required": {
            "batch_ubatch": unavailable,
            "threads_affinity": unavailable,
            "rust_isa": unavailable,
            "native_build": unavailable,
            "runtime_dispatch": unavailable,
            "floating_point": unavailable,
            "attention": unavailable,
            "sampling": unavailable
        },
        "advisory": {
            "labels": {
                "fixture_purpose": "replay_test"
            }
        }
    });
    canonical_json::to_vec(&value).expect("canonical")
}

/// Publishes one generated fixture with strict v0 `reference.scalar.v0`
/// provenance and returns the root guard and fixture id.
fn publish_reference_fixture() -> (tempfile::TempDir, FixtureId) {
    let root = tempfile::tempdir().expect("root temp dir");
    let (staging, store_dir, scenario) = stage_fixture(root.path(), 7);
    let provenance = strict_provenance_with_profile("reference.scalar.v0");
    let sources = sources_from_staging(staging.path(), scenario, provenance);
    let store = FixtureStore::new(&store_dir).expect("store");
    let handle = store.publish(&sources).expect("publish");
    let id = handle.id();
    std::mem::drop(store);
    (root, id)
}

/// Publishes one generated fixture whose provenance slot is a legacy
/// (non-strict-v0) document, so `execution_provenance()` fails to parse.
fn publish_legacy_provenance_fixture() -> (tempfile::TempDir, FixtureId) {
    let root = tempfile::tempdir().expect("root temp dir");
    let (staging, store_dir, scenario) = stage_fixture(root.path(), 11);
    let legacy = br#"{"generator":"legacy","version":0}"#.to_vec();
    let sources = sources_from_staging(staging.path(), scenario, legacy);
    let store = FixtureStore::new(&store_dir).expect("store");
    let handle = store.publish(&sources).expect("publish");
    let id = handle.id();
    std::mem::drop(store);
    (root, id)
}

/// Publishes one generated fixture with a strict v0 provenance whose reviewed
/// profile is not `reference.scalar.v0` (a profile mismatch).
fn publish_mismatched_profile_fixture() -> (tempfile::TempDir, FixtureId) {
    let root = tempfile::tempdir().expect("root temp dir");
    let (staging, store_dir, scenario) = stage_fixture(root.path(), 13);
    let provenance = strict_provenance_with_profile("other.profile.v0");
    let sources = sources_from_staging(staging.path(), scenario, provenance);
    let store = FixtureStore::new(&store_dir).expect("store");
    let handle = store.publish(&sources).expect("publish");
    let id = handle.id();
    std::mem::drop(store);
    (root, id)
}

/// Parses a `ReplayResult` carrier from CLI stdout.
fn parse_result(stdout: &[u8]) -> ReplayResult {
    let value: Value = serde_json::from_slice(stdout).expect("stdout is json");
    let canonical = canonical_json::to_vec(&value).expect("re-canonicalize");
    ReplayResult::from_canonical_json(&canonical).expect("replay result carrier")
}

#[test]
fn two_successful_replays_produce_equal_run_ids() {
    let (root, fixture_id) = publish_reference_fixture();
    let store = root.path().join("store");
    let adapter = reference_adapter_bin();
    let id_str = fixture_id.to_string();

    let (ok, first_out, _) = run_replay(&store, &id_str, &adapter);
    assert!(ok, "first replay exits 0");
    let first = parse_result(&first_out);
    let (ok, second_out, _) = run_replay(&store, &id_str, &adapter);
    assert!(ok, "second replay exits 0");
    let second = parse_result(&second_out);

    let first_success = first.outcome().as_success().expect("first replay succeeds");
    let second_success = second
        .outcome()
        .as_success()
        .expect("second replay succeeds");
    assert_eq!(
        first_success.run_id(),
        second_success.run_id(),
        "run ids match"
    );
    assert_eq!(first.fixture_id(), &fixture_id);
    assert_eq!(second.fixture_id(), &fixture_id);
}

#[test]
fn malformed_provenance_is_a_no_verdict() {
    let (root, fixture_id) = publish_legacy_provenance_fixture();
    let store = root.path().join("store");
    let adapter = reference_adapter_bin();
    let (ok, out, _) = run_replay(&store, &fixture_id.to_string(), &adapter);
    assert!(ok, "malformed provenance is a no-verdict, not a CLI error");
    let result = parse_result(&out);
    let reason = result
        .outcome()
        .as_no_verdict()
        .expect("malformed provenance yields a no-verdict");
    assert_eq!(
        reason,
        &ReplayNoVerdict::FixtureUnadmitted {
            category: inferspec_schema::FixtureAdmissionCategory::MalformedProvenance,
        }
    );
}

#[test]
fn profile_mismatch_is_a_no_verdict() {
    let (root, fixture_id) = publish_mismatched_profile_fixture();
    let store = root.path().join("store");
    let adapter = reference_adapter_bin();
    let (ok, out, _) = run_replay(&store, &fixture_id.to_string(), &adapter);
    assert!(ok, "profile mismatch is a no-verdict, not a CLI error");
    let result = parse_result(&out);
    let reason = result
        .outcome()
        .as_no_verdict()
        .expect("profile mismatch yields a no-verdict");
    assert_eq!(
        reason,
        &ReplayNoVerdict::FixtureUnadmitted {
            category: inferspec_schema::FixtureAdmissionCategory::ProfileMismatch,
        }
    );
}

#[test]
fn unreviewed_executable_is_a_no_verdict() {
    let (root, fixture_id) = publish_reference_fixture();
    let store = root.path().join("store");
    // A different absolute path is not the allowlisted executable, so the
    // allowlist refuses to admit it.
    let other = std::env::current_exe().expect("test exe");
    let (ok, out, _) = run_replay(&store, &fixture_id.to_string(), &other);
    assert!(ok, "unreviewed executable is a no-verdict, not a CLI error");
    let result = parse_result(&out);
    let reason = result
        .outcome()
        .as_no_verdict()
        .expect("unreviewed executable yields a no-verdict");
    assert_eq!(reason, &ReplayNoVerdict::ExecutableNotReviewed);
}

#[test]
fn missing_fixture_aborts_the_cli() {
    let root = tempfile::tempdir().expect("root temp dir");
    let store = FixtureStore::new(root.path().join("store")).expect("store");
    let adapter = reference_adapter_bin();
    std::mem::drop(store);
    let bogus = "0000000000000000000000000000000000000000000000000000000000000000";
    let (ok, _, err) = run_replay(&root.path().join("store"), bogus, &adapter);
    assert!(!ok, "missing fixture must not exit 0");
    let message = String::from_utf8(err).expect("stderr utf8");
    assert!(message.contains("fixture open failed"), "stderr: {message}");
}

#[test]
fn replay_result_carrier_is_schema_valid() {
    let (root, fixture_id) = publish_reference_fixture();
    let store = root.path().join("store");
    let adapter = reference_adapter_bin();
    let (ok, out, _) = run_replay(&store, &fixture_id.to_string(), &adapter);
    assert!(ok, "replay exits 0");
    let result = parse_result(&out);
    // Round-trips through canonical JSON and rejects injected verdict fields.
    let json = result.to_canonical_json().expect("serialize");
    let restored = ReplayResult::from_canonical_json(&json).expect("round-trip");
    assert_eq!(result, restored);
    let mut injected = String::from_utf8(json).expect("utf8");
    injected = injected.replace(
        "\"schema_version\"",
        "\"verdict\":\"pass\",\"schema_version\"",
    );
    assert!(ReplayResult::from_canonical_json(injected.as_bytes()).is_err());
    assert!(matches!(restored.outcome(), ReplayOutcome::Success(_)));
}
