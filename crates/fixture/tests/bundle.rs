//! Acceptance tests for deterministic canonical fixture bundles.

use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;

use inferspec_fixture::{
    BundleError, FixtureBundle, FixtureSources, FixtureStore, MANIFEST_CANONICAL_JSON,
    MODEL_SAFETENSORS, PROVENANCE_CANONICAL_JSON, SCENARIO_CANONICAL_JSON,
};
use inferspec_schema::{
    ExecutionProvenance,
    canonical_json::{self, CanonicalJsonError, MAX_CANONICAL_JSON_BYTES},
};
use serde_json::json;
use tempfile::TempDir;

struct SourceFixture {
    root: TempDir,
    sources: FixtureSources,
}

fn source_fixture(tag: &str) -> SourceFixture {
    let root = tempfile::tempdir().unwrap();
    let model = root.path().join("input-model.safetensors");
    let config = root.path().join("input-config.json");
    let tokenizer = root.path().join("input-tokenizer.json");
    let weights = root.path().join("input-weights.bin");
    fs::write(&model, [1_u8, 2, 3, 4]).unwrap();
    fs::write(&config, br#"{"model_type":"inferspec-v0"}"#).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(&weights, [9_u8, 8, 7, 6, 5]).unwrap();
    let scenario =
        br#"{"kind":"prefill","schema":"inferspec.scenario","tokens":[1,2],"version":0}"#.to_vec();
    let provenance = format!(r#"{{"generator":"{tag}","version":0}}"#).into_bytes();
    let sources = FixtureSources::new(model, config, tokenizer, scenario, weights, provenance);
    SourceFixture { root, sources }
}

fn execution_provenance() -> ExecutionProvenance {
    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let value = json!({
        "schema": "inferspec.execution-provenance",
        "version": 0,
        "generation": {
            "kind": "seeded_choice_sequence",
            "version": 0,
            "identity": DIGEST,
        },
        "reviewed_profile": "reference.scalar.v0",
        "required": {
            "batch_ubatch": {"state": "recorded", "value": {"batch_size": 1, "ubatch_size": 1}},
            "threads_affinity": {"state": "recorded", "value": {"prefill_threads": 1, "decode_threads": 1, "policy": "not_pinned", "enforcement": "none"}},
            "rust_isa": {"state": "recorded", "value": {"host": "aarch64_apple_darwin", "target": "aarch64_apple_darwin", "compiler": {"family": "rustc", "identity": DIGEST}, "requested_isa": "generic", "effective_isa": "generic"}},
            "native_build": {"state": "unavailable", "reason": "not_audited"},
            "runtime_dispatch": {"state": "unavailable", "reason": "not_audited"},
            "floating_point": {"state": "unavailable", "reason": "not_audited"},
            "attention": {"state": "recorded", "value": {"configured": "standard", "effective": "standard"}},
            "sampling": {"state": "recorded", "value": {"decoding": {"kind": "greedy"}, "tie_policy": "lowest_token_id"}},
        },
        "advisory": {"labels": {"fixture_purpose": "bundle_test"}},
    });
    ExecutionProvenance::from_canonical_json(&canonical_json::to_vec(&value).unwrap()).unwrap()
}

#[test]
fn bundle_round_trip_is_byte_stable_and_verified() {
    let source = source_fixture("test");
    let store_root = tempfile::tempdir().unwrap();
    let store = FixtureStore::new(store_root.path()).unwrap();

    let first = store.publish(&source.sources).unwrap();
    let opened = FixtureBundle::open(first.path()).unwrap();
    let second = store.publish(&source.sources).unwrap();

    assert_eq!(opened.id(), first.id());
    assert_eq!(first.id(), second.id());
    assert_eq!(first.path(), second.path());
    assert_eq!(
        fs::read(first.path().join(MODEL_SAFETENSORS)).unwrap(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        fs::read(first.path().join(SCENARIO_CANONICAL_JSON)).unwrap(),
        source.sources.scenario_canonical_json()
    );
    assert_eq!(
        fs::read(first.path().join(PROVENANCE_CANONICAL_JSON)).unwrap(),
        source.sources.provenance_canonical_json()
    );
}

#[test]
fn source_locations_and_creation_order_do_not_affect_identity() {
    let left = source_fixture("same");
    let right = source_fixture("same");
    let left_root = tempfile::tempdir().unwrap();
    let right_root = tempfile::tempdir().unwrap();

    let left_handle = FixtureStore::new(left_root.path())
        .unwrap()
        .publish(&left.sources)
        .unwrap();
    let right_handle = FixtureStore::new(right_root.path())
        .unwrap()
        .publish(&right.sources)
        .unwrap();

    assert_eq!(left_handle.id(), right_handle.id());
    for entry in fs::read_dir(left_handle.path()).unwrap() {
        let name = entry.unwrap().file_name();
        assert_eq!(
            fs::read(left_handle.path().join(&name)).unwrap(),
            fs::read(right_handle.path().join(&name)).unwrap()
        );
    }
}

#[test]
fn tampering_missing_files_and_unlisted_files_fail_verification() {
    let source = source_fixture("tamper");
    let root = tempfile::tempdir().unwrap();
    let handle = FixtureStore::new(root.path())
        .unwrap()
        .publish(&source.sources)
        .unwrap();

    fs::write(handle.path().join(MODEL_SAFETENSORS), b"corrupted").unwrap();
    assert!(matches!(
        FixtureBundle::open(handle.path()),
        Err(BundleError::DigestMismatch { .. } | BundleError::LengthMismatch { .. })
    ));

    let other = source_fixture("missing");
    let other_root = tempfile::tempdir().unwrap();
    let other_handle = FixtureStore::new(other_root.path())
        .unwrap()
        .publish(&other.sources)
        .unwrap();
    fs::remove_file(other_handle.path().join(MODEL_SAFETENSORS)).unwrap();
    assert!(matches!(
        FixtureBundle::open(other_handle.path()),
        Err(BundleError::MissingFile(_))
    ));

    let extra = source_fixture("extra");
    let extra_root = tempfile::tempdir().unwrap();
    let extra_handle = FixtureStore::new(extra_root.path())
        .unwrap()
        .publish(&extra.sources)
        .unwrap();
    fs::write(extra_handle.path().join("surprise.bin"), b"nope").unwrap();
    assert!(matches!(
        FixtureBundle::open(extra_handle.path()),
        Err(BundleError::UnexpectedFile(_))
    ));
}

#[test]
fn canonical_metadata_is_required_before_any_publication() {
    let mut source = source_fixture("canonical");
    source
        .sources
        .set_scenario_canonical_json(br#"{ "kind": "prefill"}"#.to_vec());
    let root = tempfile::tempdir().unwrap();
    let store = FixtureStore::new(root.path()).unwrap();
    assert!(matches!(
        store.publish(&source.sources),
        Err(BundleError::CanonicalJson(_))
    ));
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn strict_execution_provenance_uses_the_existing_bundle_slot() {
    let source = source_fixture("strict-provenance");
    let provenance = execution_provenance();
    let sources = FixtureSources::new_with_execution_provenance(
        source.root.path().join("input-model.safetensors"),
        source.root.path().join("input-config.json"),
        source.root.path().join("input-tokenizer.json"),
        source.sources.scenario_canonical_json().to_vec(),
        source.root.path().join("input-weights.bin"),
        &provenance,
    );
    let sources = sources.unwrap();
    let root = tempfile::tempdir().unwrap();
    let bundle = FixtureStore::new(root.path())
        .unwrap()
        .publish(&sources)
        .unwrap();
    let opened = FixtureBundle::open(bundle.path()).unwrap();

    assert_eq!(
        opened
            .execution_provenance()
            .unwrap()
            .requirements_digest()
            .unwrap(),
        provenance.requirements_digest().unwrap()
    );
    assert_eq!(
        opened.provenance_canonical_json().unwrap(),
        provenance.canonical_json().unwrap()
    );
}

#[test]
fn legacy_provenance_remains_structurally_verified_but_is_not_a_trusted_contract() {
    let source = source_fixture("legacy-provenance");
    let root = tempfile::tempdir().unwrap();
    let bundle = FixtureStore::new(root.path())
        .unwrap()
        .publish(&source.sources)
        .unwrap();
    let opened = FixtureBundle::open(bundle.path()).unwrap();

    assert!(opened.execution_provenance().is_err());
}

#[test]
fn oversized_control_documents_are_rejected_by_a_capped_reader() {
    let source = source_fixture("oversized-control");
    let root = tempfile::tempdir().unwrap();
    let handle = FixtureStore::new(root.path())
        .unwrap()
        .publish(&source.sources)
        .unwrap();
    let manifest = fs::OpenOptions::new()
        .write(true)
        .open(handle.path().join(MANIFEST_CANONICAL_JSON))
        .unwrap();
    manifest
        .set_len(u64::try_from(MAX_CANONICAL_JSON_BYTES).unwrap() + 1)
        .unwrap();
    assert!(matches!(
        FixtureBundle::open(handle.path()),
        Err(BundleError::CanonicalJson(
            CanonicalJsonError::InputTooLarge
        ))
    ));
}

#[test]
fn concurrent_publishers_converge_on_one_immutable_bundle() {
    let source = source_fixture("concurrent");
    let root = tempfile::tempdir().unwrap();
    let store = FixtureStore::new(root.path()).unwrap();
    let barrier = Arc::new(Barrier::new(4));

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let store = store.clone();
            let sources = source.sources.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                store.publish(&sources).unwrap()
            })
        })
        .collect();
    let published: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();

    assert!(published.windows(2).all(|pair| pair[0] == pair[1]));
    FixtureBundle::open(published[0].path()).unwrap();
}

#[cfg(unix)]
#[test]
fn symlinks_are_never_accepted_as_bundle_files() {
    use std::os::unix::fs::symlink;

    let source = source_fixture("symlink");
    let root = tempfile::tempdir().unwrap();
    let handle = FixtureStore::new(root.path())
        .unwrap()
        .publish(&source.sources)
        .unwrap();
    fs::remove_file(handle.path().join(MODEL_SAFETENSORS)).unwrap();
    symlink("source-weights.bin", handle.path().join(MODEL_SAFETENSORS)).unwrap();
    assert!(matches!(
        FixtureBundle::open(handle.path()),
        Err(BundleError::NonRegularFile(_))
    ));
}
