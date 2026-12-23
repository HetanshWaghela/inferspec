//! Process-level checks for the bounded mathematical ground-truth campaign.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use inferspec_schema::{GroundTruthCampaignSpec, GroundTruthSpec, SemanticFaultKind};

const GROUND_TRUTH_USAGE: &[u8] =
    b"usage: inferspec ground-truth --count <N> --seed <SEED> --store <PATH> --artifacts <PATH>\n";

fn run<I, S>(arguments: I) -> Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    Command::new(env!("CARGO_BIN_EXE_inferspec"))
        .args(arguments)
        .output()
        .expect("inferspec process starts")
}

fn run_campaign(count: u64, seed: u64, store: &Path, artifacts: &Path) -> Output {
    let count = count.to_string();
    let seed = seed.to_string();
    run([
        "ground-truth",
        "--count",
        count.as_str(),
        "--seed",
        seed.as_str(),
        "--store",
        store.to_str().expect("temporary store path is UTF-8"),
        "--artifacts",
        artifacts
            .to_str()
            .expect("temporary artifact path is UTF-8"),
    ])
}

fn assert_usage_error<I, S>(arguments: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let output = run(arguments);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert_eq!(output.stderr, GROUND_TRUTH_USAGE);
}

fn manifest_from_output(output: &Output) -> GroundTruthCampaignSpec {
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert!(!output.stdout.is_empty());
    assert!(!output.stdout.ends_with(b"\n"));
    GroundTruthCampaignSpec::from_canonical_json(&output.stdout)
        .expect("stdout is an exact canonical ground-truth campaign")
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn visit(root: &Path, current: &Path, files: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(current).expect("artifact tree is readable") {
            let entry = entry.expect("artifact directory entry");
            let path = entry.path();
            let relative = path
                .strip_prefix(root)
                .expect("artifact path is below root")
                .to_string_lossy()
                .into_owned();
            if path.is_dir() {
                visit(root, &path, files);
            } else {
                files.insert(relative, fs::read(path).expect("artifact file is readable"));
            }
        }
    }

    let mut files = BTreeMap::new();
    visit(root, root, &mut files);
    files
}

fn assert_artifacts_match(root: &Path, manifest: &GroundTruthCampaignSpec) {
    let mut expected = BTreeMap::new();
    let mut detached = Vec::with_capacity(manifest.entries().len());
    expected.insert(
        "manifest.canonical.json".to_owned(),
        manifest.canonical_json().expect("manifest is canonical"),
    );
    for entry in manifest.entries() {
        let ordinal = format!("{:04}", entry.ordinal());
        let mut detached_entry = Vec::with_capacity(entry.artifacts().len());
        for reference in entry.artifacts() {
            let relative = format!(
                "artifacts/{ordinal}/{}.canonical.json",
                reference.fault().kind().as_str()
            );
            let bytes = fs::read(root.join(&relative)).expect("every referenced artifact exists");
            let artifact = GroundTruthSpec::from_canonical_json(&bytes)
                .expect("every artifact is strict canonical JSON");
            assert_eq!(
                artifact.canonical_json().expect("artifact is canonical"),
                bytes
            );
            assert_eq!(
                artifact.canonical_digest().expect("artifact digest"),
                reference.artifact_digest()
            );
            assert_eq!(artifact.fault(), reference.fault());
            assert_eq!(artifact.classification(), reference.classification());
            detached_entry.push(artifact);
            expected.insert(relative, bytes);
        }
        detached.push(detached_entry);
    }
    manifest
        .verify_artifacts(&detached)
        .expect("manifest binds every detached artifact");
    assert_eq!(snapshot_tree(root), expected, "artifact inventory is exact");
}

fn assert_no_path_leaks(root: &Path, store: &Path, artifacts: &Path) {
    let store = store.to_str().expect("store path is UTF-8");
    let artifacts = artifacts.to_str().expect("artifact path is UTF-8");
    for bytes in snapshot_tree(root).values() {
        let text = String::from_utf8_lossy(bytes);
        assert!(!text.contains(store));
        assert!(!text.contains(artifacts));
    }
}

#[test]
#[expect(clippy::too_many_lines)]
fn ground_truth_argument_errors_use_exit_two_and_emit_no_stdout() {
    assert_usage_error(["ground-truth"]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--artifacts",
        "unused",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
        "--artifacts",
        "third",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
        "--store",
        "third",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--unknown",
        "value",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "not-a-number",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "+1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "not-a-number",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "0",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1001",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "2",
        "--seed",
        "18446744073709551615",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count=1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "other",
        "stray",
    ]);
    assert_usage_error([
        "ground-truth",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        "unused",
        "--artifacts",
        "",
    ]);
}

#[cfg(unix)]
#[test]
fn non_utf8_flag_is_a_usage_error() {
    use std::os::unix::ffi::OsStringExt;

    let directory = tempfile::tempdir().expect("temporary directory");
    let mut arguments = vec![
        OsString::from("ground-truth"),
        OsString::from("--count"),
        OsString::from("1"),
        OsString::from("--seed"),
        OsString::from("0"),
        OsString::from("--store"),
        directory.path().join("store").into_os_string(),
        OsString::from("--artifacts"),
        directory.path().join("artifacts").into_os_string(),
    ];
    arguments.push(OsString::from_vec(vec![b'-', b'-', 0xff]));

    assert_usage_error(arguments);
}

#[test]
fn ground_truth_manifest_and_every_artifact_are_canonical_and_ordered() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let store = directory.path().join("store");
    let artifacts = directory.path().join("artifacts");
    let output = run_campaign(1, 20, &store, &artifacts);
    let manifest = manifest_from_output(&output);
    assert_eq!(manifest.base_seed(), 20);
    assert_eq!(manifest.count(), 1);
    assert_eq!(manifest.entries().len(), 1);
    let entry = &manifest.entries()[0];
    assert_eq!(entry.ordinal(), 0);
    assert_eq!(entry.seed(), 20);
    assert_eq!(entry.artifacts().len(), 5);
    let kinds: Vec<_> = entry
        .artifacts()
        .iter()
        .map(|artifact| artifact.fault().kind())
        .collect();
    assert_eq!(
        kinds,
        vec![
            SemanticFaultKind::RopePosition,
            SemanticFaultKind::WeightTransposition,
            SemanticFaultKind::KvKeyPositionAdvance,
            SemanticFaultKind::MlpOutputContributionOmission,
            SemanticFaultKind::AttentionSelfOnlyMask,
        ]
    );
    assert_artifacts_match(&artifacts, &manifest);
    assert_no_path_leaks(&artifacts, &store, &artifacts);
    assert_eq!(
        fs::read(artifacts.join("manifest.canonical.json")).expect("manifest file"),
        output.stdout
    );
}

#[test]
fn same_ground_truth_campaign_and_artifact_tree_are_byte_identical_across_roots() {
    let left = tempfile::tempdir().expect("left temporary directory");
    let right = tempfile::tempdir().expect("right temporary directory");
    let left_store = left.path().join("left-store");
    let right_store = right.path().join("right-store");
    let left_artifacts = left.path().join("left-artifacts");
    let right_artifacts = right.path().join("right-artifacts");
    let left_output = run_campaign(2, 20, &left_store, &left_artifacts);
    let right_output = run_campaign(2, 20, &right_store, &right_artifacts);
    let left_manifest = manifest_from_output(&left_output);
    let right_manifest = manifest_from_output(&right_output);
    assert_eq!(left_output.stdout, right_output.stdout);
    assert_eq!(
        snapshot_tree(&left_artifacts),
        snapshot_tree(&right_artifacts)
    );
    assert_artifacts_match(&left_artifacts, &left_manifest);
    assert_artifacts_match(&right_artifacts, &right_manifest);
    assert_eq!(left_manifest.count(), 2);
    assert_eq!(left_manifest.entries()[0].seed(), 20);
    assert_eq!(left_manifest.entries()[1].seed(), 21);
    assert_no_path_leaks(&left_artifacts, &left_store, &left_artifacts);
    assert_no_path_leaks(&right_artifacts, &right_store, &right_artifacts);
}

#[test]
fn changing_seed_changes_both_ground_truth_identities() {
    let left = tempfile::tempdir().expect("left temporary directory");
    let right = tempfile::tempdir().expect("right temporary directory");
    let left_store = left.path().join("store");
    let right_store = right.path().join("store");
    let left_artifacts = left.path().join("artifacts");
    let right_artifacts = right.path().join("artifacts");
    let left_manifest = manifest_from_output(&run_campaign(1, 20, &left_store, &left_artifacts));
    let right_manifest = manifest_from_output(&run_campaign(1, 21, &right_store, &right_artifacts));
    assert_ne!(
        left_manifest.corpus_identity(),
        right_manifest.corpus_identity()
    );
    assert_ne!(
        left_manifest.campaign_identity(),
        right_manifest.campaign_identity()
    );
}

#[test]
fn existing_inside_workspace_and_overlapping_artifact_outputs_are_runtime_errors() {
    let existing = tempfile::tempdir().expect("existing output directory");
    let existing_store = existing.path().join("store");
    let existing_artifacts = existing.path().join("artifacts");
    fs::create_dir_all(&existing_artifacts).expect("existing artifact output");
    fs::write(existing_artifacts.join("sentinel"), b"preserve").expect("sentinel");
    let output = run_campaign(1, 20, &existing_store, &existing_artifacts);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert_eq!(
        fs::read(existing_artifacts.join("sentinel")).unwrap(),
        b"preserve"
    );

    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let inside = tempfile::tempdir().expect("external fixture store root");
    let output = run_campaign(1, 20, &inside.path().join("store"), workspace);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());

    let overlap = tempfile::tempdir().expect("overlap root");
    let store = overlap.path().join("store");
    let descendant = store.join("artifacts");
    let output = run_campaign(1, 20, &store, &descendant);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(!descendant.exists());

    let ancestor = overlap.path().join("output");
    let nested_store = ancestor.join("store");
    let output = run_campaign(1, 20, &nested_store, &ancestor);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(!ancestor.exists());
}

#[test]
fn fixture_store_failure_is_runtime_error_without_partial_artifact_tree() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let store = directory.path().join("store-file");
    let artifacts = directory.path().join("artifacts");
    fs::write(&store, b"not a directory").expect("store marker file");
    let output = run_campaign(1, 20, &store, &artifacts);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(!artifacts.exists());
}
