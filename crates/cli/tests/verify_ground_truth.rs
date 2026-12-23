//! Process-level checks for the read-only ground-truth artifact verifier.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::path::Path;
use std::process::{Command, Output};

const VERIFY_USAGE: &[u8] = b"usage: inferspec verify-ground-truth --artifacts <PATH>\n";
const VERIFY_ERROR_PREFIX: &[u8] = b"ground-truth verification failed: ";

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

fn run_verify(artifacts: &Path) -> Output {
    run([
        "verify-ground-truth",
        "--artifacts",
        artifacts
            .to_str()
            .expect("temporary artifact path is UTF-8"),
    ])
}

fn create_campaign(root: &tempfile::TempDir, count: u64) -> (std::path::PathBuf, Vec<u8>) {
    let store = root.path().join("store");
    let artifacts = root.path().join("artifacts");
    let output = run_campaign(count, 20, &store, &artifacts);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert!(!output.stdout.is_empty());
    assert!(!output.stdout.ends_with(b"\n"));
    let manifest = fs::read(artifacts.join("manifest.canonical.json")).expect("manifest exists");
    assert_eq!(manifest, output.stdout);
    (artifacts, manifest)
}

fn assert_verification_failure(output: &Output) {
    assert_eq!(output.status.code(), Some(1));
    assert!(
        output.stdout.is_empty(),
        "verification failures must be silent on stdout"
    );
    assert!(
        output.stderr.starts_with(VERIFY_ERROR_PREFIX),
        "unexpected verification error: {:?}",
        String::from_utf8_lossy(&output.stderr)
    );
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
            if fs::symlink_metadata(&path)
                .expect("artifact entry metadata")
                .file_type()
                .is_dir()
            {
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

#[test]
fn verification_returns_exact_manifest_and_does_not_mutate_a_single_entry_tree() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, manifest) = create_campaign(&root, 1);
    let before = snapshot_tree(&artifacts);

    let output = run_verify(&artifacts);

    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert_eq!(output.stdout, manifest);
    assert_eq!(snapshot_tree(&artifacts), before);
}

#[test]
fn verification_accepts_a_two_entry_tree_with_exact_stdout() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, manifest) = create_campaign(&root, 2);

    let output = run_verify(&artifacts);

    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert_eq!(output.stdout, manifest);
}

#[test]
fn root_inventory_errors_are_runtime_failures_with_empty_stdout() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, manifest) = create_campaign(&root, 1);

    fs::write(artifacts.join("unexpected"), b"extra").expect("extra root entry");
    assert_verification_failure(&run_verify(&artifacts));
    fs::remove_file(artifacts.join("unexpected")).expect("remove extra root entry");

    let manifest_path = artifacts.join("manifest.canonical.json");
    fs::remove_file(&manifest_path).expect("remove manifest");
    assert_verification_failure(&run_verify(&artifacts));
    fs::write(&manifest_path, &manifest).expect("restore manifest");

    let artifact_directory = artifacts.join("artifacts");
    let saved_artifact_directory = root.path().join("saved-artifacts");
    fs::rename(&artifact_directory, &saved_artifact_directory).expect("move artifacts directory");
    assert_verification_failure(&run_verify(&artifacts));
    fs::rename(saved_artifact_directory, artifact_directory).expect("restore artifacts directory");
}

#[test]
fn ordinal_and_file_inventory_errors_are_rejected() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, _) = create_campaign(&root, 2);
    let artifact_directory = artifacts.join("artifacts");

    fs::create_dir(artifact_directory.join("0002")).expect("extra ordinal directory");
    assert_verification_failure(&run_verify(&artifacts));
    fs::remove_dir(artifact_directory.join("0002")).expect("remove extra ordinal directory");

    let ordinal_one = artifact_directory.join("0001");
    let saved_ordinal_one = root.path().join("saved-0001");
    fs::rename(&ordinal_one, &saved_ordinal_one).expect("move ordinal directory");
    assert_verification_failure(&run_verify(&artifacts));
    fs::rename(saved_ordinal_one, ordinal_one).expect("restore ordinal directory");

    let extra_file = artifact_directory.join("0000").join("unexpected");
    fs::write(&extra_file, b"extra").expect("extra artifact entry");
    assert_verification_failure(&run_verify(&artifacts));
    fs::remove_file(extra_file).expect("remove extra artifact entry");

    let missing_file = artifact_directory
        .join("0000")
        .join("rope_position.canonical.json");
    let saved_file = fs::read(&missing_file).expect("artifact file");
    fs::remove_file(&missing_file).expect("remove artifact file");
    assert_verification_failure(&run_verify(&artifacts));
    fs::write(missing_file, saved_file).expect("restore artifact file");
}

#[test]
fn manifest_artifact_tamper_and_artifact_swap_are_rejected() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, manifest) = create_campaign(&root, 1);
    let manifest_path = artifacts.join("manifest.canonical.json");

    fs::write(&manifest_path, b"{}").expect("tamper manifest");
    assert_verification_failure(&run_verify(&artifacts));
    fs::write(&manifest_path, &manifest).expect("restore manifest");

    let first = artifacts.join("artifacts/0000/rope_position.canonical.json");
    let second = artifacts.join("artifacts/0000/weight_transposition.canonical.json");
    let first_bytes = fs::read(&first).expect("first artifact");
    let second_bytes = fs::read(&second).expect("second artifact");

    fs::write(&first, b"{}").expect("tamper artifact");
    assert_verification_failure(&run_verify(&artifacts));
    fs::write(&first, &first_bytes).expect("restore first artifact");

    fs::write(&first, &second_bytes).expect("swap first artifact");
    fs::write(&second, &first_bytes).expect("swap second artifact");
    assert_verification_failure(&run_verify(&artifacts));
}

#[cfg(unix)]
#[test]
fn symlinked_root_and_leaf_are_rejected() {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, _) = create_campaign(&root, 1);
    let root_link = root.path().join("artifact-link");
    symlink(&artifacts, &root_link).expect("root symlink");
    assert_verification_failure(&run_verify(&root_link));

    let artifact = artifacts.join("artifacts/0000/rope_position.canonical.json");
    let saved = root.path().join("saved-rope-position.canonical.json");
    fs::rename(&artifact, &saved).expect("move artifact");
    symlink(&saved, &artifact).expect("artifact symlink");
    assert_verification_failure(&run_verify(&artifacts));
    fs::remove_file(&artifact).expect("remove artifact symlink");
    fs::rename(saved, artifact).expect("restore artifact");
}

#[test]
fn absent_and_regular_file_roots_are_runtime_errors() {
    let root = tempfile::tempdir().expect("temporary root");
    let absent = root.path().join("absent");
    assert_verification_failure(&run_verify(&absent));

    let file = root.path().join("not-a-directory");
    fs::write(&file, b"file").expect("root file");
    assert_verification_failure(&run_verify(&file));
}

#[test]
fn strict_arguments_use_exit_two_and_exact_command_usage() {
    for arguments in [
        vec!["verify-ground-truth"],
        vec!["verify-ground-truth", "--artifacts"],
        vec!["verify-ground-truth", "--artifacts", "one", "stray"],
        vec![
            "verify-ground-truth",
            "--artifacts",
            "one",
            "--artifacts",
            "two",
        ],
        vec!["verify-ground-truth", "--unknown", "one"],
        vec!["verify-ground-truth", "--artifacts", ""],
    ] {
        let output = run(arguments);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        assert_eq!(output.stderr, VERIFY_USAGE);
    }
}

#[test]
fn manifest_and_artifact_read_limits_are_enforced() {
    let root = tempfile::tempdir().expect("temporary root");
    let (artifacts, manifest) = create_campaign(&root, 1);
    let manifest_path = artifacts.join("manifest.canonical.json");
    OpenOptions::new()
        .write(true)
        .open(&manifest_path)
        .expect("open manifest")
        .set_len(16 * 1024 * 1024 + 1)
        .expect("grow manifest past limit");
    assert_verification_failure(&run_verify(&artifacts));
    fs::write(&manifest_path, &manifest).expect("restore manifest");

    let artifact = artifacts.join("artifacts/0000/rope_position.canonical.json");
    OpenOptions::new()
        .write(true)
        .open(&artifact)
        .expect("open artifact")
        .set_len(64 * 1024 + 1)
        .expect("grow artifact past limit");
    assert_verification_failure(&run_verify(&artifacts));
}
