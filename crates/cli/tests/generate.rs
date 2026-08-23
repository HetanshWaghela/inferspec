//! Process-level checks for the generation campaign command.

use std::ffi::OsStr;
use std::process::{Command, Output};

use inferspec_schema::canonical_json;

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

#[test]
fn bare_command_keeps_the_proof_phase_notice() {
    let output = run(std::iter::empty::<&str>());

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        output.stdout,
        b"InferSpec proof phase: no conformance claims are available yet\n"
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn argument_errors_use_exit_two_and_emit_no_stdout() {
    let cases: &[&[&str]] = &[
        &["unknown-subcommand"],
        &["generate"],
        &["generate", "--count", "1", "--store", "unused"],
        &["generate", "--count", "1", "--seed", "0"],
        &[
            "generate", "--count", "1", "--seed", "0", "--store", "unused", "--store", "other",
        ],
        &[
            "generate", "--count", "1", "--seed", "0", "--seed", "1", "--store", "unused",
        ],
        &[
            "generate", "--count", "1", "--count", "2", "--seed", "0", "--store", "unused",
        ],
        &[
            "generate",
            "--count",
            "1",
            "--seed",
            "0",
            "--store",
            "unused",
            "--unknown",
            "value",
        ],
        &[
            "generate",
            "--count",
            "not-a-number",
            "--seed",
            "0",
            "--store",
            "unused",
        ],
        &[
            "generate", "--count", "+1", "--seed", "0", "--store", "unused",
        ],
        &[
            "generate",
            "--count",
            "1",
            "--seed",
            "not-a-number",
            "--store",
            "unused",
        ],
        &[
            "generate", "--count", "0", "--seed", "0", "--store", "unused",
        ],
        &[
            "generate", "--count", "1001", "--seed", "0", "--store", "unused",
        ],
        &[
            "generate",
            "--count",
            "2",
            "--seed",
            "18446744073709551615",
            "--store",
            "unused",
        ],
        &["generate", "--count=1", "--seed", "0", "--store", "unused"],
        &[
            "generate", "--count", "1", "--seed", "0", "--store", "unused", "stray",
        ],
    ];

    for case in cases {
        let output = run(case.iter().copied());
        assert_eq!(output.status.code(), Some(2), "arguments: {case:?}");
        assert!(output.stdout.is_empty(), "arguments: {case:?}");
    }
}

#[test]
fn infrastructure_errors_use_exit_one_and_emit_no_success_json() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let store_file = directory.path().join("store-file");
    std::fs::write(&store_file, b"not a directory").expect("store marker file");
    let output = run([
        "generate",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        store_file.to_str().expect("temporary path is UTF-8"),
    ]);

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
}

#[test]
fn store_inside_the_source_workspace_is_rejected() {
    let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    let output = run([
        "generate",
        "--count",
        "1",
        "--seed",
        "0",
        "--store",
        workspace.to_str().expect("workspace path is UTF-8"),
    ]);

    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
}

#[test]
fn successful_output_is_canonical_and_has_no_trailing_newline() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let store = directory.path().join("store");
    let output = run([
        "generate",
        "--count",
        "1",
        "--seed",
        "18446744073709551615",
        "--store",
        store.to_str().expect("temporary path is UTF-8"),
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(!output.stdout.ends_with(b"\n"));
    let document = canonical_json::verify(&output.stdout).expect("stdout is strict canonical JSON");
    assert_eq!(
        document["schema"].as_str(),
        Some("inferspec.generation-campaign")
    );
    assert_eq!(document["version"].as_u64(), Some(0));
    assert_eq!(document["base_seed"].as_str(), Some("18446744073709551615"));
    assert!(
        document
            .get("corpus_identity")
            .and_then(|value| value.as_str())
            .is_some()
    );
    assert!(document.get("corpus_identities").is_none());
}

#[test]
fn same_campaign_is_byte_identical_across_store_roots_and_store_paths_do_not_leak() {
    let left = tempfile::tempdir().expect("left temporary directory");
    let right = tempfile::tempdir().expect("right temporary directory");
    let left_store = left.path().join("left-store");
    let right_store = right.path().join("right-store");
    let left_store_text = left_store.to_str().expect("left path is UTF-8");
    let right_store_text = right_store.to_str().expect("right path is UTF-8");
    let left_output = run([
        "generate",
        "--count",
        "2",
        "--seed",
        "123",
        "--store",
        left_store_text,
    ]);
    let right_output = run([
        "generate",
        "--count",
        "2",
        "--seed",
        "123",
        "--store",
        right_store_text,
    ]);

    assert_eq!(left_output.status.code(), Some(0));
    assert_eq!(right_output.status.code(), Some(0));
    assert_eq!(left_output.stdout, right_output.stdout);
    assert!(!String::from_utf8_lossy(&left_output.stdout).contains(left_store_text));
    assert!(!String::from_utf8_lossy(&left_output.stdout).contains(right_store_text));
}

#[test]
fn summary_counts_are_separate_from_the_single_corpus_identity() {
    let directory = tempfile::tempdir().expect("temporary directory");
    let store = directory.path().join("store");
    let output = run([
        "generate",
        "--count",
        "2",
        "--seed",
        "123",
        "--store",
        store.to_str().expect("temporary path is UTF-8"),
    ]);

    assert_eq!(output.status.code(), Some(0));
    let document = canonical_json::verify(&output.stdout).expect("stdout is strict canonical JSON");
    assert_eq!(document["attempted"].as_u64(), Some(2));
    assert_eq!(document["structurally_valid"].as_u64(), Some(2));
    assert_eq!(document["published"].as_u64(), Some(2));
    assert_eq!(document["unique_fixtures"].as_u64(), Some(2));
    assert_eq!(document["failures"].as_array().map(Vec::len), Some(0));
    assert!(document["corpus_identity"].as_str().is_some());
}

#[test]
fn changing_the_campaign_changes_the_corpus_identity() {
    let left = tempfile::tempdir().expect("left temporary directory");
    let right = tempfile::tempdir().expect("right temporary directory");
    let left_output = run([
        "generate",
        "--count",
        "1",
        "--seed",
        "123",
        "--store",
        left.path()
            .join("store")
            .to_str()
            .expect("left path is UTF-8"),
    ]);
    let right_output = run([
        "generate",
        "--count",
        "1",
        "--seed",
        "124",
        "--store",
        right
            .path()
            .join("store")
            .to_str()
            .expect("right path is UTF-8"),
    ]);

    assert_eq!(left_output.status.code(), Some(0));
    assert_eq!(right_output.status.code(), Some(0));
    let left_identity = canonical_json::verify(&left_output.stdout)
        .expect("left stdout is strict canonical JSON")["corpus_identity"]
        .clone();
    let right_identity = canonical_json::verify(&right_output.stdout)
        .expect("right stdout is strict canonical JSON")["corpus_identity"]
        .clone();
    assert_ne!(left_identity, right_identity);
}
