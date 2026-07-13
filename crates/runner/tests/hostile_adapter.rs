//! Hostile-process acceptance coverage for F-08.

#![cfg(feature = "f08-test")]

use std::env;
use std::ffi::OsString;
use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
use inferspec_runner::{
    AdapterProgram, ContainmentLimit, ContainmentMechanism, OutputStream, RunFailure, Runner,
    RunnerLimits,
};

fn limits() -> RunnerLimits {
    RunnerLimits::new(
        Duration::from_secs(3),
        64 * 1024,
        32 * 1024,
        16 * 1024,
        2 * 1024 * 1024,
        2 * 1024 * 1024,
    )
    .unwrap()
}

fn hostile(mode: &str) -> AdapterProgram {
    AdapterProgram::new(hostile_binary(), [mode]).unwrap()
}

fn hostile_binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_f08-hostile-adapter"))
}

struct TestFixture {
    _root: tempfile::TempDir,
    bundle: FixtureBundle,
}

fn test_fixture() -> TestFixture {
    let root = tempfile::tempdir().unwrap();
    let source = tempfile::tempdir_in(root.path()).unwrap();
    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let weights = source.path().join("source-weights.bin");
    fs::write(&safetensors, []).unwrap();
    fs::write(&config, b"{}").unwrap();
    fs::write(&tokenizer, b"{}").unwrap();
    fs::write(&weights, []).unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        b"{}".to_vec(),
        weights,
        b"{}".to_vec(),
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    TestFixture {
        _root: root,
        bundle,
    }
}

fn run_hostile(mode: &str, limits: RunnerLimits) -> RunFailure {
    let fixture = test_fixture();
    Runner::new(limits)
        .execute(&hostile(mode), &fixture.bundle)
        .unwrap_err()
}

#[test]
fn limits_and_programs_reject_ambiguous_or_unbounded_values() {
    assert!(RunnerLimits::new(Duration::ZERO, 1, 1, 1, 1, 1).is_err());
    assert!(RunnerLimits::new(Duration::from_secs(1), 0, 1, 1, 1, 1).is_err());
    assert!(AdapterProgram::new(PathBuf::from("relative-adapter"), ["x"]).is_err());
    let fixture = test_fixture();
    let missing = AdapterProgram::new(
        fixture.bundle.path().join("missing-adapter"),
        std::iter::empty::<&str>(),
    )
    .unwrap();
    assert_eq!(
        Runner::new(limits())
            .execute(&missing, &fixture.bundle)
            .unwrap_err(),
        RunFailure::Spawn
    );
}

#[test]
fn invocation_and_success_debug_output_do_not_expose_arguments_or_blob_bytes() {
    let program = AdapterProgram::new(
        hostile_binary(),
        ["credential-like-secret", "another-secret"],
    )
    .unwrap();
    let debug = format!("{program:?}");
    assert!(!debug.contains("credential-like-secret"));
    assert!(!debug.contains("another-secret"));
    assert!(debug.contains("argument_count: 2"));

    let (fixture_root, fixture) = build_reference_fixture();
    let success = Runner::new(limits())
        .execute(&hostile("reference"), &fixture)
        .unwrap();
    let blob = success.blobs().values().next().unwrap();
    let blob_debug = format!("{blob:?}");
    assert!(!format!("{success:?}").contains(&blob_debug));
    drop(fixture_root);
}

#[test]
fn crash_and_hang_are_contained_and_typed() {
    assert!(matches!(
        run_hostile("crash", limits()),
        RunFailure::Crash { .. }
    ));

    let short = RunnerLimits::new(
        Duration::from_millis(150),
        64 * 1024,
        32 * 1024,
        16 * 1024,
        2 * 1024 * 1024,
        2 * 1024 * 1024,
    )
    .unwrap();
    let started = Instant::now();
    assert_eq!(run_hostile("hang", short), RunFailure::Timeout);
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn stdout_and_stderr_floods_have_distinct_bounded_outcomes() {
    assert_eq!(
        run_hostile("stdout-flood", limits()),
        RunFailure::OutputLimit {
            stream: OutputStream::Stdout
        }
    );
    assert_eq!(
        run_hostile("stderr-flood", limits()),
        RunFailure::OutputLimit {
            stream: OutputStream::Stderr
        }
    );
}

#[test]
fn oversized_prefix_malformed_frame_and_partial_event_are_distinct() {
    assert_eq!(
        run_hostile("oversized-prefix", limits()),
        RunFailure::OutputLimit {
            stream: OutputStream::ControlFrame
        }
    );
    assert_eq!(
        run_hostile("malformed-frame", limits()),
        RunFailure::Malformed
    );
    assert_eq!(run_hostile("partial", limits()), RunFailure::Partial);
}

#[test]
fn credentials_are_not_inherited_and_adapter_errors_remain_typed() {
    let failure = run_hostile("credential-check", limits());
    assert_eq!(
        failure,
        RunFailure::Adapter {
            code: inferspec_protocol::AdapterErrorCode::InvalidRequest,
        }
    );
    assert_eq!(
        run_hostile("adapter-error", limits()),
        RunFailure::Adapter {
            code: inferspec_protocol::AdapterErrorCode::InvalidFixture,
        }
    );
}

#[test]
fn fixed_cpu_thread_count_reaches_child_without_inheriting_credentials() {
    let fixture = test_fixture();
    let program = hostile("controlled-thread-environment")
        .with_cpu_thread_count(NonZeroUsize::new(1).unwrap());
    assert_eq!(
        Runner::new(limits())
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::Adapter {
            code: inferspec_protocol::AdapterErrorCode::InvalidRequest,
        }
    );
    let debug = format!("{program:?}");
    assert!(!debug.contains("RAYON_NUM_THREADS"));
    assert!(!debug.contains("CANDLE_NUM_THREADS"));
}

#[test]
fn sync_runner_is_safe_inside_an_entered_tokio_runtime() {
    let fixture = test_fixture();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let outcome = runtime
        .block_on(async { Runner::new(limits()).execute(&hostile("crash"), &fixture.bundle) });
    assert!(matches!(outcome, Err(RunFailure::Crash { .. })));
}

#[test]
fn changed_verified_fixture_is_rejected_before_adapter_spawn() {
    let fixture = test_fixture();
    fs::write(
        fixture.bundle.path().join("config.json"),
        b"{\"changed\":true}",
    )
    .unwrap();
    let marker_root = tempfile::tempdir().unwrap();
    let marker = marker_root.path().join("spawned");
    let program = AdapterProgram::new(
        hostile_binary(),
        [
            OsString::from("spawn-marker"),
            marker.as_os_str().to_owned(),
        ],
    )
    .unwrap();
    assert_eq!(
        Runner::new(limits())
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::Fixture
    );
    assert!(!marker.exists());
}

#[test]
fn temp_flood_is_stopped_and_private_run_directory_is_cleaned() {
    let marker_root = tempfile::tempdir().unwrap();
    let marker = marker_root.path().join("run-path");
    let constrained = RunnerLimits::new(
        Duration::from_secs(5),
        64 * 1024,
        32 * 1024,
        16 * 1024,
        2 * 1024 * 1024,
        128 * 1024,
    )
    .unwrap();
    let fixture = test_fixture();
    let program = AdapterProgram::new(
        hostile_binary(),
        [OsString::from("temp-flood"), marker.as_os_str().to_owned()],
    )
    .unwrap();
    assert_eq!(
        Runner::new(constrained)
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::TempLimit
    );
    let run_path = PathBuf::from(fs::read_to_string(marker).unwrap());
    assert!(!run_path.exists());
}

#[test]
fn empty_entry_flood_is_bounded_and_cleaned() {
    let marker_root = tempfile::tempdir().unwrap();
    let marker = marker_root.path().join("run-path");
    let fixture = test_fixture();
    let program = AdapterProgram::new(
        hostile_binary(),
        [
            OsString::from("temp-entry-flood"),
            marker.as_os_str().to_owned(),
        ],
    )
    .unwrap();
    let started = Instant::now();
    assert_eq!(
        Runner::new(limits())
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::TempLimit
    );
    assert!(started.elapsed() < Duration::from_secs(3));
    let run_path = PathBuf::from(fs::read_to_string(marker).unwrap());
    assert!(!run_path.exists());
}

#[test]
fn timeout_tears_down_descendants_before_cleanup() {
    let marker_root = tempfile::tempdir().unwrap();
    let run_marker = marker_root.path().join("run-path");
    let heartbeat = marker_root.path().join("heartbeat");
    let fixture = test_fixture();
    let program = AdapterProgram::new(
        hostile_binary(),
        [
            OsString::from("descendant"),
            run_marker.as_os_str().to_owned(),
            heartbeat.as_os_str().to_owned(),
        ],
    )
    .unwrap();
    let short = RunnerLimits::new(
        Duration::from_secs(2),
        64 * 1024,
        32 * 1024,
        16 * 1024,
        2 * 1024 * 1024,
        2 * 1024 * 1024,
    )
    .unwrap();
    assert_eq!(
        Runner::new(short)
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::Timeout
    );
    let run_path = PathBuf::from(fs::read_to_string(run_marker).unwrap());
    assert!(!run_path.exists());
    let before = fs::read_to_string(&heartbeat).unwrap();
    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(fs::read_to_string(heartbeat).unwrap(), before);
}

#[cfg(unix)]
#[test]
fn symlink_escape_is_rejected_without_writing_outside_the_run_area() {
    let escape = tempfile::tempdir().unwrap();
    let fixture = test_fixture();
    let program = AdapterProgram::new(
        hostile_binary(),
        [
            OsString::from("symlink-escape"),
            escape.path().as_os_str().to_owned(),
        ],
    )
    .unwrap();
    assert_eq!(
        Runner::new(limits())
            .execute(&program, &fixture.bundle)
            .unwrap_err(),
        RunFailure::Temp
    );
    assert_eq!(fs::read_dir(escape.path()).unwrap().count(), 0);
}

#[test]
fn hard_memory_never_silently_downgrades() {
    let memory = limits().with_hard_memory_limit(NonZeroU64::new(64 * 1024 * 1024).unwrap());
    let fixture = test_fixture();
    let marker_root = tempfile::tempdir().unwrap();
    let marker = marker_root.path().join("allocation-progress");
    let program = AdapterProgram::new(
        hostile_binary(),
        [
            OsString::from("memory-flood"),
            marker.as_os_str().to_owned(),
        ],
    )
    .unwrap();
    let outcome = Runner::new(memory).execute(&program, &fixture.bundle);
    #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd"))]
    assert!(matches!(
        outcome,
        Err(RunFailure::ContainmentUnavailable {
            limit: ContainmentLimit::Memory
        })
    ));
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    assert!(matches!(
        outcome,
        Err(RunFailure::Crash { .. }
            | RunFailure::ContainmentUnavailable {
                limit: ContainmentLimit::Memory
            })
    ));
    if matches!(outcome, Err(RunFailure::Crash { .. })) {
        let allocated_mib = fs::read_to_string(marker).unwrap().parse::<u64>().unwrap();
        assert!(allocated_mib > 0 && allocated_mib < 256);
    }
}

#[test]
fn reference_adapter_completes_semantically_and_blobs_are_captured() {
    let (fixture_root, fixture) = build_reference_fixture();
    let adapter = hostile("reference");
    let success = Runner::new(limits())
        .execute(&adapter, &fixture)
        .expect("reference adapter must complete through the runner");
    assert!(!success.events().is_empty());
    assert_eq!(success.fixture_id(), fixture.id());
    assert!(success.events().last().unwrap().is_terminal());
    assert!(!success.blobs().is_empty());
    assert!(matches!(
        success.containment(),
        ContainmentMechanism::JobObject
            | ContainmentMechanism::CgroupV2
            | ContainmentMechanism::ProcessGroup
    ));
    drop(fixture_root);
}

fn build_reference_fixture() -> (tempfile::TempDir, FixtureBundle) {
    use std::num::NonZeroU32;

    use inferspec_schema::canonical_json;
    use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};

    let root = tempfile::tempdir().unwrap();
    let source = tempfile::tempdir_in(root.path()).unwrap();
    let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap();
    let scenario = ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap();
    let tensors = fixture_tensors(&model);
    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let weights = source.path().join("source-weights.bin");
    fs::write(&safetensors, serialize_safetensors(&tensors)).unwrap();
    fs::write(&config, canonical_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(
        &weights,
        tensors
            .iter()
            .flat_map(|(_, _, values)| values)
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(&scenario).unwrap(),
        weights,
        br#"{"generator":"f08-runner-test","version":0}"#.to_vec(),
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    (root, bundle)
}

type TestTensor = (String, Vec<usize>, Vec<f32>);

fn fixture_tensors(model: &inferspec_schema::ModelSpec) -> Vec<TestTensor> {
    model
        .expected_tensors()
        .enumerate()
        .map(|(tensor_index, spec)| {
            let shape = spec
                .shape()
                .iter()
                .map(|&dimension| usize::try_from(dimension).unwrap())
                .collect::<Vec<_>>();
            let values = (0..shape.iter().product())
                .map(|value_index| {
                    if spec.name().contains("layernorm") || spec.name() == "model.norm.weight" {
                        1.0
                    } else {
                        let ordinal = tensor_index * 17 + value_index;
                        (f32::from(u8::try_from(ordinal % 11).unwrap()) - 5.0) / 16.0
                    }
                })
                .collect();
            (spec.name().to_owned(), shape, values)
        })
        .collect()
}

fn serialize_safetensors(tensors: &[TestTensor]) -> Vec<u8> {
    #[derive(serde::Serialize)]
    struct Header<'a> {
        dtype: &'static str,
        shape: &'a [usize],
        data_offsets: [usize; 2],
    }

    let mut offset = 0_usize;
    let mut headers = Vec::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = offset;
        for value in values {
            data.extend_from_slice(&value.to_bits().to_le_bytes());
            offset += 4;
        }
        headers.push((
            name,
            Header {
                dtype: "F32",
                shape,
                data_offsets: [start, offset],
            },
        ));
    }
    let mut header = vec![b'{'];
    for (index, (name, value)) in headers.iter().enumerate() {
        if index != 0 {
            header.push(b',');
        }
        header.extend_from_slice(&serde_json::to_vec(name).unwrap());
        header.push(b':');
        header.extend_from_slice(&serde_json::to_vec(value).unwrap());
    }
    header.push(b'}');
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&data);
    bytes
}
