//! Acceptance test proving subprocess and in-process reference equivalence.

use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroU32;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, BlobRef, CapabilityPredicate, ClientMessage, DType, Layout,
    ObservablePoint, PortablePath, RequestId, ServerEvent, ServerMessage, StorageKind,
    read_message, write_message,
};
use inferspec_reference::{EVALUATOR_ID, ReferenceModel, ReferenceRun};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde::Serialize;
use tempfile::TempDir;

const FRAME_LIMIT: u32 = 1024 * 1024;

struct Fixture {
    root: TempDir,
    bundle: FixtureBundle,
    scenario: ScenarioSpec,
}

struct Adapter {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

#[derive(Clone)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

#[test]
fn subprocess_execution_is_bit_identical_to_in_process_reference() {
    let fixture = fixture();
    let expected = ReferenceModel::load(&fixture.bundle)
        .unwrap()
        .execute(&fixture.scenario)
        .unwrap();

    let first = execute_subprocess(&fixture, "first", &expected);
    let second = execute_subprocess(&fixture, "second", &expected);
    assert_eq!(
        first, second,
        "subprocess control results must be deterministic"
    );
}

#[test]
fn corrupt_fixture_returns_typed_path_free_error() {
    let fixture = fixture();
    fs::write(fixture.bundle.path().join("source-weights.bin"), b"corrupt").unwrap();
    let mut adapter = spawn_adapter(fixture.root.path());
    handshake(&mut adapter, "handshake-corrupt");
    send(
        &mut adapter,
        &ClientMessage::execute(
            RequestId::new("corrupt").unwrap(),
            fixture_path(&fixture),
            PortablePath::new("blobs").unwrap(),
        ),
    );
    let response = receive(&mut adapter);
    match response {
        ServerMessage::Error {
            request_id,
            sequence,
            code,
            message,
        } => {
            assert_eq!(request_id.as_str(), "corrupt");
            assert_eq!(sequence, 0);
            assert_eq!(code, inferspec_protocol::AdapterErrorCode::InvalidFixture);
            assert_eq!(message, "fixture verification failed");
            assert!(!message.contains(fixture.root.path().to_string_lossy().as_ref()));
        }
        other => panic!("expected typed error, got {other:?}"),
    }
    stop(adapter);
}

#[test]
fn preexisting_partial_digest_blob_is_not_overwritten() {
    let fixture = fixture();
    let expected = ReferenceModel::load(&fixture.bundle)
        .unwrap()
        .execute(&fixture.scenario)
        .unwrap();
    let bytes = expected.observations()[0]
        .values()
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    let digest = BlobDigest::digest(&bytes);
    let final_path = fixture.root.path().join(format!("blobs/{digest}.f64le"));
    fs::create_dir_all(final_path.parent().unwrap()).unwrap();
    fs::write(&final_path, b"partial").unwrap();

    let response = execute_once(
        &fixture,
        PortablePath::new("blobs").unwrap(),
        "partial-blob",
    );
    assert!(matches!(
        response,
        ServerMessage::Error {
            code: inferspec_protocol::AdapterErrorCode::Internal,
            ..
        }
    ));
    assert_eq!(fs::read(final_path).unwrap(), b"partial");
}

#[cfg(unix)]
#[test]
fn symlinked_path_components_cannot_escape_the_run_root() {
    use std::os::unix::fs::symlink;

    let fixture = fixture();
    let outside = tempfile::tempdir().unwrap();
    fs::create_dir(outside.path().join("blobs")).unwrap();
    symlink(outside.path(), fixture.root.path().join("escape")).unwrap();

    let response = execute_once(
        &fixture,
        PortablePath::new("escape/blobs").unwrap(),
        "symlink-output",
    );
    assert!(matches!(
        response,
        ServerMessage::Error {
            code: inferspec_protocol::AdapterErrorCode::Internal,
            ..
        }
    ));
    assert!(
        fs::read_dir(outside.path().join("blobs"))
            .unwrap()
            .next()
            .is_none()
    );

    symlink(
        fixture.bundle.path(),
        fixture.root.path().join("fixture-link"),
    )
    .unwrap();
    let mut adapter = spawn_adapter(fixture.root.path());
    handshake(&mut adapter, "handshake-symlink-fixture");
    send(
        &mut adapter,
        &ClientMessage::execute(
            RequestId::new("symlink-fixture").unwrap(),
            PortablePath::new("fixture-link").unwrap(),
            PortablePath::new("blobs").unwrap(),
        ),
    );
    assert!(matches!(
        receive(&mut adapter),
        ServerMessage::Error {
            code: inferspec_protocol::AdapterErrorCode::InvalidFixture,
            ..
        }
    ));
    stop(adapter);
}

fn execute_once(fixture: &Fixture, blob_directory: PortablePath, tag: &str) -> ServerMessage {
    let mut adapter = spawn_adapter(fixture.root.path());
    handshake(&mut adapter, &format!("handshake-{tag}"));
    send(
        &mut adapter,
        &ClientMessage::execute(
            RequestId::new(tag).unwrap(),
            fixture_path(fixture),
            blob_directory,
        ),
    );
    let response = receive(&mut adapter);
    stop(adapter);
    response
}

fn execute_subprocess(fixture: &Fixture, tag: &str, expected: &ReferenceRun) -> Vec<ServerMessage> {
    let mut adapter = spawn_adapter(fixture.root.path());
    handshake(&mut adapter, &format!("handshake-{tag}"));
    let request_id = RequestId::new("execute").unwrap();
    send(
        &mut adapter,
        &ClientMessage::execute(
            request_id.clone(),
            fixture_path(fixture),
            PortablePath::new("blobs").unwrap(),
        ),
    );

    let mut tracker = ServerEvent::new(request_id);
    let mut messages = Vec::new();
    let mut observation_index = 0_usize;
    loop {
        let message = receive(&mut adapter);
        tracker.accept(&message).unwrap();
        match &message {
            ServerMessage::Observation {
                logical_point,
                position,
                values,
                ..
            } => {
                let expected_observation = &expected.observations()[observation_index];
                assert_eq!(logical_point, expected_observation.logical_point());
                let family = ObservablePoint::from_logical_point(logical_point).unwrap();
                assert!(CapabilityPredicate::reference_v0().supports_observation(family));
                assert_eq!(*position, expected_observation.position());
                assert_eq!(values.dtype(), DType::F64);
                assert_eq!(values.layout(), Layout::RowMajor);
                assert_eq!(values.storage_kind(), StorageKind::File);
                assert_eq!(values.shape(), expected_observation.shape());
                let bytes = read_verified_blob(fixture, values);
                let actual_bits = bytes
                    .chunks_exact(8)
                    .map(|chunk| u64::from_le_bytes(chunk.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let expected_bits = expected_observation
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>();
                assert_eq!(actual_bits, expected_bits);
                observation_index += 1;
            }
            ServerMessage::Complete {
                token_ids,
                committed_positions,
                state_digest,
                ..
            } => {
                assert_eq!(observation_index, expected.observations().len());
                assert_eq!(*committed_positions, expected.committed_positions());
                assert_eq!(
                    state_digest.map(|digest| digest.to_string()).as_deref(),
                    Some(expected.state_digest())
                );
                assert_eq!(token_ids.dtype(), DType::U32);
                assert_eq!(
                    token_ids.shape(),
                    &[u32::try_from(expected.token_ids().len()).unwrap()]
                );
                let bytes = read_verified_blob(fixture, token_ids);
                let actual = bytes
                    .chunks_exact(4)
                    .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected.token_ids());
                messages.push(message);
                break;
            }
            ServerMessage::Error { .. } => panic!("reference execution unexpectedly failed"),
            ServerMessage::Handshake { .. } => panic!("unexpected second handshake"),
        }
        messages.push(message);
    }
    stop(adapter);
    messages
}

fn spawn_adapter(root: &std::path::Path) -> Adapter {
    fs::create_dir_all(root.join("blobs")).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_inferspec-reference-adapter"))
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    Adapter {
        stdin: BufWriter::new(child.stdin.take().unwrap()),
        stdout: BufReader::new(child.stdout.take().unwrap()),
        child,
    }
}

fn handshake(adapter: &mut Adapter, request: &str) {
    let request_id = RequestId::new(request).unwrap();
    send(adapter, &ClientMessage::handshake(request_id.clone()));
    match receive(adapter) {
        ServerMessage::Handshake {
            protocol_version,
            request_id: actual,
            adapter_id,
            evaluator_id,
            capabilities,
        } => {
            assert_eq!(protocol_version, ADAPTER_PROTOCOL_VERSION);
            assert_eq!(actual, request_id);
            assert_eq!(adapter_id.as_str(), "inferspec.reference-subprocess.v1");
            assert_eq!(evaluator_id.as_str(), EVALUATOR_ID);
            assert!(capabilities.supports_reference_v0_cpu_f32());
        }
        other => panic!("expected handshake response, got {other:?}"),
    }
}

fn send(adapter: &mut Adapter, message: &ClientMessage) {
    write_message(&mut adapter.stdin, message, FRAME_LIMIT).unwrap();
    adapter.stdin.flush().unwrap();
}

fn receive(adapter: &mut Adapter) -> ServerMessage {
    read_message(&mut adapter.stdout, FRAME_LIMIT)
        .unwrap()
        .expect("adapter ended before a response")
}

fn stop(mut adapter: Adapter) {
    drop(adapter.stdin);
    assert!(adapter.child.wait().unwrap().success());
}

fn read_verified_blob(fixture: &Fixture, blob: &BlobRef) -> Vec<u8> {
    assert!(blob.path().as_str().starts_with("blobs/"));
    let bytes = fs::read(fixture.root.path().join(blob.path().as_str())).unwrap();
    assert_eq!(u64::try_from(bytes.len()).unwrap(), blob.byte_length());
    assert_eq!(BlobDigest::digest(&bytes), blob.digest());
    bytes
}

fn fixture_path(fixture: &Fixture) -> PortablePath {
    let id = fixture.bundle.id().to_string();
    PortablePath::new(format!("fixtures/{}/{}", &id[..2], id)).unwrap()
}

fn fixture() -> Fixture {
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
    let tensors = tensors(&model);

    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let source_weights = source.path().join("source-weights.bin");
    fs::write(&safetensors, serialize_safetensors(&tensors)).unwrap();
    fs::write(&config, canonical_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(
        &source_weights,
        tensors
            .iter()
            .flat_map(|tensor| tensor.values.iter())
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(&scenario).unwrap(),
        source_weights,
        br#"{"generator":"f07-subprocess-test","version":0}"#.to_vec(),
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    drop(source);
    Fixture {
        root,
        bundle,
        scenario,
    }
}

fn tensors(model: &ModelSpec) -> Vec<Tensor> {
    model
        .expected_tensors()
        .enumerate()
        .map(|(tensor_index, spec)| {
            let shape = spec
                .shape()
                .iter()
                .map(|&dimension| usize::try_from(dimension).unwrap())
                .collect::<Vec<_>>();
            let length = shape.iter().product();
            let values = (0..length)
                .map(|value_index| {
                    if spec.name().contains("layernorm") || spec.name() == "model.norm.weight" {
                        1.0
                    } else {
                        let ordinal = tensor_index * 17 + value_index;
                        (f32::from(u8::try_from(ordinal % 11).unwrap()) - 5.0) / 16.0
                    }
                })
                .collect();
            Tensor {
                name: spec.name().to_owned(),
                shape,
                values,
            }
        })
        .collect()
}

fn serialize_safetensors(tensors: &[Tensor]) -> Vec<u8> {
    #[derive(Serialize)]
    struct Header<'a> {
        dtype: &'static str,
        shape: &'a [usize],
        data_offsets: [usize; 2],
    }

    let mut offset = 0_usize;
    let mut headers = Vec::new();
    let mut data = Vec::new();
    for tensor in tensors {
        let start = offset;
        for value in &tensor.values {
            data.extend_from_slice(&value.to_bits().to_le_bytes());
            offset += 4;
        }
        headers.push((
            &tensor.name,
            Header {
                dtype: "F32",
                shape: &tensor.shape,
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
