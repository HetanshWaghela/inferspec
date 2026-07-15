//! Stdio protocol server for the bounded stock llama.cpp evaluator.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use inferspec_fixture::{
    CONFIG_JSON, FixtureBundle, MODEL_SAFETENSORS, SCENARIO_CANONICAL_JSON, SOURCE_WEIGHTS_BIN,
};
use inferspec_protocol::{
    AdapterErrorCode, BlobRef, ClientMessage, DType, ImplementationId, Layout, PortablePath,
    RequestId, ServerMessage, SessionState, StorageKind, read_message, write_message,
};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, CaseSpec, ModelSpec, ScenarioSpec};
use thiserror::Error;

use crate::native::{
    InstrumentedRun, StockError, StockRun, instrumented_execute_in, stock_execute_in,
};
use crate::{
    INSTRUMENTED_ADAPTER_ID, INSTRUMENTED_EVALUATOR_ID, STOCK_ADAPTER_ID, STOCK_EVALUATOR_ID,
    instrumented_capabilities, stock_capabilities,
};

const FRAME_LIMIT: u32 = 64 * 1024;
const CONTROL_MEMBER_LIMIT: u64 = 64 * 1024;
const SAFETENSORS_LIMIT: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy)]
enum ExecutionMode {
    Stock,
    Instrumented,
}

impl ExecutionMode {
    const fn adapter_id(self) -> &'static str {
        match self {
            Self::Stock => STOCK_ADAPTER_ID,
            Self::Instrumented => INSTRUMENTED_ADAPTER_ID,
        }
    }

    const fn evaluator_id(self) -> &'static str {
        match self {
            Self::Stock => STOCK_EVALUATOR_ID,
            Self::Instrumented => INSTRUMENTED_EVALUATOR_ID,
        }
    }

    fn capabilities(self) -> inferspec_protocol::CapabilityPredicate {
        match self {
            Self::Stock => stock_capabilities(),
            Self::Instrumented => instrumented_capabilities(),
        }
    }
}

/// Serves the stock llama.cpp protocol over standard input and output.
#[must_use]
pub fn serve_stock_stdio() -> ExitCode {
    serve_stdio(ExecutionMode::Stock)
}

/// Serves the instrumented llama.cpp protocol over standard input and output.
#[must_use]
pub fn serve_instrumented_stdio() -> ExitCode {
    serve_stdio(ExecutionMode::Instrumented)
}

fn serve_stdio(mode: ExecutionMode) -> ExitCode {
    if serve(mode).is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[derive(Debug, Clone, Copy, Error)]
enum AdapterFailure {
    #[error("protocol failure")]
    Protocol,
    #[error("request path failure")]
    RequestPath,
    #[error("fixture validation failure")]
    InvalidFixture,
    #[error("unsupported capability")]
    Unsupported,
    #[error("internal execution failure")]
    Internal,
    #[error("output failure")]
    Output,
}

fn serve(mode: ExecutionMode) -> Result<(), AdapterFailure> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = BufReader::new(stdin.lock());
    let mut output = BufWriter::new(stdout.lock());
    let mut session = SessionState::new();

    while let Some(message) = read_message::<_, ClientMessage>(&mut input, FRAME_LIMIT)
        .map_err(|_| AdapterFailure::Protocol)?
    {
        if session.accept_client(&message).is_err() {
            write_error(
                &mut output,
                message.request_id().clone(),
                AdapterErrorCode::InvalidRequest,
                "invalid protocol state or version",
            )?;
            continue;
        }
        match message {
            ClientMessage::Handshake { request_id, .. } => write_server(
                &mut output,
                &ServerMessage::handshake(
                    request_id,
                    ImplementationId::new(mode.adapter_id()).expect("frozen adapter ID is valid"),
                    ImplementationId::new(mode.evaluator_id())
                        .expect("frozen evaluator ID is valid"),
                    mode.capabilities(),
                ),
            )?,
            ClientMessage::Execute {
                request_id,
                fixture_path,
                blob_directory,
                ..
            } => match prepare_execution(mode, &request_id, &fixture_path, &blob_directory) {
                Ok(events) => {
                    for event in events {
                        write_server(&mut output, &event)?;
                    }
                }
                Err(failure) => write_failure(&mut output, request_id, failure)?,
            },
        }
    }
    output.flush().map_err(|_| AdapterFailure::Output)
}

fn write_failure(
    output: &mut impl Write,
    request_id: RequestId,
    failure: AdapterFailure,
) -> Result<(), AdapterFailure> {
    let (code, message) = match failure {
        AdapterFailure::RequestPath | AdapterFailure::Protocol => (
            AdapterErrorCode::InvalidRequest,
            "invalid request path or protocol state",
        ),
        AdapterFailure::InvalidFixture => (
            AdapterErrorCode::InvalidFixture,
            "fixture verification failed",
        ),
        AdapterFailure::Unsupported => (
            AdapterErrorCode::UnsupportedCapability,
            "fixture is outside the llama.cpp candidate subset",
        ),
        AdapterFailure::Internal | AdapterFailure::Output => (
            AdapterErrorCode::Internal,
            "llama.cpp candidate execution failed",
        ),
    };
    write_error(output, request_id, code, message)
}

fn write_error(
    output: &mut impl Write,
    request_id: RequestId,
    code: AdapterErrorCode,
    message: &str,
) -> Result<(), AdapterFailure> {
    write_server(output, &ServerMessage::error(request_id, 0, code, message))
}

fn write_server(output: &mut impl Write, message: &ServerMessage) -> Result<(), AdapterFailure> {
    write_message(output, message, FRAME_LIMIT).map_err(|_| AdapterFailure::Output)?;
    output.flush().map_err(|_| AdapterFailure::Output)
}

fn prepare_execution(
    mode: ExecutionMode,
    request_id: &RequestId,
    fixture_path: &PortablePath,
    blob_directory: &PortablePath,
) -> Result<Vec<ServerMessage>, AdapterFailure> {
    let fixture_path = confined_existing_directory(fixture_path)?;
    let blob_path = confined_existing_directory(blob_directory)?;
    let fixture = FixtureBundle::open(fixture_path).map_err(|_| AdapterFailure::InvalidFixture)?;

    let model_bytes = read_bounded_member(&fixture, CONFIG_JSON, CONTROL_MEMBER_LIMIT)?;
    let scenario_bytes =
        read_bounded_member(&fixture, SCENARIO_CANONICAL_JSON, CONTROL_MEMBER_LIMIT)?;
    let model: ModelSpec =
        canonical_json::from_slice(&model_bytes).map_err(|_| AdapterFailure::InvalidFixture)?;
    let scenario: ScenarioSpec =
        canonical_json::from_slice(&scenario_bytes).map_err(|_| AdapterFailure::InvalidFixture)?;
    let case = CaseSpec::new(model.clone(), scenario.clone())
        .map_err(|_| AdapterFailure::InvalidFixture)?;
    if !stock_capabilities().supports_case(&case) {
        return Err(AdapterFailure::Unsupported);
    }

    let source_length = model
        .parameter_count()
        .checked_mul(4)
        .ok_or(AdapterFailure::InvalidFixture)?;
    let source = read_exact_member(&fixture, SOURCE_WEIGHTS_BIN, source_length)?;
    let safetensors = read_bounded_member(&fixture, MODEL_SAFETENSORS, SAFETENSORS_LIMIT)?;
    match mode {
        ExecutionMode::Stock => {
            let run = stock_execute_in(&blob_path, &model, &source, &safetensors, &scenario)
                .map_err(map_stock_error)?;
            encode_stock_run(request_id, blob_directory, &blob_path, &run)
        }
        ExecutionMode::Instrumented => {
            let run = instrumented_execute_in(&blob_path, &model, &source, &safetensors, &scenario)
                .map_err(map_stock_error)?;
            encode_instrumented_run(request_id, blob_directory, &blob_path, &run)
        }
    }
}

fn map_stock_error(error: StockError) -> AdapterFailure {
    match error {
        // The shared predicate has already admitted this exact case. A second
        // unsupported result therefore indicates an internal boundary drift,
        // not a newly discovered capability decision.
        StockError::InvalidArtifact => AdapterFailure::InvalidFixture,
        StockError::Unsupported | StockError::Io | StockError::Native => AdapterFailure::Internal,
    }
}

fn read_exact_member(
    fixture: &FixtureBundle,
    name: &str,
    expected_length: u64,
) -> Result<Vec<u8>, AdapterFailure> {
    let path = checked_member(fixture, name, expected_length)?;
    let length = usize::try_from(expected_length).map_err(|_| AdapterFailure::InvalidFixture)?;
    let mut bytes = vec![0; length];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut bytes))
        .map_err(|_| AdapterFailure::InvalidFixture)?;
    Ok(bytes)
}

fn read_bounded_member(
    fixture: &FixtureBundle,
    name: &str,
    maximum_length: u64,
) -> Result<Vec<u8>, AdapterFailure> {
    let path = fixture.path().join(name);
    let metadata = fs::symlink_metadata(&path).map_err(|_| AdapterFailure::InvalidFixture)?;
    if !metadata.file_type().is_file()
        || metadata.file_type().is_symlink()
        || metadata.len() > maximum_length
    {
        return Err(AdapterFailure::InvalidFixture);
    }
    let length = usize::try_from(metadata.len()).map_err(|_| AdapterFailure::InvalidFixture)?;
    let mut bytes = Vec::with_capacity(length);
    File::open(path)
        .and_then(|mut file| file.read_to_end(&mut bytes))
        .map_err(|_| AdapterFailure::InvalidFixture)?;
    if bytes.len() != length {
        return Err(AdapterFailure::InvalidFixture);
    }
    Ok(bytes)
}

fn checked_member(
    fixture: &FixtureBundle,
    name: &str,
    expected_length: u64,
) -> Result<PathBuf, AdapterFailure> {
    let path = fixture.path().join(name);
    let metadata = fs::symlink_metadata(&path).map_err(|_| AdapterFailure::InvalidFixture)?;
    if !metadata.file_type().is_file()
        || metadata.file_type().is_symlink()
        || metadata.len() != expected_length
    {
        return Err(AdapterFailure::InvalidFixture);
    }
    Ok(path)
}

fn encode_stock_run(
    request_id: &RequestId,
    blob_directory: &PortablePath,
    blob_path: &Path,
    run: &StockRun,
) -> Result<Vec<ServerMessage>, AdapterFailure> {
    let logits = run
        .logits()
        .iter()
        .copied()
        .map(f64::from)
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    let vocabulary = u32::try_from(run.logits().len()).map_err(|_| AdapterFailure::Output)?;
    let logits_blob = store_blob(
        blob_directory,
        blob_path,
        &logits,
        DType::F64,
        &[vocabulary],
    )?;
    let position = run
        .committed_positions()
        .checked_sub(1)
        .ok_or(AdapterFailure::Output)?;

    let token_bytes = run
        .token_ids()
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect::<Vec<_>>();
    let token_count = u32::try_from(run.token_ids().len()).map_err(|_| AdapterFailure::Output)?;
    let token_blob = store_blob(
        blob_directory,
        blob_path,
        &token_bytes,
        DType::U32,
        &[token_count],
    )?;

    Ok(vec![
        ServerMessage::observation(request_id.clone(), 0, "logits", position, logits_blob),
        ServerMessage::complete(
            request_id.clone(),
            1,
            token_blob,
            run.committed_positions(),
            None,
        ),
    ])
}

fn encode_instrumented_run(
    request_id: &RequestId,
    blob_directory: &PortablePath,
    blob_path: &Path,
    run: &InstrumentedRun,
) -> Result<Vec<ServerMessage>, AdapterFailure> {
    let position = run
        .committed_positions()
        .checked_sub(1)
        .ok_or(AdapterFailure::Output)?;
    let mut events = Vec::with_capacity(6);
    for (sequence, logical_point, values, shape) in [
        (0, "block[0].q_post_rope", run.query(), &[2, 2][..]),
        (1, "block[0].k_post_rope", run.key(), &[1, 2][..]),
        (2, "block[0].v", run.value(), &[1, 2][..]),
        (3, "final_norm_out", run.final_norm(), &[4][..]),
        (4, "logits", run.logits(), &[3][..]),
    ] {
        let blob = store_f32_observation(blob_directory, blob_path, values, shape)?;
        events.push(ServerMessage::observation(
            request_id.clone(),
            sequence,
            logical_point,
            position,
            blob,
        ));
    }
    let token_bytes = run
        .token_ids()
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect::<Vec<_>>();
    let token_count = u32::try_from(run.token_ids().len()).map_err(|_| AdapterFailure::Output)?;
    let token_blob = store_blob(
        blob_directory,
        blob_path,
        &token_bytes,
        DType::U32,
        &[token_count],
    )?;
    events.push(ServerMessage::complete(
        request_id.clone(),
        5,
        token_blob,
        run.committed_positions(),
        None,
    ));
    Ok(events)
}

fn store_f32_observation(
    blob_directory: &PortablePath,
    blob_path: &Path,
    values: &[f32],
    shape: &[u32],
) -> Result<BlobRef, AdapterFailure> {
    let bytes = values
        .iter()
        .copied()
        .map(f64::from)
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    store_blob(blob_directory, blob_path, &bytes, DType::F64, shape)
}

fn confined_existing_directory(path: &PortablePath) -> Result<PathBuf, AdapterFailure> {
    let root = fs::canonicalize(".").map_err(|_| AdapterFailure::RequestPath)?;
    let mut prefix = PathBuf::new();
    for component in Path::new(path.as_str()).components() {
        prefix.push(component);
        let metadata = fs::symlink_metadata(&prefix).map_err(|_| AdapterFailure::RequestPath)?;
        if metadata.file_type().is_symlink() {
            return Err(AdapterFailure::RequestPath);
        }
    }
    let canonical = fs::canonicalize(path.as_str()).map_err(|_| AdapterFailure::RequestPath)?;
    canonical
        .strip_prefix(&root)
        .map_err(|_| AdapterFailure::RequestPath)?;
    if !canonical.is_dir() {
        return Err(AdapterFailure::RequestPath);
    }
    Ok(canonical)
}

fn store_blob(
    blob_directory: &PortablePath,
    blob_path: &Path,
    bytes: &[u8],
    dtype: DType,
    shape: &[u32],
) -> Result<BlobRef, AdapterFailure> {
    let digest = BlobDigest::digest(bytes);
    let suffix = match dtype {
        DType::F32 => "f32le",
        DType::F64 => "f64le",
        DType::U32 => "u32le",
    };
    let filename = format!("{digest}.{suffix}");
    let portable = PortablePath::new(format!("{}/{filename}", blob_directory.as_str()))
        .map_err(|_| AdapterFailure::Output)?;
    publish_blob(&blob_path.join(filename), bytes)?;
    BlobRef::new(
        digest,
        u64::try_from(bytes.len()).map_err(|_| AdapterFailure::Output)?,
        dtype,
        shape.to_vec(),
        Layout::RowMajor,
        StorageKind::File,
        portable,
    )
    .map_err(|_| AdapterFailure::Output)
}

fn publish_blob(path: &Path, bytes: &[u8]) -> Result<(), AdapterFailure> {
    let parent = path.parent().ok_or(AdapterFailure::Output)?;
    let mut staged = tempfile::NamedTempFile::new_in(parent).map_err(|_| AdapterFailure::Output)?;
    staged
        .write_all(bytes)
        .and_then(|()| staged.as_file().sync_all())
        .map_err(|_| AdapterFailure::Output)?;
    match staged.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
            verify_existing_blob(path, bytes)
        }
        Err(_) => Err(AdapterFailure::Output),
    }
}

fn verify_existing_blob(path: &Path, bytes: &[u8]) -> Result<(), AdapterFailure> {
    let metadata = fs::symlink_metadata(path).map_err(|_| AdapterFailure::Output)?;
    if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
        return Err(AdapterFailure::Output);
    }
    let existing = fs::read(path).map_err(|_| AdapterFailure::Output)?;
    (existing == bytes)
        .then_some(())
        .ok_or(AdapterFailure::Output)
}
