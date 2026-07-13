//! Stdio subprocess adapter for the frozen scalar reference evaluator.

use std::fs;
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use inferspec_fixture::{FixtureBundle, SCENARIO_CANONICAL_JSON};
use inferspec_protocol::{
    AdapterErrorCode, BlobRef, CapabilityPredicate, ClientMessage, DType, ImplementationId, Layout,
    ObservablePoint, PortablePath, RequestId, ServerMessage, SessionState, StorageKind,
    read_message, write_message,
};
use inferspec_reference::{EVALUATOR_ID, ReferenceModel, ReferenceRun};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, ScenarioSpec};
use thiserror::Error;

const FRAME_LIMIT: u32 = 1024 * 1024;

fn main() -> ExitCode {
    serve_stdio()
}

pub(crate) fn serve_stdio() -> ExitCode {
    if serve().is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[derive(Debug, Clone, Copy, Error)]
enum AdapterFailure {
    #[error("protocol failure")]
    Protocol,
    #[error("output failure")]
    Output,
    #[error("fixture failure")]
    Fixture,
    #[error("reference failure")]
    Reference,
}

fn serve() -> Result<(), AdapterFailure> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = BufReader::new(stdin.lock());
    let mut output = BufWriter::new(stdout.lock());
    let mut session = SessionState::new();

    while let Some(message) = read_message::<_, ClientMessage>(&mut input, FRAME_LIMIT)
        .map_err(|_| AdapterFailure::Protocol)?
    {
        if session.accept_client(&message).is_err() {
            write_server(
                &mut output,
                &ServerMessage::error(
                    message.request_id().clone(),
                    0,
                    AdapterErrorCode::InvalidRequest,
                    "invalid protocol state or version",
                ),
            )?;
            continue;
        }
        match message {
            ClientMessage::Handshake { request_id, .. } => write_server(
                &mut output,
                &ServerMessage::reference_handshake(
                    request_id,
                    ImplementationId::new(EVALUATOR_ID).expect("frozen evaluator ID is valid"),
                ),
            )?,
            ClientMessage::Execute {
                request_id,
                fixture_path,
                blob_directory,
                ..
            } => match prepare_execution(&request_id, &fixture_path, &blob_directory) {
                Ok(events) => {
                    for event in events {
                        write_server(&mut output, &event)?;
                    }
                }
                Err(AdapterFailure::Fixture) => write_server(
                    &mut output,
                    &ServerMessage::error(
                        request_id,
                        0,
                        AdapterErrorCode::InvalidFixture,
                        "fixture verification failed",
                    ),
                )?,
                Err(AdapterFailure::Reference) => write_server(
                    &mut output,
                    &ServerMessage::error(
                        request_id,
                        0,
                        AdapterErrorCode::ReferenceFailure,
                        "reference evaluation failed",
                    ),
                )?,
                Err(AdapterFailure::Output | AdapterFailure::Protocol) => write_server(
                    &mut output,
                    &ServerMessage::error(
                        request_id,
                        0,
                        AdapterErrorCode::Internal,
                        "adapter output preparation failed",
                    ),
                )?,
            },
        }
    }
    output.flush().map_err(|_| AdapterFailure::Output)
}

fn write_server(output: &mut impl Write, message: &ServerMessage) -> Result<(), AdapterFailure> {
    write_message(output, message, FRAME_LIMIT).map_err(|_| AdapterFailure::Output)?;
    output.flush().map_err(|_| AdapterFailure::Output)
}

fn prepare_execution(
    request_id: &RequestId,
    fixture_path: &PortablePath,
    blob_directory: &PortablePath,
) -> Result<Vec<ServerMessage>, AdapterFailure> {
    let fixture_path = confined_existing_path(fixture_path, AdapterFailure::Fixture)?;
    let blob_path = confined_existing_path(blob_directory, AdapterFailure::Output)?;
    let fixture = FixtureBundle::open(fixture_path).map_err(|_| AdapterFailure::Fixture)?;
    let scenario_bytes = fs::read(fixture.path().join(SCENARIO_CANONICAL_JSON))
        .map_err(|_| AdapterFailure::Fixture)?;
    let scenario: ScenarioSpec =
        canonical_json::from_slice(&scenario_bytes).map_err(|_| AdapterFailure::Fixture)?;
    let model = ReferenceModel::load(&fixture).map_err(|_| AdapterFailure::Fixture)?;
    let run = model
        .execute(&scenario)
        .map_err(|_| AdapterFailure::Reference)?;
    encode_run(request_id, blob_directory, &blob_path, &run)
}

fn encode_run(
    request_id: &RequestId,
    blob_directory: &PortablePath,
    blob_path: &Path,
    run: &ReferenceRun,
) -> Result<Vec<ServerMessage>, AdapterFailure> {
    let capabilities = CapabilityPredicate::reference_v0();
    let capacity = run
        .observations()
        .len()
        .checked_add(1)
        .ok_or(AdapterFailure::Output)?;
    let mut events = Vec::with_capacity(capacity);
    for (index, observation) in run.observations().iter().enumerate() {
        let point = ObservablePoint::from_logical_point(observation.logical_point())
            .ok_or(AdapterFailure::Output)?;
        if !capabilities.supports_observation(point) {
            return Err(AdapterFailure::Output);
        }
        let bytes = observation
            .values()
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        let blob = store_blob(
            blob_directory,
            blob_path,
            &bytes,
            DType::F64,
            observation.shape(),
        )?;
        let sequence = u32::try_from(index).map_err(|_| AdapterFailure::Output)?;
        events.push(ServerMessage::observation(
            request_id.clone(),
            sequence,
            observation.logical_point(),
            observation.position(),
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
    let sequence = u32::try_from(run.observations().len()).map_err(|_| AdapterFailure::Output)?;
    let state_digest = run
        .state_digest()
        .parse()
        .map_err(|_| AdapterFailure::Output)?;
    events.push(ServerMessage::complete(
        request_id.clone(),
        sequence,
        token_blob,
        run.committed_positions(),
        Some(state_digest),
    ));
    Ok(events)
}

fn confined_existing_path(
    path: &PortablePath,
    failure: AdapterFailure,
) -> Result<PathBuf, AdapterFailure> {
    let root = fs::canonicalize(".").map_err(|_| failure)?;
    let mut prefix = PathBuf::new();
    for component in Path::new(path.as_str()).components() {
        prefix.push(component);
        let metadata = fs::symlink_metadata(&prefix).map_err(|_| failure)?;
        if metadata.file_type().is_symlink() {
            return Err(failure);
        }
    }
    let canonical = fs::canonicalize(path.as_str()).map_err(|_| failure)?;
    canonical.strip_prefix(&root).map_err(|_| failure)?;
    if !canonical.is_dir() {
        return Err(failure);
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
    let portable = PortablePath::new(format!("{}/{digest}.{suffix}", blob_directory.as_str()))
        .map_err(|_| AdapterFailure::Output)?;
    publish_blob(&blob_path.join(format!("{digest}.{suffix}")), bytes)?;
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
        .map_err(|_| AdapterFailure::Output)?;
    staged
        .as_file()
        .sync_all()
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
    if existing == bytes {
        Ok(())
    } else {
        Err(AdapterFailure::Output)
    }
}
