//! Test-only adapters used by F-09 acceptance coverage.

use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;

use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, Architecture, BlobRef, CapabilityPredicate, ClientMessage,
    ContextConstraint, DType, Device, ImplementationId, Layout, NumericType, ObservablePoint,
    ObservationCapability, PortablePath, PositionCoverage, ServerMessage, StorageKind,
    read_message, write_message,
};
use inferspec_schema::BlobDigest;

const FRAME_LIMIT: u32 = 1024 * 1024;

fn main() -> ExitCode {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("partial")) {
        return match serve_partial() {
            Ok(()) => ExitCode::SUCCESS,
            Err(()) => ExitCode::FAILURE,
        };
    }
    inferspec_reference_adapter::serve_stdio()
}

fn serve_partial() -> Result<(), ()> {
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let handshake: ClientMessage = read_message(&mut input, FRAME_LIMIT)
        .map_err(|_| ())?
        .ok_or(())?;
    let capabilities = CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F64],
        ContextConstraint::ValidatedModelContext,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .map_err(|_| ())?;
    let response = ServerMessage::Handshake {
        protocol_version: ADAPTER_PROTOCOL_VERSION,
        request_id: handshake.request_id().clone(),
        adapter_id: ImplementationId::new("inferspec.partial-test.v1").map_err(|_| ())?,
        evaluator_id: ImplementationId::new("inferspec.partial-test.v1").map_err(|_| ())?,
        capabilities,
    };
    write_message(&mut output, &response, FRAME_LIMIT).map_err(|_| ())?;

    let execute: ClientMessage = read_message(&mut input, FRAME_LIMIT)
        .map_err(|_| ())?
        .ok_or(())?;
    let (_, blob_directory) = execute.execution_paths().ok_or(())?;
    fs::create_dir_all(blob_directory.as_str()).map_err(|_| ())?;
    let logits = [0.25_f64, -0.0_f64]
        .into_iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    let logits_ref = write_blob(blob_directory, &logits, DType::F64, vec![2])?;
    write_message(
        &mut output,
        &ServerMessage::observation(execute.request_id().clone(), 0, "logits", 1, logits_ref),
        FRAME_LIMIT,
    )
    .map_err(|_| ())?;
    let tokens = [0_u32, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let tokens_ref = write_blob(blob_directory, &tokens, DType::U32, vec![3])?;
    write_message(
        &mut output,
        &ServerMessage::complete(execute.request_id().clone(), 1, tokens_ref, 2, None),
        FRAME_LIMIT,
    )
    .map_err(|_| ())?;
    output.flush().map_err(|_| ())
}

fn write_blob(
    directory: &PortablePath,
    bytes: &[u8],
    dtype: DType,
    shape: Vec<u32>,
) -> Result<BlobRef, ()> {
    let digest = BlobDigest::digest(bytes);
    let relative = format!("{}/{}", directory.as_str(), digest);
    fs::write(&relative, bytes).map_err(|_| ())?;
    BlobRef::new(
        digest,
        u64::try_from(bytes.len()).map_err(|_| ())?,
        dtype,
        shape,
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new(relative).map_err(|_| ())?,
    )
    .map_err(|_| ())
}
