use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use inferspec_schema::{BlobDigest, CaseSpec, ModelSpec, ScenarioSpec};
use tempfile::Builder;
use thiserror::Error;

use crate::gguf::{GgufError, derive_verified_artifact};

const BRIDGE_ABI_VERSION: u32 = 1;
const MAXIMUM_TOKENS: usize = 5;
const SIGNATURE_BYTES: usize = 4 * 1024;
const PREFILL_GRAPH_SIGNATURES: [&str; 4] = [
    "f38b41cb0b13d77dce738ca99e6210a2125b39878b275b24673e9f944642ba4e",
    "ab80cfb87c3cc6a457191f2aafb774024b1f97e8222446553669c3903e9a036c",
    "9877cbea12f1a843814c47c601d194a15e09e562594e5246dcc6b0ccd9e350e8",
    "57a1d9cc714cacc3a98a7f65ffcf00f7d51367fbdd1ff42dbc1f324c8901f8c1",
];
const DECODE_GRAPH_SIGNATURE: &str =
    "7b34d7ab8d9ef8acd55d1f37db23be233284f05423a57e691640377d0e6c913f";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(crate) enum StockError {
    #[error("unsupported stock llama.cpp capability")]
    Unsupported,
    #[error("invalid derived stock llama.cpp artifact")]
    InvalidArtifact,
    #[error("stock llama.cpp artifact I/O failed")]
    Io,
    #[error("stock llama.cpp native execution failed")]
    Native,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BridgeStatus(i32);

impl BridgeStatus {
    const OK: Self = Self(0);
    #[cfg(test)]
    const INVALID_ARGUMENT: Self = Self(1);
    #[cfg(test)]
    const EXCEPTION: Self = Self(8);

    #[cfg(test)]
    const fn is_exception(self) -> bool {
        self.0 == Self::EXCEPTION.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StockRun {
    logits: Vec<f32>,
    token_ids: Vec<u32>,
    committed_positions: u32,
    evidence: RuntimeEvidence,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InstrumentedRun {
    logits: Vec<f32>,
    token_ids: Vec<u32>,
    committed_positions: u32,
    evidence: RuntimeEvidence,
    observations: InstrumentedObservations,
    signatures: GraphSignatures,
}

#[derive(Debug, Clone, PartialEq)]
struct InstrumentedObservations {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    final_norm: Vec<f32>,
}

impl InstrumentedRun {
    pub(crate) fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub(crate) fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub(crate) const fn committed_positions(&self) -> u32 {
        self.committed_positions
    }

    pub(crate) fn query(&self) -> &[f32] {
        &self.observations.query
    }

    pub(crate) fn key(&self) -> &[f32] {
        &self.observations.key
    }

    pub(crate) fn value(&self) -> &[f32] {
        &self.observations.value
    }

    pub(crate) fn final_norm(&self) -> &[f32] {
        &self.observations.final_norm
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphSignatures {
    prefill: Option<BlobDigest>,
    decode: Option<BlobDigest>,
}

impl StockRun {
    pub(crate) fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub(crate) fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub(crate) const fn committed_positions(&self) -> u32 {
        self.committed_positions
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RuntimeEvidence {
    model: ModelEvidence,
    submitted: SubmittedEvidence,
    effective: EffectiveEvidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ModelEvidence {
    training_context: u32,
    embedding_length: u32,
    layer_count: u32,
    query_heads: u32,
    kv_heads: u32,
    vocabulary_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool records one exact upstream parameter without a lossy aggregate"
)]
struct SubmittedEvidence {
    model_devices: u32,
    gpu_layers: i32,
    split_mode: i32,
    main_gpu: i32,
    null_tensor_buffer_overrides: bool,
    null_tensor_split: bool,
    null_progress_callback: bool,
    null_progress_user_data: bool,
    null_metadata_overrides: bool,
    vocabulary_only: bool,
    mmap: bool,
    direct_io: bool,
    mlock: bool,
    check_tensors: bool,
    extra_buffers: bool,
    no_host: bool,
    no_allocation: bool,
    context: u32,
    batch: u32,
    microbatch: u32,
    sequences: u32,
    recurrent_snapshots: u32,
    maximum_outputs: u32,
    threads: i32,
    batch_threads: i32,
    context_type: i32,
    rope_scaling_type: i32,
    pooling_type: i32,
    attention_type: i32,
    flash_attention_type: i32,
    rope_base_bits: u32,
    rope_scale_bits: u32,
    yarn_extension_bits: u32,
    yarn_attention_bits: u32,
    yarn_beta_fast_bits: u32,
    yarn_beta_slow_bits: u32,
    yarn_original_context: u32,
    defragmentation_bits: u32,
    null_evaluation_callback: bool,
    null_evaluation_user_data: bool,
    key_type: i32,
    value_type: i32,
    null_abort_callback: bool,
    null_abort_user_data: bool,
    embeddings: bool,
    offload_kqv: bool,
    performance_disabled: bool,
    operation_offload: bool,
    full_swa: bool,
    unified_kv: bool,
    null_samplers: bool,
    sampler_count: u32,
    null_other_context: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EffectiveEvidence {
    context: u32,
    context_per_sequence: u32,
    batch: u32,
    microbatch: u32,
    sequences: u32,
    threads: i32,
    batch_threads: i32,
    device_count: u32,
    cpu_device_count: u32,
    gpu_offload: bool,
    rpc: bool,
}

pub(crate) fn stock_execute_in(
    directory: &Path,
    model: &ModelSpec,
    source: &[u8],
    safetensors: &[u8],
    scenario: &ScenarioSpec,
) -> Result<StockRun, StockError> {
    let case =
        CaseSpec::new(model.clone(), scenario.clone()).map_err(|_| StockError::Unsupported)?;
    if !crate::stock_capabilities().supports_case(&case) {
        return Err(StockError::Unsupported);
    }
    let artifact = derive_verified_artifact(model, source, safetensors).map_err(map_gguf_error)?;
    let mut file = Builder::new()
        .prefix(".inferspec-")
        .suffix(".gguf")
        .tempfile_in(directory)
        .map_err(|_| StockError::Io)?;
    file.write_all(artifact.bytes())
        .and_then(|()| file.flush())
        .and_then(|()| file.seek(SeekFrom::Start(0)).map(|_| ()))
        .map_err(|_| StockError::Io)?;
    let actual_length = file.as_file().metadata().map_err(|_| StockError::Io)?.len();
    if actual_length
        != u64::try_from(artifact.evidence().byte_length()).map_err(|_| StockError::Io)?
    {
        return Err(StockError::Io);
    }

    let input = bridge_input(model, scenario)?;
    let duplicate = file.as_file().try_clone().map_err(|_| StockError::Io)?;
    let native_handle = into_native_handle(duplicate);
    let mut output = FfiOutput::default();
    let status = ffi::stock_run(native_handle, &input, &mut output);
    if status != BridgeStatus::OK {
        return Err(StockError::Native);
    }
    decode_output(output, &input)
}

pub(crate) fn instrumented_execute_in(
    directory: &Path,
    model: &ModelSpec,
    source: &[u8],
    safetensors: &[u8],
    scenario: &ScenarioSpec,
) -> Result<InstrumentedRun, StockError> {
    let case =
        CaseSpec::new(model.clone(), scenario.clone()).map_err(|_| StockError::Unsupported)?;
    if !crate::stock_capabilities().supports_case(&case) {
        return Err(StockError::Unsupported);
    }
    let artifact = derive_verified_artifact(model, source, safetensors).map_err(map_gguf_error)?;
    let mut file = Builder::new()
        .prefix(".inferspec-")
        .suffix(".gguf")
        .tempfile_in(directory)
        .map_err(|_| StockError::Io)?;
    file.write_all(artifact.bytes())
        .and_then(|()| file.flush())
        .and_then(|()| file.seek(SeekFrom::Start(0)).map(|_| ()))
        .map_err(|_| StockError::Io)?;
    let actual_length = file.as_file().metadata().map_err(|_| StockError::Io)?.len();
    if actual_length
        != u64::try_from(artifact.evidence().byte_length()).map_err(|_| StockError::Io)?
    {
        return Err(StockError::Io);
    }

    let input = bridge_input(model, scenario)?;
    let duplicate = file.as_file().try_clone().map_err(|_| StockError::Io)?;
    let native_handle = into_native_handle(duplicate);
    let mut output = FfiInstrumentedOutput::default();
    let status = ffi::instrumented_run(native_handle, &input, &mut output);
    if status != BridgeStatus::OK {
        return Err(StockError::Native);
    }
    decode_instrumented_output(output, &input)
}

fn map_gguf_error(error: GgufError) -> StockError {
    match error {
        GgufError::Unsupported => StockError::Unsupported,
        GgufError::InvalidSource | GgufError::InvalidGguf => StockError::InvalidArtifact,
    }
}

fn bridge_input(model: &ModelSpec, scenario: &ScenarioSpec) -> Result<FfiInput, StockError> {
    if scenario.tokens().len() > 4 {
        return Err(StockError::Unsupported);
    }
    let mut tokens = [0_i32; 4];
    for (output, token) in tokens.iter_mut().zip(scenario.tokens()) {
        *output = i32::try_from(*token).map_err(|_| StockError::Unsupported)?;
    }
    let rope_base = exact_f32(model.rope_theta()).ok_or(StockError::Unsupported)?;
    Ok(FfiInput {
        prompt_length: u32::try_from(scenario.tokens().len())
            .map_err(|_| StockError::Unsupported)?,
        new_tokens: scenario
            .max_new_tokens()
            .map_or(0, std::num::NonZeroU32::get),
        rope_base_bits: rope_base.to_bits(),
        tokens,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "the exact capability requires a bit-preserving binary64-to-binary32 round trip"
)]
fn exact_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    (f64::from(narrowed) == value).then_some(narrowed)
}

fn decode_output(output: FfiOutput, input: &FfiInput) -> Result<StockRun, StockError> {
    let expected_token_count = input
        .prompt_length
        .checked_add(input.new_tokens)
        .ok_or(StockError::Native)?;
    let expected_committed = input
        .prompt_length
        .checked_add(input.new_tokens.saturating_sub(1))
        .ok_or(StockError::Native)?;
    if output.abi_version != BRIDGE_ABI_VERSION
        || usize::try_from(output.token_count).map_or(true, |count| count > MAXIMUM_TOKENS)
        || output.token_count != expected_token_count
        || output.committed_positions != expected_committed
        || output.logits.iter().any(|value| !value.is_finite())
        || !output.submitted.boolean_fields_valid()
        || !output.effective.boolean_fields_valid()
        || output.model.training_context != 4
        || output.model.embedding_length != 4
        || output.model.layer_count != 1
        || output.model.query_heads != 2
        || output.model.kv_heads != 1
        || output.model.vocabulary_size != 3
    {
        return Err(StockError::Native);
    }
    let token_count = usize::try_from(output.token_count).map_err(|_| StockError::Native)?;
    let prompt_length = usize::try_from(input.prompt_length).map_err(|_| StockError::Native)?;
    if output.tokens[..prompt_length] != input.tokens[..prompt_length] {
        return Err(StockError::Native);
    }
    let token_ids = output.tokens[..token_count]
        .iter()
        .map(|token| {
            let token = u32::try_from(*token).map_err(|_| StockError::Native)?;
            (token < 3).then_some(token).ok_or(StockError::Native)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(StockRun {
        logits: output.logits.to_vec(),
        token_ids,
        committed_positions: output.committed_positions,
        evidence: RuntimeEvidence {
            model: output.model.into(),
            submitted: output.submitted.into(),
            effective: output.effective.into(),
        },
    })
}

fn decode_instrumented_output(
    output: FfiInstrumentedOutput,
    input: &FfiInput,
) -> Result<InstrumentedRun, StockError> {
    let FfiInstrumentedOutput {
        execution,
        query,
        key,
        value,
        final_norm,
        observation_mask,
        phase_mask,
        prefill_signature_length,
        decode_signature_length,
        prefill_signature,
        decode_signature,
    } = output;
    let run = decode_output(execution, input)?;
    let expected_phase_mask = if input.new_tokens >= 2 { 3 } else { 1 };
    if observation_mask != 15
        || phase_mask != expected_phase_mask
        || run.evidence.submitted.null_evaluation_callback
        || run.evidence.submitted.null_evaluation_user_data
        || [
            query.as_slice(),
            key.as_slice(),
            value.as_slice(),
            final_norm.as_slice(),
        ]
        .into_iter()
        .flatten()
        .any(|number| !number.is_finite())
    {
        return Err(StockError::Native);
    }
    let prefill_signature = signature_digest(&prefill_signature, prefill_signature_length)?;
    let prompt_index = usize::try_from(input.prompt_length)
        .map_err(|_| StockError::Native)?
        .checked_sub(1)
        .ok_or(StockError::Native)?;
    let expected_prefill = PREFILL_GRAPH_SIGNATURES
        .get(prompt_index)
        .ok_or(StockError::Native)?
        .parse::<BlobDigest>()
        .map_err(|_| StockError::Native)?;
    if prefill_signature != expected_prefill {
        return Err(StockError::Native);
    }
    let decode_signature = if input.new_tokens >= 2 {
        let actual = signature_digest(&decode_signature, decode_signature_length)?;
        let expected = DECODE_GRAPH_SIGNATURE
            .parse::<BlobDigest>()
            .map_err(|_| StockError::Native)?;
        Some(
            (actual == expected)
                .then_some(actual)
                .ok_or(StockError::Native)?,
        )
    } else if decode_signature_length == 0 {
        None
    } else {
        return Err(StockError::Native);
    };
    Ok(InstrumentedRun {
        logits: run.logits,
        token_ids: run.token_ids,
        committed_positions: run.committed_positions,
        evidence: run.evidence,
        observations: InstrumentedObservations {
            query: inverse_rope_coordinates(&query, 2, 2)?,
            key: inverse_rope_coordinates(&key, 1, 2)?,
            value: value.to_vec(),
            final_norm: final_norm.to_vec(),
        },
        signatures: GraphSignatures {
            prefill: Some(prefill_signature),
            decode: decode_signature,
        },
    })
}

fn signature_digest(bytes: &[u8; SIGNATURE_BYTES], length: u32) -> Result<BlobDigest, StockError> {
    let length = usize::try_from(length).map_err(|_| StockError::Native)?;
    if length == 0 || length > bytes.len() {
        return Err(StockError::Native);
    }
    Ok(BlobDigest::digest(&bytes[..length]))
}

fn inverse_rope_coordinates(
    adjacent: &[f32],
    heads: usize,
    head_dimension: usize,
) -> Result<Vec<f32>, StockError> {
    if heads == 0 || head_dimension == 0 || !head_dimension.is_multiple_of(2) {
        return Err(StockError::Native);
    }
    let expected = heads
        .checked_mul(head_dimension)
        .ok_or(StockError::Native)?;
    if adjacent.len() != expected {
        return Err(StockError::Native);
    }
    let half = head_dimension / 2;
    let mut canonical = vec![0.0; expected];
    for head in 0..heads {
        let base = head * head_dimension;
        for pair in 0..half {
            canonical[base + pair] = adjacent[base + pair * 2];
            canonical[base + half + pair] = adjacent[base + pair * 2 + 1];
        }
    }
    Ok(canonical)
}

#[cfg(test)]
fn model_load_count() -> u64 {
    ffi::model_load_count()
}

#[cfg(test)]
fn bridge_forced_exception_status() -> BridgeStatus {
    ffi::force_exception()
}

#[cfg(test)]
fn bridge_null_argument_statuses() -> [BridgeStatus; 2] {
    [ffi::null_input(), ffi::null_output()]
}

#[cfg(test)]
fn set_instrumentation_fault(fault: u32) {
    ffi::set_instrumentation_fault(fault);
}

const fn truth(value: u32) -> bool {
    value == 1
}

const fn boolean_field_valid(value: u32) -> bool {
    value <= 1
}

#[repr(C)]
struct FfiInput {
    prompt_length: u32,
    new_tokens: u32,
    rope_base_bits: u32,
    tokens: [i32; 4],
}

#[repr(C)]
#[derive(Default)]
struct FfiModelEvidence {
    training_context: u32,
    embedding_length: u32,
    layer_count: u32,
    query_heads: u32,
    kv_heads: u32,
    vocabulary_size: u32,
}

impl From<FfiModelEvidence> for ModelEvidence {
    fn from(value: FfiModelEvidence) -> Self {
        Self {
            training_context: value.training_context,
            embedding_length: value.embedding_length,
            layer_count: value.layer_count,
            query_heads: value.query_heads,
            kv_heads: value.kv_heads,
            vocabulary_size: value.vocabulary_size,
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct FfiSubmittedEvidence {
    model_devices: u32,
    gpu_layers: i32,
    split_mode: i32,
    main_gpu: i32,
    null_tensor_buffer_overrides: u32,
    null_tensor_split: u32,
    null_progress_callback: u32,
    null_progress_user_data: u32,
    null_metadata_overrides: u32,
    vocabulary_only: u32,
    mmap: u32,
    direct_io: u32,
    mlock: u32,
    check_tensors: u32,
    extra_buffers: u32,
    no_host: u32,
    no_allocation: u32,
    context: u32,
    batch: u32,
    microbatch: u32,
    sequences: u32,
    recurrent_snapshots: u32,
    maximum_outputs: u32,
    threads: i32,
    batch_threads: i32,
    context_type: i32,
    rope_scaling_type: i32,
    pooling_type: i32,
    attention_type: i32,
    flash_attention_type: i32,
    rope_base_bits: u32,
    rope_scale_bits: u32,
    yarn_extension_bits: u32,
    yarn_attention_bits: u32,
    yarn_beta_fast_bits: u32,
    yarn_beta_slow_bits: u32,
    yarn_original_context: u32,
    defragmentation_bits: u32,
    null_evaluation_callback: u32,
    null_evaluation_user_data: u32,
    key_type: i32,
    value_type: i32,
    null_abort_callback: u32,
    null_abort_user_data: u32,
    embeddings: u32,
    offload_kqv: u32,
    performance_disabled: u32,
    operation_offload: u32,
    full_swa: u32,
    unified_kv: u32,
    null_samplers: u32,
    sampler_count: u32,
    null_other_context: u32,
}

impl FfiSubmittedEvidence {
    fn boolean_fields_valid(&self) -> bool {
        [
            self.null_tensor_buffer_overrides,
            self.null_tensor_split,
            self.null_progress_callback,
            self.null_progress_user_data,
            self.null_metadata_overrides,
            self.vocabulary_only,
            self.mmap,
            self.direct_io,
            self.mlock,
            self.check_tensors,
            self.extra_buffers,
            self.no_host,
            self.no_allocation,
            self.null_evaluation_callback,
            self.null_evaluation_user_data,
            self.null_abort_callback,
            self.null_abort_user_data,
            self.embeddings,
            self.offload_kqv,
            self.performance_disabled,
            self.operation_offload,
            self.full_swa,
            self.unified_kv,
            self.null_samplers,
            self.null_other_context,
        ]
        .into_iter()
        .all(boolean_field_valid)
    }
}

impl From<FfiSubmittedEvidence> for SubmittedEvidence {
    fn from(value: FfiSubmittedEvidence) -> Self {
        Self {
            model_devices: value.model_devices,
            gpu_layers: value.gpu_layers,
            split_mode: value.split_mode,
            main_gpu: value.main_gpu,
            null_tensor_buffer_overrides: truth(value.null_tensor_buffer_overrides),
            null_tensor_split: truth(value.null_tensor_split),
            null_progress_callback: truth(value.null_progress_callback),
            null_progress_user_data: truth(value.null_progress_user_data),
            null_metadata_overrides: truth(value.null_metadata_overrides),
            vocabulary_only: truth(value.vocabulary_only),
            mmap: truth(value.mmap),
            direct_io: truth(value.direct_io),
            mlock: truth(value.mlock),
            check_tensors: truth(value.check_tensors),
            extra_buffers: truth(value.extra_buffers),
            no_host: truth(value.no_host),
            no_allocation: truth(value.no_allocation),
            context: value.context,
            batch: value.batch,
            microbatch: value.microbatch,
            sequences: value.sequences,
            recurrent_snapshots: value.recurrent_snapshots,
            maximum_outputs: value.maximum_outputs,
            threads: value.threads,
            batch_threads: value.batch_threads,
            context_type: value.context_type,
            rope_scaling_type: value.rope_scaling_type,
            pooling_type: value.pooling_type,
            attention_type: value.attention_type,
            flash_attention_type: value.flash_attention_type,
            rope_base_bits: value.rope_base_bits,
            rope_scale_bits: value.rope_scale_bits,
            yarn_extension_bits: value.yarn_extension_bits,
            yarn_attention_bits: value.yarn_attention_bits,
            yarn_beta_fast_bits: value.yarn_beta_fast_bits,
            yarn_beta_slow_bits: value.yarn_beta_slow_bits,
            yarn_original_context: value.yarn_original_context,
            defragmentation_bits: value.defragmentation_bits,
            null_evaluation_callback: truth(value.null_evaluation_callback),
            null_evaluation_user_data: truth(value.null_evaluation_user_data),
            key_type: value.key_type,
            value_type: value.value_type,
            null_abort_callback: truth(value.null_abort_callback),
            null_abort_user_data: truth(value.null_abort_user_data),
            embeddings: truth(value.embeddings),
            offload_kqv: truth(value.offload_kqv),
            performance_disabled: truth(value.performance_disabled),
            operation_offload: truth(value.operation_offload),
            full_swa: truth(value.full_swa),
            unified_kv: truth(value.unified_kv),
            null_samplers: truth(value.null_samplers),
            sampler_count: value.sampler_count,
            null_other_context: truth(value.null_other_context),
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct FfiEffectiveEvidence {
    context: u32,
    context_per_sequence: u32,
    batch: u32,
    microbatch: u32,
    sequences: u32,
    threads: i32,
    batch_threads: i32,
    device_count: u32,
    cpu_device_count: u32,
    gpu_offload: u32,
    rpc: u32,
}

impl FfiEffectiveEvidence {
    const fn boolean_fields_valid(&self) -> bool {
        boolean_field_valid(self.gpu_offload) && boolean_field_valid(self.rpc)
    }
}

impl From<FfiEffectiveEvidence> for EffectiveEvidence {
    fn from(value: FfiEffectiveEvidence) -> Self {
        Self {
            context: value.context,
            context_per_sequence: value.context_per_sequence,
            batch: value.batch,
            microbatch: value.microbatch,
            sequences: value.sequences,
            threads: value.threads,
            batch_threads: value.batch_threads,
            device_count: value.device_count,
            cpu_device_count: value.cpu_device_count,
            gpu_offload: truth(value.gpu_offload),
            rpc: truth(value.rpc),
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct FfiOutput {
    abi_version: u32,
    token_count: u32,
    committed_positions: u32,
    logits: [f32; 3],
    tokens: [i32; 5],
    model: FfiModelEvidence,
    submitted: FfiSubmittedEvidence,
    effective: FfiEffectiveEvidence,
}

#[repr(C)]
struct FfiInstrumentedOutput {
    execution: FfiOutput,
    query: [f32; 4],
    key: [f32; 2],
    value: [f32; 2],
    final_norm: [f32; 4],
    observation_mask: u32,
    phase_mask: u32,
    prefill_signature_length: u32,
    decode_signature_length: u32,
    prefill_signature: [u8; SIGNATURE_BYTES],
    decode_signature: [u8; SIGNATURE_BYTES],
}

impl Default for FfiInstrumentedOutput {
    fn default() -> Self {
        Self {
            execution: FfiOutput::default(),
            query: [0.0; 4],
            key: [0.0; 2],
            value: [0.0; 2],
            final_norm: [0.0; 4],
            observation_mask: 0,
            phase_mask: 0,
            prefill_signature_length: 0,
            decode_signature_length: 0,
            prefill_signature: [0; SIGNATURE_BYTES],
            decode_signature: [0; SIGNATURE_BYTES],
        }
    }
}

#[cfg(unix)]
fn into_native_handle(file: File) -> isize {
    use std::os::fd::IntoRawFd;
    file.into_raw_fd() as isize
}

#[cfg(windows)]
fn into_native_handle(file: File) -> isize {
    use std::os::windows::io::IntoRawHandle;
    file.into_raw_handle() as isize
}

#[expect(
    unsafe_code,
    reason = "the audited C ABI is isolated behind these safe ownership wrappers"
)]
mod ffi {
    use super::{BridgeStatus, FfiInput, FfiInstrumentedOutput, FfiOutput};

    unsafe extern "C" {
        fn inferspec_llama_stock_run(
            owned_native_handle: isize,
            input: *const FfiInput,
            output: *mut FfiOutput,
        ) -> i32;
        fn inferspec_llama_instrumented_run(
            owned_native_handle: isize,
            input: *const FfiInput,
            output: *mut FfiInstrumentedOutput,
        ) -> i32;
        #[cfg(test)]
        fn inferspec_llama_model_load_count() -> u64;
        #[cfg(test)]
        fn inferspec_llama_force_exception() -> i32;
        #[cfg(test)]
        fn inferspec_llama_set_instrumentation_fault(fault: u32);
    }

    pub(super) fn stock_run(
        native_handle: isize,
        input: &FfiInput,
        output: &mut FfiOutput,
    ) -> BridgeStatus {
        BridgeStatus(unsafe { inferspec_llama_stock_run(native_handle, input, output) })
    }

    pub(super) fn instrumented_run(
        native_handle: isize,
        input: &FfiInput,
        output: &mut FfiInstrumentedOutput,
    ) -> BridgeStatus {
        BridgeStatus(unsafe { inferspec_llama_instrumented_run(native_handle, input, output) })
    }

    #[cfg(test)]
    pub(super) fn model_load_count() -> u64 {
        unsafe { inferspec_llama_model_load_count() }
    }

    #[cfg(test)]
    pub(super) fn force_exception() -> BridgeStatus {
        BridgeStatus(unsafe { inferspec_llama_force_exception() })
    }

    #[cfg(test)]
    pub(super) fn null_input() -> BridgeStatus {
        let mut output = FfiOutput::default();
        BridgeStatus(unsafe { inferspec_llama_stock_run(-1, std::ptr::null(), &raw mut output) })
    }

    #[cfg(test)]
    pub(super) fn null_output() -> BridgeStatus {
        let input = FfiInput {
            prompt_length: 0,
            new_tokens: 0,
            rope_base_bits: 0,
            tokens: [0; 4],
        };
        BridgeStatus(unsafe {
            inferspec_llama_stock_run(-1, &raw const input, std::ptr::null_mut())
        })
    }

    #[cfg(test)]
    pub(super) fn set_instrumentation_fault(fault: u32) {
        unsafe { inferspec_llama_set_instrumentation_fault(fault) }
    }
}

#[cfg(test)]
mod tests;
