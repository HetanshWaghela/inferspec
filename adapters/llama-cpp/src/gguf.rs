use std::collections::BTreeSet;

use inferspec_schema::{BlobDigest, ModelSpec, TensorSpec};
use safetensors::{Dtype, SafeTensors};
use serde::Deserializer;
use serde::de::{self, IgnoredAny, MapAccess, Visitor};
use thiserror::Error;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION: u32 = 3;
const GGML_TYPE_F32: u32 = 0;
const ALIGNMENT: usize = 32;
const MAX_GGUF_BYTES: usize = 1024 * 1024;
const MAX_SAFETENSORS_BYTES: usize = 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024;
const MAX_STRING_BYTES: usize = 128;

const TYPE_U32: u32 = 4;
const TYPE_F32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;

/// Failure while deriving the private llama.cpp artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum GgufError {
    /// The model cannot be represented by the exact proof exporter.
    #[error("unsupported llama.cpp export capability")]
    Unsupported,
    /// Canonical source weights and safetensors do not agree exactly.
    #[error("invalid canonical source weights")]
    InvalidSource,
    /// The independently parsed derived artifact does not match its source.
    #[error("invalid derived GGUF")]
    InvalidGguf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VerifiedGguf {
    byte_length: usize,
    tensor_count: usize,
    alignment: usize,
    digest: BlobDigest,
}

impl VerifiedGguf {
    const fn byte_length(self) -> usize {
        self.byte_length
    }

    const fn tensor_count(self) -> usize {
        self.tensor_count
    }

    const fn alignment(self) -> usize {
        self.alignment
    }

    const fn digest(self) -> BlobDigest {
        self.digest
    }
}

/// Exact non-numerical evidence for one private derived GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerivedArtifactEvidence {
    byte_length: usize,
    tensor_count: usize,
    alignment: usize,
    digest: BlobDigest,
}

#[cfg(test)]
pub(crate) struct VerifiedArtifact {
    bytes: Vec<u8>,
    evidence: DerivedArtifactEvidence,
}

#[cfg(test)]
impl VerifiedArtifact {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) const fn evidence(&self) -> DerivedArtifactEvidence {
        self.evidence
    }
}

impl DerivedArtifactEvidence {
    /// Returns the complete GGUF byte length.
    #[must_use]
    pub const fn byte_length(self) -> usize {
        self.byte_length
    }

    /// Returns the exact tensor count.
    #[must_use]
    pub const fn tensor_count(self) -> usize {
        self.tensor_count
    }

    /// Returns the frozen data alignment.
    #[must_use]
    pub const fn alignment(self) -> usize {
        self.alignment
    }

    /// Returns the digest of the exact GGUF bytes.
    #[must_use]
    pub const fn digest(self) -> BlobDigest {
        self.digest
    }
}

/// Derives and independently verifies the private GGUF without exposing it.
///
/// # Errors
///
/// Rejects unsupported models, inconsistent canonical artifacts, or any
/// writer/parser disagreement.
pub fn derive_artifact_evidence(
    model: &ModelSpec,
    source: &[u8],
    safetensors: &[u8],
) -> Result<DerivedArtifactEvidence, GgufError> {
    let weights = CanonicalWeights::new(model, source, safetensors)?;
    let encoded = export_bytes(&weights)?;
    let verified = verify_bytes(&weights, &encoded)?;
    Ok(evidence_from(verified))
}

#[cfg(test)]
pub(crate) fn derive_verified_artifact(
    model: &ModelSpec,
    source: &[u8],
    safetensors: &[u8],
) -> Result<VerifiedArtifact, GgufError> {
    let weights = CanonicalWeights::new(model, source, safetensors)?;
    let encoded = export_bytes(&weights)?;
    let verified = verify_bytes(&weights, &encoded)?;
    Ok(VerifiedArtifact {
        bytes: encoded,
        evidence: evidence_from(verified),
    })
}

const fn evidence_from(verified: VerifiedGguf) -> DerivedArtifactEvidence {
    DerivedArtifactEvidence {
        byte_length: verified.byte_length(),
        tensor_count: verified.tensor_count(),
        alignment: verified.alignment(),
        digest: verified.digest(),
    }
}

#[derive(Clone)]
enum MetadataValue {
    U32(u32),
    F32(f32),
    Bool(bool),
    String(&'static str),
}

impl MetadataValue {
    const fn kind(&self) -> u32 {
        match self {
            Self::U32(_) => TYPE_U32,
            Self::F32(_) => TYPE_F32,
            Self::Bool(_) => TYPE_BOOL,
            Self::String(_) => TYPE_STRING,
        }
    }
}

struct ExportTensor {
    name: String,
    dimensions: Vec<u64>,
    offset: u64,
    payload: Vec<u8>,
}

pub(crate) struct CanonicalWeights<'a> {
    model: &'a ModelSpec,
    source: &'a [u8],
}

impl<'a> CanonicalWeights<'a> {
    pub(crate) fn new(
        model: &'a ModelSpec,
        source: &'a [u8],
        safetensors: &[u8],
    ) -> Result<Self, GgufError> {
        validate_model(model)?;
        validate_source(model, source)?;
        validate_safetensors(model, source, safetensors)?;
        Ok(Self { model, source })
    }
}

fn export_bytes(weights: &CanonicalWeights<'_>) -> Result<Vec<u8>, GgufError> {
    let model = weights.model;
    let source = weights.source;
    validate_model(model)?;
    validate_source(model, source)?;
    let metadata = writer_metadata(model)?;
    let tensors = writer_tensors(model, source)?;

    let mut encoded = Vec::new();
    encoded.extend_from_slice(GGUF_MAGIC);
    push_u32(&mut encoded, GGUF_VERSION);
    push_u64(
        &mut encoded,
        u64::try_from(tensors.len()).map_err(|_| GgufError::Unsupported)?,
    );
    push_u64(
        &mut encoded,
        u64::try_from(metadata.len()).map_err(|_| GgufError::Unsupported)?,
    );
    for (key, value) in &metadata {
        push_string(&mut encoded, key)?;
        push_u32(&mut encoded, value.kind());
        match value {
            MetadataValue::U32(value) => push_u32(&mut encoded, *value),
            MetadataValue::F32(value) => encoded.extend_from_slice(&value.to_le_bytes()),
            MetadataValue::Bool(value) => encoded.push(u8::from(*value)),
            MetadataValue::String(value) => push_string(&mut encoded, value)?,
        }
    }
    for tensor in &tensors {
        push_string(&mut encoded, &tensor.name)?;
        push_u32(
            &mut encoded,
            u32::try_from(tensor.dimensions.len()).map_err(|_| GgufError::Unsupported)?,
        );
        for dimension in &tensor.dimensions {
            push_u64(&mut encoded, *dimension);
        }
        push_u32(&mut encoded, GGML_TYPE_F32);
        push_u64(&mut encoded, tensor.offset);
    }
    pad_zero(&mut encoded, ALIGNMENT)?;
    for (index, tensor) in tensors.iter().enumerate() {
        encoded.extend_from_slice(&tensor.payload);
        if index + 1 < tensors.len() {
            pad_zero(&mut encoded, ALIGNMENT)?;
        }
    }
    if encoded.len() > MAX_GGUF_BYTES {
        return Err(GgufError::Unsupported);
    }
    Ok(encoded)
}

fn verify_bytes(weights: &CanonicalWeights<'_>, encoded: &[u8]) -> Result<VerifiedGguf, GgufError> {
    let model = weights.model;
    let source = weights.source;
    validate_model(model)?;
    validate_source(model, source)?;
    if encoded.len() > MAX_GGUF_BYTES {
        return Err(GgufError::InvalidGguf);
    }
    let expected_metadata = parser_metadata(model)?;
    let expected_specs = model.expected_tensors().collect::<Vec<_>>();
    let mut cursor = Cursor::new(encoded);
    if cursor.take(4)? != GGUF_MAGIC {
        return Err(GgufError::InvalidGguf);
    }
    if cursor.u32()? != GGUF_VERSION
        || cursor.u64()?
            != u64::try_from(expected_specs.len()).map_err(|_| GgufError::InvalidGguf)?
        || cursor.u64()?
            != u64::try_from(expected_metadata.len()).map_err(|_| GgufError::InvalidGguf)?
    {
        return Err(GgufError::InvalidGguf);
    }
    verify_metadata(&mut cursor, expected_metadata)?;

    let mut descriptors = Vec::with_capacity(expected_specs.len());
    for (index, spec) in expected_specs.iter().enumerate() {
        let expected_name = parser_tensor_name(index, model.tied_embeddings())?;
        if cursor.string()? != expected_name {
            return Err(GgufError::InvalidGguf);
        }
        let rank = usize::try_from(cursor.u32()?).map_err(|_| GgufError::InvalidGguf)?;
        if rank != spec.shape().len() {
            return Err(GgufError::InvalidGguf);
        }
        let mut dimensions = Vec::with_capacity(rank);
        for _ in 0..rank {
            dimensions.push(cursor.u64()?);
        }
        let expected_dimensions = spec
            .shape()
            .iter()
            .rev()
            .map(|value| u64::from(*value))
            .collect::<Vec<_>>();
        if dimensions != expected_dimensions || cursor.u32()? != GGML_TYPE_F32 {
            return Err(GgufError::InvalidGguf);
        }
        descriptors.push(cursor.u64()?);
    }

    let data_start = align(cursor.position, ALIGNMENT).ok_or(GgufError::InvalidGguf)?;
    if encoded
        .get(cursor.position..data_start)
        .is_none_or(|padding| padding.iter().any(|byte| *byte != 0))
    {
        return Err(GgufError::InvalidGguf);
    }
    cursor.position = data_start;

    let mut source_offset = 0_usize;
    let mut relative_offset = 0_usize;
    for (index, spec) in expected_specs.iter().enumerate() {
        if descriptors[index]
            != u64::try_from(relative_offset).map_err(|_| GgufError::InvalidGguf)?
        {
            return Err(GgufError::InvalidGguf);
        }
        let byte_count = tensor_byte_count(spec).ok_or(GgufError::InvalidGguf)?;
        let source_end = source_offset
            .checked_add(byte_count)
            .ok_or(GgufError::InvalidGguf)?;
        let expected_source = source
            .get(source_offset..source_end)
            .ok_or(GgufError::InvalidGguf)?;
        let actual_payload = cursor.take(byte_count)?;
        if !parser_payload_matches(model, spec, expected_source, actual_payload)? {
            return Err(GgufError::InvalidGguf);
        }
        source_offset = source_end;
        relative_offset = relative_offset
            .checked_add(byte_count)
            .ok_or(GgufError::InvalidGguf)?;
        if index + 1 < expected_specs.len() {
            let next_relative = align(relative_offset, ALIGNMENT).ok_or(GgufError::InvalidGguf)?;
            let padding = next_relative - relative_offset;
            if cursor.take(padding)?.iter().any(|byte| *byte != 0) {
                return Err(GgufError::InvalidGguf);
            }
            relative_offset = next_relative;
        }
    }
    if source_offset != source.len() || cursor.position != encoded.len() {
        return Err(GgufError::InvalidGguf);
    }
    Ok(VerifiedGguf {
        byte_length: encoded.len(),
        tensor_count: expected_specs.len(),
        alignment: ALIGNMENT,
        digest: BlobDigest::digest(encoded),
    })
}

fn verify_metadata(
    cursor: &mut Cursor<'_>,
    expected_metadata: Vec<(&'static str, MetadataValue)>,
) -> Result<(), GgufError> {
    for (expected_key, expected_value) in expected_metadata {
        if cursor.string()? != expected_key || cursor.u32()? != expected_value.kind() {
            return Err(GgufError::InvalidGguf);
        }
        match expected_value {
            MetadataValue::U32(expected) if cursor.u32()? == expected => {}
            MetadataValue::F32(expected) if cursor.u32()? == expected.to_bits() => {}
            MetadataValue::Bool(expected) if cursor.u8()? == u8::from(expected) => {}
            MetadataValue::String(expected) if cursor.string()? == expected => {}
            _ => return Err(GgufError::InvalidGguf),
        }
    }
    Ok(())
}

fn validate_model(model: &ModelSpec) -> Result<(), GgufError> {
    if model.vocab_size() != 3
        || model.context_length() != 4
        || model.layer_count() != 1
        || model.hidden_size() != 4
        || model.query_head_count() != 2
        || model.kv_head_count() != 1
        || model.intermediate_size() != 6
        || exact_f32(model.rms_norm_epsilon()).is_none()
        || exact_f32(model.rope_theta()).is_none()
    {
        return Err(GgufError::Unsupported);
    }
    Ok(())
}

fn validate_source(model: &ModelSpec, source: &[u8]) -> Result<(), GgufError> {
    let expected = model
        .parameter_count()
        .checked_mul(4)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(GgufError::Unsupported)?;
    if source.len() != expected
        || !source.len().is_multiple_of(4)
        || source.chunks_exact(4).any(|chunk| {
            let bits = u32::from_le_bytes(chunk.try_into().expect("chunks have exact width"));
            !f32::from_bits(bits).is_finite()
        })
    {
        return Err(GgufError::InvalidSource);
    }
    Ok(())
}

fn validate_safetensors(model: &ModelSpec, source: &[u8], encoded: &[u8]) -> Result<(), GgufError> {
    if encoded.len() > MAX_SAFETENSORS_BYTES {
        return Err(GgufError::InvalidSource);
    }
    let maximum_header_names = model
        .expected_tensors()
        .len()
        .checked_add(1)
        .ok_or(GgufError::InvalidSource)?;
    reject_duplicate_header_names(encoded, maximum_header_names)?;
    let safe = SafeTensors::deserialize(encoded).map_err(|_| GgufError::InvalidSource)?;
    let expected_names = model
        .expected_tensors()
        .map(|tensor| tensor.name().to_owned())
        .collect::<BTreeSet<_>>();
    let actual_names = safe.names().into_iter().collect::<BTreeSet<_>>();
    if actual_names != expected_names.iter().map(String::as_str).collect() {
        return Err(GgufError::InvalidSource);
    }
    let mut offset = 0_usize;
    for spec in model.expected_tensors() {
        let byte_count = tensor_byte_count(&spec).ok_or(GgufError::InvalidSource)?;
        let end = offset
            .checked_add(byte_count)
            .ok_or(GgufError::InvalidSource)?;
        let expected = source.get(offset..end).ok_or(GgufError::InvalidSource)?;
        let tensor = safe
            .tensor(spec.name())
            .map_err(|_| GgufError::InvalidSource)?;
        let expected_shape = spec
            .shape()
            .iter()
            .map(|dimension| usize::try_from(*dimension).map_err(|_| GgufError::InvalidSource))
            .collect::<Result<Vec<_>, _>>()?;
        if tensor.dtype() != Dtype::F32
            || tensor.shape() != expected_shape
            || tensor.data() != expected
        {
            return Err(GgufError::InvalidSource);
        }
        offset = end;
    }
    (offset == source.len())
        .then_some(())
        .ok_or(GgufError::InvalidSource)
}

fn reject_duplicate_header_names(encoded: &[u8], maximum_names: usize) -> Result<(), GgufError> {
    let length: [u8; 8] = encoded
        .get(..8)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(GgufError::InvalidSource)?;
    let header_length =
        usize::try_from(u64::from_le_bytes(length)).map_err(|_| GgufError::InvalidSource)?;
    if header_length > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(GgufError::InvalidSource);
    }
    let header_end = 8_usize
        .checked_add(header_length)
        .ok_or(GgufError::InvalidSource)?;
    let header = encoded.get(8..header_end).ok_or(GgufError::InvalidSource)?;
    let mut deserializer = serde_json::Deserializer::from_slice(header);
    deserializer
        .deserialize_map(UniqueHeaderVisitor { maximum_names })
        .map_err(|_| GgufError::InvalidSource)?;
    deserializer.end().map_err(|_| GgufError::InvalidSource)
}

struct UniqueHeaderVisitor {
    maximum_names: usize,
}

impl<'de> Visitor<'de> for UniqueHeaderVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a safetensors header with unique top-level names")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut names = BTreeSet::new();
        while let Some(name) = map.next_key::<String>()? {
            if names.len() >= self.maximum_names {
                return Err(de::Error::custom("too many safetensors header names"));
            }
            if !names.insert(name) {
                return Err(de::Error::custom("duplicate safetensors tensor name"));
            }
            map.next_value::<IgnoredAny>()?;
        }
        Ok(())
    }
}

fn writer_metadata(model: &ModelSpec) -> Result<Vec<(&'static str, MetadataValue)>, GgufError> {
    Ok(vec![
        ("general.architecture", MetadataValue::String("llama")),
        ("general.name", MetadataValue::String("inferspec-v0-proof")),
        ("general.alignment", MetadataValue::U32(32)),
        ("general.file_type", MetadataValue::U32(0)),
        ("llama.vocab_size", MetadataValue::U32(model.vocab_size())),
        (
            "llama.context_length",
            MetadataValue::U32(model.context_length()),
        ),
        (
            "llama.embedding_length",
            MetadataValue::U32(model.hidden_size()),
        ),
        ("llama.block_count", MetadataValue::U32(model.layer_count())),
        (
            "llama.feed_forward_length",
            MetadataValue::U32(model.intermediate_size()),
        ),
        (
            "llama.attention.head_count",
            MetadataValue::U32(model.query_head_count()),
        ),
        (
            "llama.attention.head_count_kv",
            MetadataValue::U32(model.kv_head_count()),
        ),
        (
            "llama.attention.key_length",
            MetadataValue::U32(model.head_dim()),
        ),
        (
            "llama.attention.value_length",
            MetadataValue::U32(model.head_dim()),
        ),
        (
            "llama.rope.dimension_count",
            MetadataValue::U32(model.head_dim()),
        ),
        (
            "llama.rope.freq_base",
            MetadataValue::F32(exact_f32(model.rope_theta()).ok_or(GgufError::Unsupported)?),
        ),
        ("llama.rope.scaling.type", MetadataValue::String("none")),
        (
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::F32(exact_f32(model.rms_norm_epsilon()).ok_or(GgufError::Unsupported)?),
        ),
        ("llama.attention.causal", MetadataValue::Bool(true)),
        ("tokenizer.ggml.model", MetadataValue::String("none")),
    ])
}

fn parser_metadata(model: &ModelSpec) -> Result<Vec<(&'static str, MetadataValue)>, GgufError> {
    let theta = exact_f32(model.rope_theta()).ok_or(GgufError::Unsupported)?;
    let epsilon = exact_f32(model.rms_norm_epsilon()).ok_or(GgufError::Unsupported)?;
    let alignment = u32::try_from(ALIGNMENT).map_err(|_| GgufError::Unsupported)?;
    Ok(vec![
        ("general.architecture", MetadataValue::String("llama")),
        ("general.name", MetadataValue::String("inferspec-v0-proof")),
        ("general.alignment", MetadataValue::U32(alignment)),
        ("general.file_type", MetadataValue::U32(GGML_TYPE_F32)),
        ("llama.vocab_size", MetadataValue::U32(3)),
        ("llama.context_length", MetadataValue::U32(4)),
        ("llama.embedding_length", MetadataValue::U32(4)),
        ("llama.block_count", MetadataValue::U32(1)),
        ("llama.feed_forward_length", MetadataValue::U32(6)),
        ("llama.attention.head_count", MetadataValue::U32(2)),
        ("llama.attention.head_count_kv", MetadataValue::U32(1)),
        ("llama.attention.key_length", MetadataValue::U32(2)),
        ("llama.attention.value_length", MetadataValue::U32(2)),
        ("llama.rope.dimension_count", MetadataValue::U32(2)),
        ("llama.rope.freq_base", MetadataValue::F32(theta)),
        ("llama.rope.scaling.type", MetadataValue::String("none")),
        (
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::F32(epsilon),
        ),
        ("llama.attention.causal", MetadataValue::Bool(true)),
        ("tokenizer.ggml.model", MetadataValue::String("none")),
    ])
}

fn writer_tensors(model: &ModelSpec, source: &[u8]) -> Result<Vec<ExportTensor>, GgufError> {
    let mut tensors = Vec::with_capacity(model.expected_tensors().len());
    let mut source_offset = 0_usize;
    let mut data_offset = 0_usize;
    for spec in model.expected_tensors() {
        let byte_count = tensor_byte_count(&spec).ok_or(GgufError::Unsupported)?;
        let source_end = source_offset
            .checked_add(byte_count)
            .ok_or(GgufError::Unsupported)?;
        let source_payload = source
            .get(source_offset..source_end)
            .ok_or(GgufError::InvalidSource)?;
        let payload = writer_payload(model, &spec, source_payload)?;
        let dimensions = spec
            .shape()
            .iter()
            .rev()
            .map(|value| u64::from(*value))
            .collect();
        tensors.push(ExportTensor {
            name: writer_tensor_name(spec.name())?,
            dimensions,
            offset: u64::try_from(data_offset).map_err(|_| GgufError::Unsupported)?,
            payload,
        });
        source_offset = source_end;
        data_offset = data_offset
            .checked_add(byte_count)
            .ok_or(GgufError::Unsupported)?;
        if tensors.len() < model.expected_tensors().len() {
            data_offset = align(data_offset, ALIGNMENT).ok_or(GgufError::Unsupported)?;
        }
    }
    if source_offset != source.len() {
        return Err(GgufError::InvalidSource);
    }
    Ok(tensors)
}

fn writer_tensor_name(canonical: &str) -> Result<String, GgufError> {
    match canonical {
        "model.embed_tokens.weight" => Ok("token_embd.weight".to_owned()),
        "model.norm.weight" => Ok("output_norm.weight".to_owned()),
        "lm_head.weight" => Ok("output.weight".to_owned()),
        _ => {
            let rest = canonical
                .strip_prefix("model.layers.")
                .ok_or(GgufError::Unsupported)?;
            let (layer, suffix) = rest.split_once('.').ok_or(GgufError::Unsupported)?;
            let mapped = match suffix {
                "input_layernorm.weight" => "attn_norm.weight",
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                _ => return Err(GgufError::Unsupported),
            };
            Ok(format!("blk.{layer}.{mapped}"))
        }
    }
}

fn parser_tensor_name(index: usize, tied: bool) -> Result<&'static str, GgufError> {
    let names = [
        "token_embd.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "output_norm.weight",
        "output.weight",
    ];
    if tied && index == 11 {
        return Err(GgufError::InvalidGguf);
    }
    names.get(index).copied().ok_or(GgufError::InvalidGguf)
}

fn writer_payload(
    model: &ModelSpec,
    spec: &TensorSpec,
    source: &[u8],
) -> Result<Vec<u8>, GgufError> {
    if spec.name().ends_with("self_attn.q_proj.weight") {
        permute_projection_rows(
            source,
            usize::try_from(model.query_head_count()).map_err(|_| GgufError::Unsupported)?,
            usize::try_from(model.head_dim()).map_err(|_| GgufError::Unsupported)?,
            usize::try_from(model.hidden_size()).map_err(|_| GgufError::Unsupported)? * 4,
        )
    } else if spec.name().ends_with("self_attn.k_proj.weight") {
        permute_projection_rows(
            source,
            usize::try_from(model.kv_head_count()).map_err(|_| GgufError::Unsupported)?,
            usize::try_from(model.head_dim()).map_err(|_| GgufError::Unsupported)?,
            usize::try_from(model.hidden_size()).map_err(|_| GgufError::Unsupported)? * 4,
        )
    } else {
        Ok(source.to_vec())
    }
}

fn parser_payload_matches(
    model: &ModelSpec,
    spec: &TensorSpec,
    source: &[u8],
    actual: &[u8],
) -> Result<bool, GgufError> {
    let columns = usize::try_from(model.hidden_size()).map_err(|_| GgufError::InvalidGguf)? * 4;
    let restored = if spec.name() == "model.layers.0.self_attn.q_proj.weight" {
        parser_inverse_projection_rows(actual, 2, 2, columns)?
    } else if spec.name() == "model.layers.0.self_attn.k_proj.weight" {
        parser_inverse_projection_rows(actual, 1, 2, columns)?
    } else {
        return Ok(actual == source);
    };
    Ok(restored == source)
}

fn tensor_byte_count(spec: &TensorSpec) -> Option<usize> {
    spec.shape().iter().try_fold(4_usize, |bytes, dimension| {
        bytes.checked_mul(usize::try_from(*dimension).ok()?)
    })
}

fn permute_projection_rows<T: Copy>(
    input: &[T],
    heads: usize,
    head_dimension: usize,
    columns: usize,
) -> Result<Vec<T>, GgufError> {
    projection_rows(input, heads, head_dimension, columns, false)
}

#[cfg(test)]
fn inverse_projection_rows<T: Copy>(
    input: &[T],
    heads: usize,
    head_dimension: usize,
    columns: usize,
) -> Result<Vec<T>, GgufError> {
    projection_rows(input, heads, head_dimension, columns, true)
}

fn parser_inverse_projection_rows<T: Copy>(
    llama: &[T],
    heads: usize,
    head_dimension: usize,
    columns: usize,
) -> Result<Vec<T>, GgufError> {
    if heads == 0 || columns == 0 || !head_dimension.is_multiple_of(2) {
        return Err(GgufError::InvalidGguf);
    }
    let expected = heads
        .checked_mul(head_dimension)
        .and_then(|rows| rows.checked_mul(columns))
        .ok_or(GgufError::InvalidGguf)?;
    if llama.len() != expected {
        return Err(GgufError::InvalidGguf);
    }
    let mut canonical = llama.to_vec();
    let half = head_dimension / 2;
    for head in 0..heads {
        let head_start = head * head_dimension;
        for pair in 0..half {
            for (canonical_row, llama_row) in [(pair, 2 * pair), (pair + half, 2 * pair + 1)] {
                let canonical_start = (head_start + canonical_row) * columns;
                let llama_start = (head_start + llama_row) * columns;
                canonical[canonical_start..canonical_start + columns]
                    .copy_from_slice(&llama[llama_start..llama_start + columns]);
            }
        }
    }
    Ok(canonical)
}

fn projection_rows<T: Copy>(
    input: &[T],
    heads: usize,
    head_dimension: usize,
    columns: usize,
    inverse: bool,
) -> Result<Vec<T>, GgufError> {
    if heads == 0 || head_dimension == 0 || !head_dimension.is_multiple_of(2) || columns == 0 {
        return Err(GgufError::Unsupported);
    }
    let expected = heads
        .checked_mul(head_dimension)
        .and_then(|rows| rows.checked_mul(columns))
        .ok_or(GgufError::Unsupported)?;
    if input.len() != expected {
        return Err(GgufError::InvalidSource);
    }
    let mut output = Vec::with_capacity(input.len());
    output.extend_from_slice(input);
    let half = head_dimension / 2;
    for head in 0..heads {
        let head_start = head * head_dimension;
        for pair in 0..half {
            let adjacent = [2 * pair, 2 * pair + 1];
            let split = [pair, pair + half];
            for lane in 0..2 {
                let (destination, source_row) = if inverse {
                    (split[lane], adjacent[lane])
                } else {
                    (adjacent[lane], split[lane])
                };
                let destination_start = (head_start + destination) * columns;
                let source_start = (head_start + source_row) * columns;
                output[destination_start..destination_start + columns]
                    .copy_from_slice(&input[source_start..source_start + columns]);
            }
        }
    }
    Ok(output)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the exporter admits only exact f64-to-f32 round trips"
)]
fn exact_f32(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    (f64::from(narrowed).to_bits() == value.to_bits()).then_some(narrowed)
}

fn push_string(encoded: &mut Vec<u8>, value: &str) -> Result<(), GgufError> {
    if value.len() > MAX_STRING_BYTES {
        return Err(GgufError::Unsupported);
    }
    push_u64(
        encoded,
        u64::try_from(value.len()).map_err(|_| GgufError::Unsupported)?,
    );
    encoded.extend_from_slice(value.as_bytes());
    Ok(())
}

fn push_u32(encoded: &mut Vec<u8>, value: u32) {
    encoded.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(encoded: &mut Vec<u8>, value: u64) {
    encoded.extend_from_slice(&value.to_le_bytes());
}

fn pad_zero(encoded: &mut Vec<u8>, alignment: usize) -> Result<(), GgufError> {
    let aligned = align(encoded.len(), alignment).ok_or(GgufError::Unsupported)?;
    encoded.resize(aligned, 0);
    Ok(())
}

fn align(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    value
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .position
            .checked_add(length)
            .ok_or(GgufError::InvalidGguf)?;
        let bytes = self
            .bytes
            .get(self.position..end)
            .ok_or(GgufError::InvalidGguf)?;
        self.position = end;
        Ok(bytes)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        self.take(1)?.first().copied().ok_or(GgufError::InvalidGguf)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let bytes: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| GgufError::InvalidGguf)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let bytes: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| GgufError::InvalidGguf)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn string(&mut self) -> Result<&'a str, GgufError> {
        let length = usize::try_from(self.u64()?).map_err(|_| GgufError::InvalidGguf)?;
        if length > MAX_STRING_BYTES {
            return Err(GgufError::InvalidGguf);
        }
        std::str::from_utf8(self.take(length)?).map_err(|_| GgufError::InvalidGguf)
    }
}

#[cfg(test)]
mod tests;
