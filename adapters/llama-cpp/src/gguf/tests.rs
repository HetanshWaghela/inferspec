use std::collections::BTreeMap;
use std::ops::Range;

use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec};
use serde::Serialize;

use super::{
    ALIGNMENT, CanonicalWeights, Cursor, GGUF_MAGIC, GgufError, MAX_GGUF_BYTES,
    MAX_SAFETENSORS_BYTES, MAX_SAFETENSORS_HEADER_BYTES, MetadataValue, align,
    derive_artifact_evidence, export_bytes, inverse_projection_rows,
    parser_inverse_projection_rows, permute_projection_rows, tensor_byte_count, verify_bytes,
    writer_metadata,
};

fn model_input(tied_embeddings: bool) -> DenseLlamaGqaV0Input {
    DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings,
    }
}

fn model(tied_embeddings: bool) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(model_input(tied_embeddings)).unwrap()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "the tiny fixture indices are exactly representable as f32"
)]
fn source(model: &ModelSpec) -> Vec<u8> {
    (0..model.parameter_count())
        .flat_map(|index| {
            let value = (index as f32 + 1.0) / 256.0;
            value.to_le_bytes()
        })
        .collect()
}

fn safetensors(model: &ModelSpec, source: &[u8]) -> Vec<u8> {
    #[derive(Serialize)]
    struct Header {
        dtype: &'static str,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }

    let mut offset = 0_usize;
    let mut headers = BTreeMap::new();
    for spec in model.expected_tensors() {
        let byte_count = spec
            .shape()
            .iter()
            .map(|dimension| usize::try_from(*dimension).unwrap())
            .product::<usize>()
            * 4;
        headers.insert(
            spec.name().to_owned(),
            Header {
                dtype: "F32",
                shape: spec
                    .shape()
                    .iter()
                    .map(|dimension| usize::try_from(*dimension).unwrap())
                    .collect(),
                data_offsets: [offset, offset + byte_count],
            },
        );
        offset += byte_count;
    }
    assert_eq!(offset, source.len());
    let header = serde_json::to_vec(&headers).unwrap();
    let padding = (8 - header.len() % 8) % 8;
    let mut encoded = u64::try_from(header.len() + padding)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    encoded.extend_from_slice(&header);
    encoded.extend(std::iter::repeat_n(b' ', padding));
    encoded.extend_from_slice(source);
    encoded
}

fn safetensors_header(encoded: &[u8]) -> serde_json::Map<String, serde_json::Value> {
    let length = usize::try_from(u64::from_le_bytes(encoded[..8].try_into().unwrap())).unwrap();
    serde_json::from_slice::<serde_json::Value>(&encoded[8..8 + length])
        .unwrap()
        .as_object()
        .unwrap()
        .clone()
}

fn safetensors_with_header(
    header: &serde_json::Map<String, serde_json::Value>,
    source: &[u8],
) -> Vec<u8> {
    let header = serde_json::to_vec(header).unwrap();
    let padding = (8 - header.len() % 8) % 8;
    let mut encoded = u64::try_from(header.len() + padding)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    encoded.extend_from_slice(&header);
    encoded.extend(std::iter::repeat_n(b' ', padding));
    encoded.extend_from_slice(source);
    encoded
}

fn safetensors_with_duplicate_name(encoded: &[u8], source: &[u8]) -> Vec<u8> {
    let header = safetensors_header(encoded);
    let (name, value) = header.iter().next().unwrap();
    let original = serde_json::to_string(&header).unwrap();
    let duplicate = format!(
        "{{{}:{},{}}}",
        serde_json::to_string(name).unwrap(),
        serde_json::to_string(value).unwrap(),
        &original[1..original.len() - 1]
    );
    let padding = (8 - duplicate.len() % 8) % 8;
    let mut result = u64::try_from(duplicate.len() + padding)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    result.extend_from_slice(duplicate.as_bytes());
    result.extend(std::iter::repeat_n(b' ', padding));
    result.extend_from_slice(source);
    result
}

#[test]
fn export_is_byte_identical_and_independently_verifiable() {
    for tied in [false, true] {
        let model = model(tied);
        let source = source(&model);
        let safetensors = safetensors(&model, &source);
        let weights = CanonicalWeights::new(&model, &source, &safetensors).unwrap();
        let first = export_bytes(&weights).unwrap();
        let second = export_bytes(&weights).unwrap();
        assert_eq!(first, second);

        let verified = verify_bytes(&weights, &first).unwrap();
        assert_eq!(verified.byte_length(), first.len());
        assert_eq!(verified.tensor_count(), if tied { 11 } else { 12 });
        assert_eq!(verified.alignment(), 32);
        assert_eq!(
            verified.digest(),
            inferspec_schema::BlobDigest::digest(&first)
        );
        assert_eq!(
            verified.digest().to_string(),
            if tied {
                "b7554ca5d644e4ea4ca3b68934f0195c20f2b6714c512fe3db5db9943ca5511c"
            } else {
                "a143b0773b1b2799a6b54ad78238b70675d2eae4d9062f391b9ba8f51278b769"
            }
        );
        let evidence = derive_artifact_evidence(&model, &source, &safetensors).unwrap();
        assert_eq!(evidence.byte_length(), verified.byte_length());
        assert_eq!(evidence.tensor_count(), verified.tensor_count());
        assert_eq!(evidence.alignment(), verified.alignment());
        assert_eq!(evidence.digest(), verified.digest());
        assert!(evidence.byte_length() < MAX_GGUF_BYTES);
        eprintln!(
            "derived_gguf_tied={tied} byte_length={} tensor_count={} digest={}",
            evidence.byte_length(),
            evidence.tensor_count(),
            evidence.digest()
        );
    }
}

#[test]
fn every_nonexact_capability_is_rejected_before_artifact_parsing() {
    let mut inputs = Vec::new();
    for mutate in [
        |input: &mut DenseLlamaGqaV0Input| input.vocab_size = 4,
        |input: &mut DenseLlamaGqaV0Input| input.context_length = 5,
        |input: &mut DenseLlamaGqaV0Input| input.layer_count = 2,
        |input: &mut DenseLlamaGqaV0Input| input.hidden_size = 8,
        |input: &mut DenseLlamaGqaV0Input| input.query_head_count = 1,
        |input: &mut DenseLlamaGqaV0Input| input.kv_head_count = 2,
        |input: &mut DenseLlamaGqaV0Input| input.intermediate_size = 8,
        |input: &mut DenseLlamaGqaV0Input| input.rms_norm_epsilon = 0.1,
        |input: &mut DenseLlamaGqaV0Input| input.rope_theta = 10_000.1,
    ] {
        let mut input = model_input(false);
        mutate(&mut input);
        inputs.push(input);
    }

    for input in inputs {
        let model = ModelSpec::dense_llama_gqa_v0(input).unwrap();
        assert_eq!(
            derive_artifact_evidence(&model, &[0], &[0]),
            Err(GgufError::Unsupported)
        );
    }
}

#[test]
fn q_and_k_permutation_is_head_local_exact_and_invertible() {
    for heads in 1..=4 {
        for head_dimension in [2, 4, 6, 8] {
            let rows = heads * head_dimension;
            let columns = 3;
            let input = (0..rows * columns)
                .map(|value| u32::try_from(value).unwrap())
                .collect::<Vec<_>>();
            let permuted = permute_projection_rows(&input, heads, head_dimension, columns).unwrap();
            let restored =
                inverse_projection_rows(&permuted, heads, head_dimension, columns).unwrap();
            assert_eq!(restored, input);
            for head in 0..heads {
                let start = head * head_dimension * columns;
                let end = start + head_dimension * columns;
                assert!(permuted[start..end].iter().all(|value| {
                    let value = usize::try_from(*value).unwrap();
                    (start..end).contains(&value)
                }));
            }
        }
    }

    let input = (0_u32..24).collect::<Vec<_>>();
    assert_eq!(
        permute_projection_rows(&input, 2, 4, 3).unwrap(),
        [
            0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11, 12, 13, 14, 18, 19, 20, 15, 16, 17, 21, 22, 23
        ]
    );

    let canonical = (0_u32..24).collect::<Vec<_>>();
    let correct = permute_projection_rows(&canonical, 2, 4, 3).unwrap();
    assert_eq!(
        parser_inverse_projection_rows(&correct, 2, 4, 3).unwrap(),
        canonical
    );
    assert_ne!(
        parser_inverse_projection_rows(&canonical, 2, 4, 3).unwrap(),
        canonical,
        "an unpermuted writer fault must not validate"
    );
    let wrong_head_count = permute_projection_rows(&canonical, 1, 8, 3).unwrap();
    assert_ne!(
        parser_inverse_projection_rows(&wrong_head_count, 2, 4, 3).unwrap(),
        canonical,
        "substituting Q/K head counts must not validate"
    );
    let mut cross_head = correct.clone();
    cross_head.swap(0, 12);
    assert_ne!(
        parser_inverse_projection_rows(&cross_head, 2, 4, 3).unwrap(),
        canonical,
        "cross-head mixing must not validate"
    );

    for invalid in [
        permute_projection_rows(&[0_u8], 0, 2, 1),
        permute_projection_rows(&[0_u8], 1, 0, 1),
        permute_projection_rows(&[0_u8], 1, 3, 1),
        permute_projection_rows(&[0_u8], 1, 2, 0),
        permute_projection_rows(&[0_u8], usize::MAX, 2, 2),
        permute_projection_rows(&[0_u8], 1, usize::MAX - 1, 3),
        permute_projection_rows(&[0_u8], 1, 2, usize::MAX),
        parser_inverse_projection_rows(&[0_u8], 0, 2, 1),
        parser_inverse_projection_rows(&[0_u8], 1, 3, 1),
        parser_inverse_projection_rows(&[0_u8], 1, 2, 0),
        parser_inverse_projection_rows(&[0_u8], usize::MAX, 2, 2),
        parser_inverse_projection_rows(&[0_u8], 1, usize::MAX - 1, 3),
        parser_inverse_projection_rows(&[0_u8], 1, 2, usize::MAX),
    ] {
        assert!(invalid.is_err());
    }
}

#[test]
fn malformed_or_changed_gguf_never_verifies() {
    let model = model(false);
    let source = source(&model);
    let safetensors = safetensors(&model, &source);
    let weights = CanonicalWeights::new(&model, &source, &safetensors).unwrap();
    let encoded = export_bytes(&weights).unwrap();
    for offset in [0, 4, 8, 16, encoded.len() / 2, encoded.len() - 1] {
        let mut changed = encoded.clone();
        changed[offset] ^= 1;
        assert!(verify_bytes(&weights, &changed).is_err(), "offset {offset}");
    }
    for length in [0, 4, 24, encoded.len() - 1] {
        assert!(verify_bytes(&weights, &encoded[..length]).is_err());
    }
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(verify_bytes(&weights, &trailing).is_err());
}

#[test]
fn canonical_safetensors_must_match_source_exactly() {
    let model = model(false);
    let source = source(&model);
    let encoded = safetensors(&model, &source);
    assert!(CanonicalWeights::new(&model, &source, &encoded).is_ok());

    let mut changed_source = source.clone();
    changed_source[0] ^= 1;
    assert!(CanonicalWeights::new(&model, &changed_source, &encoded).is_err());

    let mut changed_safe = encoded.clone();
    *changed_safe.last_mut().unwrap() ^= 1;
    assert!(CanonicalWeights::new(&model, &source, &changed_safe).is_err());

    let mut nonfinite = source.clone();
    nonfinite[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let nonfinite_safe = safetensors(&model, &nonfinite);
    assert!(CanonicalWeights::new(&model, &nonfinite, &nonfinite_safe).is_err());

    assert!(CanonicalWeights::new(&model, &source[..source.len() - 1], &encoded).is_err());

    let header = safetensors_header(&encoded);
    let first_name = header.iter().next().unwrap().0.clone();

    let mut wrong_dtype = header.clone();
    wrong_dtype[&first_name]["dtype"] = serde_json::Value::String("F16".to_owned());
    let wrong_dtype = safetensors_with_header(&wrong_dtype, &source);
    assert!(CanonicalWeights::new(&model, &source, &wrong_dtype).is_err());

    let mut wrong_shape = header.clone();
    wrong_shape[&first_name]["shape"][0] = serde_json::Value::from(1);
    let wrong_shape = safetensors_with_header(&wrong_shape, &source);
    assert!(CanonicalWeights::new(&model, &source, &wrong_shape).is_err());

    let mut missing = header.clone();
    let first_value = missing.remove(&first_name).unwrap();
    let missing = safetensors_with_header(&missing, &source);
    assert!(CanonicalWeights::new(&model, &source, &missing).is_err());

    let mut unknown = header.clone();
    unknown.remove(&first_name);
    unknown.insert("unknown.weight".to_owned(), first_value.clone());
    let unknown = safetensors_with_header(&unknown, &source);
    assert!(CanonicalWeights::new(&model, &source, &unknown).is_err());

    let mut extra = header;
    extra.insert("unknown.weight".to_owned(), first_value);
    let extra = safetensors_with_header(&extra, &source);
    assert!(CanonicalWeights::new(&model, &source, &extra).is_err());

    let duplicate = safetensors_with_duplicate_name(&encoded, &source);
    assert!(CanonicalWeights::new(&model, &source, &duplicate).is_err());

    let total_cap_plus_one = vec![0_u8; MAX_SAFETENSORS_BYTES + 1];
    assert!(CanonicalWeights::new(&model, &source, &total_cap_plus_one).is_err());

    let mut header_cap_plus_one = u64::try_from(MAX_SAFETENSORS_HEADER_BYTES + 1)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    header_cap_plus_one.resize(8 + MAX_SAFETENSORS_HEADER_BYTES + 1, b' ');
    assert!(CanonicalWeights::new(&model, &source, &header_cap_plus_one).is_err());

    let mut excessive_names = safetensors_header(&encoded);
    excessive_names.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt"}),
    );
    excessive_names.insert("unknown.weight".to_owned(), serde_json::json!({}));
    let excessive_names = safetensors_with_header(&excessive_names, &source);
    assert!(CanonicalWeights::new(&model, &source, &excessive_names).is_err());
}

struct TestLayout {
    metadata_keys: Vec<Range<usize>>,
    metadata_types: Vec<usize>,
    metadata_values: Vec<Range<usize>>,
    tensor_names: Vec<Range<usize>>,
    tensor_ranks: Vec<usize>,
    tensor_dimensions: Vec<usize>,
    tensor_types: Vec<usize>,
    tensor_offsets: Vec<usize>,
    header_padding: Range<usize>,
    payloads: Vec<Range<usize>>,
    tensor_padding: Vec<Range<usize>>,
}

fn layout(model: &ModelSpec, encoded: &[u8]) -> TestLayout {
    let mut cursor = Cursor::new(encoded);
    assert_eq!(cursor.take(4).unwrap(), GGUF_MAGIC);
    cursor.take(20).unwrap();
    let mut metadata_keys = Vec::new();
    let mut metadata_types = Vec::new();
    let mut metadata_values = Vec::new();
    for (_, value) in writer_metadata(model).unwrap() {
        let length = usize::try_from(cursor.u64().unwrap()).unwrap();
        let key_start = cursor.position;
        cursor.take(length).unwrap();
        metadata_keys.push(key_start..cursor.position);
        metadata_types.push(cursor.position);
        cursor.u32().unwrap();
        let start = cursor.position;
        match value {
            MetadataValue::U32(_) | MetadataValue::F32(_) => {
                cursor.take(4).unwrap();
            }
            MetadataValue::Bool(_) => {
                cursor.take(1).unwrap();
            }
            MetadataValue::String(_) => {
                let length = usize::try_from(cursor.u64().unwrap()).unwrap();
                cursor.take(length).unwrap();
            }
        }
        metadata_values.push(start..cursor.position);
    }
    let specs = model.expected_tensors().collect::<Vec<_>>();
    let mut tensor_names = Vec::new();
    let mut tensor_ranks = Vec::new();
    let mut tensor_dimensions = Vec::new();
    let mut tensor_types = Vec::new();
    let mut tensor_offsets = Vec::new();
    for spec in &specs {
        let length = usize::try_from(cursor.u64().unwrap()).unwrap();
        let name_start = cursor.position;
        cursor.take(length).unwrap();
        tensor_names.push(name_start..cursor.position);
        tensor_ranks.push(cursor.position);
        cursor.u32().unwrap();
        tensor_dimensions.push(cursor.position);
        cursor.take(spec.shape().len() * 8).unwrap();
        tensor_types.push(cursor.position);
        cursor.u32().unwrap();
        tensor_offsets.push(cursor.position);
        cursor.u64().unwrap();
    }
    let data_start = align(cursor.position, ALIGNMENT).unwrap();
    let header_padding = cursor.position..data_start;
    cursor.position = data_start;
    let mut payloads = Vec::new();
    let mut tensor_padding = Vec::new();
    for (index, spec) in specs.iter().enumerate() {
        let start = cursor.position;
        cursor.take(tensor_byte_count(spec).unwrap()).unwrap();
        payloads.push(start..cursor.position);
        if index + 1 < specs.len() {
            let next = align(cursor.position, ALIGNMENT).unwrap();
            tensor_padding.push(cursor.position..next);
            cursor.position = next;
        }
    }
    assert_eq!(cursor.position, encoded.len());
    TestLayout {
        metadata_keys,
        metadata_types,
        metadata_values,
        tensor_names,
        tensor_ranks,
        tensor_dimensions,
        tensor_types,
        tensor_offsets,
        header_padding,
        payloads,
        tensor_padding,
    }
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one table-like mutation matrix guards the complete derived format boundary"
)]
fn targeted_structure_and_payload_mutations_fail_closed() {
    let untied_model = model(false);
    let untied_source = source(&untied_model);
    let untied_safe = safetensors(&untied_model, &untied_source);
    let weights = CanonicalWeights::new(&untied_model, &untied_source, &untied_safe).unwrap();
    let encoded = export_bytes(&weights).unwrap();
    let layout = layout(&untied_model, &encoded);
    let rejects = |changed: &[u8]| assert!(verify_bytes(&weights, changed).is_err());

    for (offset, value) in [(4, 2_u32), (4, 4), (8, u32::MAX)] {
        let mut changed = encoded.clone();
        put_u32(&mut changed, offset, value);
        rejects(&changed);
    }
    for offset in [8, 16] {
        let mut changed = encoded.clone();
        put_u64(&mut changed, offset, u64::MAX);
        rejects(&changed);
    }
    for range in &layout.metadata_keys {
        let mut changed = encoded.clone();
        changed[range.start] ^= 1;
        rejects(&changed);

        let mut oversized = encoded.clone();
        put_u64(&mut oversized, range.start - 8, u64::MAX);
        rejects(&oversized);
    }
    let mut duplicate = encoded.clone();
    let replacement = encoded[layout.metadata_keys[5].clone()].to_vec();
    assert_eq!(replacement.len(), layout.metadata_keys[0].len());
    duplicate[layout.metadata_keys[0].clone()].copy_from_slice(&replacement);
    rejects(&duplicate);

    for offset in &layout.metadata_types {
        let mut changed = encoded.clone();
        put_u32(&mut changed, *offset, u32::MAX);
        rejects(&changed);
    }
    for range in &layout.metadata_values {
        let mut changed = encoded.clone();
        changed[range.start] ^= 1;
        rejects(&changed);
    }
    for range in &layout.tensor_names {
        let mut changed = encoded.clone();
        changed[range.start] ^= 1;
        rejects(&changed);

        let mut oversized = encoded.clone();
        put_u64(&mut oversized, range.start - 8, u64::MAX);
        rejects(&oversized);
    }
    for offset in &layout.tensor_ranks {
        let mut changed = encoded.clone();
        put_u32(&mut changed, *offset, u32::MAX);
        rejects(&changed);
    }
    for offset in &layout.tensor_dimensions {
        for dimension in [0, u64::MAX] {
            let mut changed = encoded.clone();
            put_u64(&mut changed, *offset, dimension);
            rejects(&changed);
        }
    }
    for offset in &layout.tensor_types {
        let mut changed = encoded.clone();
        put_u32(&mut changed, *offset, 1);
        rejects(&changed);
    }
    for offset in &layout.tensor_offsets {
        let current = u64::from_le_bytes(
            encoded[*offset..*offset + 8]
                .try_into()
                .expect("tensor offsets have exact width"),
        );
        for tensor_offset in [current ^ 1, current.saturating_add(32), u64::MAX] {
            let mut changed = encoded.clone();
            put_u64(&mut changed, *offset, tensor_offset);
            rejects(&changed);
        }
    }
    assert!(!layout.header_padding.is_empty());
    let mut header_padding = encoded.clone();
    header_padding[layout.header_padding.start] = 1;
    rejects(&header_padding);
    for range in &layout.tensor_padding {
        if !range.is_empty() {
            let mut changed = encoded.clone();
            changed[range.start] = 1;
            rejects(&changed);
        }
    }
    for range in &layout.payloads {
        let mut changed = encoded.clone();
        changed[range.start] ^= 1;
        rejects(&changed);
    }
    let mut nonfinite = encoded.clone();
    nonfinite[layout.payloads[0].start..layout.payloads[0].start + 4]
        .copy_from_slice(&f32::NAN.to_le_bytes());
    rejects(&nonfinite);

    let too_large = vec![0_u8; MAX_GGUF_BYTES + 1];
    rejects(&too_large);

    let tied_model = model(true);
    let tied_source = source(&tied_model);
    let tied_safe = safetensors(&tied_model, &tied_source);
    let tied = CanonicalWeights::new(&tied_model, &tied_source, &tied_safe).unwrap();
    let tied_encoded = export_bytes(&tied).unwrap();
    assert!(verify_bytes(&weights, &tied_encoded).is_err());
    assert!(verify_bytes(&tied, &encoded).is_err());
}
