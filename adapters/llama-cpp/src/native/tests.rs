use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroU32;
use std::sync::{Mutex, MutexGuard};

use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde::Serialize;
use tempfile::TempDir;

use super::{
    BridgeStatus, StockError, bridge_forced_exception_status, bridge_null_argument_statuses,
    model_load_count, stock_execute_in,
};

fn native_test_guard() -> MutexGuard<'static, ()> {
    static NATIVE_TEST_LOCK: Mutex<()> = Mutex::new(());
    NATIVE_TEST_LOCK.lock().unwrap()
}

fn model(tied_embeddings: bool) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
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
    })
    .unwrap()
}

fn source(model: &ModelSpec, zero: bool) -> Vec<u8> {
    (0..model.parameter_count())
        .flat_map(|index| {
            let value = if zero {
                0.0
            } else {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "the exact tiny-fixture index is representable as f32"
                )]
                let value = (index as f32 + 1.0) / 256.0;
                value
            };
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

fn execute(tied: bool, zero: bool, scenario: &ScenarioSpec) -> super::StockRun {
    let model = model(tied);
    let source = source(&model, zero);
    let safetensors = safetensors(&model, &source);
    let directory = TempDir::new().unwrap();
    stock_execute_in(directory.path(), &model, &source, &safetensors, scenario).unwrap()
}

fn directory_is_empty(directory: &TempDir) -> bool {
    fs::read_dir(directory.path()).unwrap().next().is_none()
}

#[test]
fn stock_loader_runtime_and_every_submitted_parameter_are_exact() {
    let _guard = native_test_guard();
    for tied in [false, true] {
        let before = model_load_count();
        let run = execute(
            tied,
            true,
            &ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        );
        assert_eq!(model_load_count(), before + 1);
        assert_eq!(run.token_ids, [0, 0, 0]);
        assert_eq!(run.committed_positions, 2);
        assert!(run.logits.iter().all(|value| value.to_bits() == 0));

        let model = run.evidence.model;
        assert_eq!(model.training_context, 4);
        assert_eq!(model.embedding_length, 4);
        assert_eq!(model.layer_count, 1);
        assert_eq!(model.query_heads, 2);
        assert_eq!(model.kv_heads, 1);
        assert_eq!(model.vocabulary_size, 3);

        let submitted = run.evidence.submitted;
        assert_eq!(submitted.model_devices, 1);
        assert_eq!(submitted.gpu_layers, 0);
        assert_eq!(submitted.split_mode, 0);
        assert_eq!(submitted.main_gpu, 0);
        assert!(submitted.null_tensor_buffer_overrides);
        assert!(submitted.null_tensor_split);
        assert!(submitted.null_progress_callback);
        assert!(submitted.null_progress_user_data);
        assert!(submitted.null_metadata_overrides);
        assert!(!submitted.vocabulary_only);
        assert!(!submitted.mmap);
        assert!(!submitted.direct_io);
        assert!(!submitted.mlock);
        assert!(submitted.check_tensors);
        assert!(!submitted.extra_buffers);
        assert!(!submitted.no_host);
        assert!(!submitted.no_allocation);

        assert_eq!(submitted.context, 4);
        assert_eq!(submitted.batch, 1);
        assert_eq!(submitted.microbatch, 1);
        assert_eq!(submitted.sequences, 1);
        assert_eq!(submitted.recurrent_snapshots, 0);
        assert_eq!(submitted.maximum_outputs, 1);
        assert_eq!(submitted.threads, 1);
        assert_eq!(submitted.batch_threads, 1);
        assert_eq!(submitted.context_type, 0);
        assert_eq!(submitted.rope_scaling_type, 0);
        assert_eq!(submitted.pooling_type, 0);
        assert_eq!(submitted.attention_type, 0);
        assert_eq!(submitted.flash_attention_type, 0);
        assert_eq!(submitted.rope_base_bits, 10_000.0_f32.to_bits());
        assert_eq!(submitted.rope_scale_bits, 1.0_f32.to_bits());
        assert_eq!(submitted.yarn_extension_bits, 0.0_f32.to_bits());
        assert_eq!(submitted.yarn_attention_bits, 1.0_f32.to_bits());
        assert_eq!(submitted.yarn_beta_fast_bits, 0.0_f32.to_bits());
        assert_eq!(submitted.yarn_beta_slow_bits, 0.0_f32.to_bits());
        assert_eq!(submitted.yarn_original_context, 4);
        assert_eq!(submitted.defragmentation_bits, 0.0_f32.to_bits());
        assert!(submitted.null_evaluation_callback);
        assert!(submitted.null_evaluation_user_data);
        assert_eq!(submitted.key_type, 0);
        assert_eq!(submitted.value_type, 0);
        assert!(submitted.null_abort_callback);
        assert!(submitted.null_abort_user_data);
        assert!(!submitted.embeddings);
        assert!(!submitted.offload_kqv);
        assert!(submitted.performance_disabled);
        assert!(!submitted.operation_offload);
        assert!(submitted.full_swa);
        assert!(!submitted.unified_kv);
        assert!(submitted.null_samplers);
        assert_eq!(submitted.sampler_count, 0);
        assert!(submitted.null_other_context);

        let effective = run.evidence.effective;
        assert_eq!(effective.context, 256);
        assert_eq!(effective.context_per_sequence, 256);
        assert_eq!(effective.batch, 1);
        assert_eq!(effective.microbatch, 1);
        assert_eq!(effective.sequences, 1);
        assert_eq!(effective.threads, 1);
        assert_eq!(effective.batch_threads, 1);
        assert_eq!(effective.device_count, 1);
        assert_eq!(effective.cpu_device_count, 1);
        assert!(!effective.gpu_offload);
        assert!(!effective.rpc);
    }
}

#[test]
fn stock_prefill_decode_ties_and_repeatability_preserve_r7() {
    let _guard = native_test_guard();
    let cases = [
        ScenarioSpec::prefill(vec![0]).unwrap(),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(1).unwrap()).unwrap(),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
    ];
    for scenario in cases {
        let first = execute(false, false, &scenario);
        let second = execute(false, false, &scenario);
        assert_eq!(first.logits, second.logits);
        assert_eq!(first.token_ids, second.token_ids);
        assert_eq!(
            first.committed_positions,
            u32::try_from(scenario.tokens().len()).unwrap()
                + scenario.max_new_tokens().map_or(0, |steps| steps.get() - 1)
        );
        assert!(first.logits.iter().all(|value| value.is_finite()));
    }

    let tied = execute(
        false,
        true,
        &ScenarioSpec::decode(vec![2], NonZeroU32::new(2).unwrap()).unwrap(),
    );
    assert_eq!(tied.token_ids, [2, 0, 0]);
}

#[test]
fn invalid_source_never_reaches_the_native_loader() {
    let _guard = native_test_guard();
    let model = model(false);
    let mut source = source(&model, false);
    let safetensors = safetensors(&model, &source);
    source[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let directory = TempDir::new().unwrap();
    let before = model_load_count();
    assert_eq!(
        stock_execute_in(directory.path(), &model, &source, &safetensors, &scenario),
        Err(StockError::InvalidArtifact)
    );
    assert_eq!(model_load_count(), before);
    assert!(directory_is_empty(&directory));
}

#[test]
fn unsupported_case_is_rejected_before_source_or_output_work() {
    let _guard = native_test_guard();
    let model = model(false);
    let scenario = ScenarioSpec::decode(vec![0, 0, 0, 0], NonZeroU32::new(2).unwrap()).unwrap();
    let directory = TempDir::new().unwrap();
    let before = model_load_count();
    assert_eq!(
        stock_execute_in(directory.path(), &model, &[], &[], &scenario),
        Err(StockError::Unsupported)
    );
    assert_eq!(model_load_count(), before);
    assert!(directory_is_empty(&directory));
}

#[test]
fn derived_artifact_is_removed_after_success() {
    let _guard = native_test_guard();
    let model = model(false);
    let source = source(&model, false);
    let safetensors = safetensors(&model, &source);
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let directory = TempDir::new().unwrap();
    stock_execute_in(directory.path(), &model, &source, &safetensors, &scenario).unwrap();
    assert!(directory_is_empty(&directory));
}

#[test]
fn cxx_exceptions_are_contained_at_the_c_abi() {
    let _guard = native_test_guard();
    assert!(bridge_forced_exception_status().is_exception());
    assert_eq!(
        bridge_null_argument_statuses(),
        [BridgeStatus::INVALID_ARGUMENT; 2]
    );
}
