//! Hand-authored acceptance cases for the v0 mathematical reference.

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use inferspec_reference::{ReferenceModel, SourceWeights};
use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};

fn tiny_model(tied_embeddings: bool) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 4,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 0.75,
        rope_theta: 10_000.0,
        tied_embeddings,
    })
    .unwrap()
}

fn exact_weights(model: &ModelSpec) -> (Vec<u8>, BTreeMap<String, Vec<f32>>) {
    let mut tensors = BTreeMap::new();
    for spec in model.expected_tensors() {
        let len = spec
            .shape()
            .iter()
            .map(|&dimension| dimension as usize)
            .product();
        let mut values = vec![0.0_f32; len];
        if spec.name().ends_with("layernorm.weight") || spec.name() == "model.norm.weight" {
            values.fill(1.0);
        }
        if spec.name() == "model.embed_tokens.weight" {
            values[0] = 1.0;
        }
        tensors.insert(spec.name().to_owned(), values);
    }
    let bytes = encode_weights(model, &tensors);
    (bytes, tensors)
}

fn encode_weights(model: &ModelSpec, tensors: &BTreeMap<String, Vec<f32>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for spec in model.expected_tensors() {
        for value in &tensors[spec.name()] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    bytes
}

#[test]
fn exact_full_forward_matches_hand_authored_intermediates() {
    let model = tiny_model(true);
    let (bytes, _) = exact_weights(&model);
    let weights = SourceWeights::from_bytes(&model, &bytes).unwrap();
    let reference = ReferenceModel::new(model, weights).unwrap();
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let run = reference.evaluate(&scenario).unwrap();

    assert_eq!(run.token_ids(), &[0]);
    assert_eq!(run.committed_positions(), 1);
    assert_eq!(
        run.last_values("embedding_out").unwrap(),
        &[1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(run.last_values("block[0].attn_out").unwrap(), &[0.0; 4]);
    assert_eq!(run.last_values("block[0].mlp_out").unwrap(), &[0.0; 4]);
    assert_eq!(
        run.last_values("block[0].resid_out").unwrap(),
        &[1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        run.last_values("final_norm_out").unwrap(),
        &[1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(run.last_values("logits").unwrap(), &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(
        run.last_values("filtered_logits").unwrap(),
        &[1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(run.state_digest().len(), 64);
}

#[test]
fn decode_keeps_the_last_emission_pending_and_breaks_exact_ties_by_lowest_id() {
    let model = tiny_model(true);
    let (bytes, _) = exact_weights(&model);
    let weights = SourceWeights::from_bytes(&model, &bytes).unwrap();
    let reference = ReferenceModel::new(model, weights).unwrap();
    let scenario = ScenarioSpec::decode(vec![1], NonZeroU32::new(2).unwrap()).unwrap();
    let run = reference.evaluate(&scenario).unwrap();

    assert_eq!(run.token_ids(), &[1, 0, 0]);
    assert_eq!(run.committed_positions(), 2);
    assert_eq!(run.last_values("logits").unwrap(), &[1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn source_loader_rejects_wrong_lengths_and_nonfinite_values() {
    let model = tiny_model(false);
    let (mut bytes, _) = exact_weights(&model);
    assert!(SourceWeights::from_bytes(&model, &bytes[..bytes.len() - 1]).is_err());

    bytes[..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert!(SourceWeights::from_bytes(&model, &bytes).is_err());
}

#[test]
fn evaluator_rejects_scenarios_not_bound_to_its_model() {
    let model = tiny_model(true);
    let (bytes, _) = exact_weights(&model);
    let weights = SourceWeights::from_bytes(&model, &bytes).unwrap();
    let reference = ReferenceModel::new(model, weights).unwrap();

    let out_of_vocabulary = ScenarioSpec::prefill(vec![4]).unwrap();
    assert!(reference.evaluate(&out_of_vocabulary).is_err());

    let beyond_context = ScenarioSpec::prefill(vec![0, 0, 0, 0, 0]).unwrap();
    assert!(reference.evaluate(&beyond_context).is_err());
}

#[test]
fn weights_cannot_be_rebound_to_a_same_inventory_different_shape_model() {
    let source_model = tiny_model(true);
    let (bytes, _) = exact_weights(&source_model);
    let weights = SourceWeights::from_bytes(&source_model, &bytes).unwrap();
    let different_shape = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 4,
        context_length: 4,
        layer_count: 1,
        hidden_size: 8,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 0.75,
        rope_theta: 10_000.0,
        tied_embeddings: true,
    })
    .unwrap();

    assert!(ReferenceModel::new(different_shape, weights).is_err());
}

#[test]
fn rms_norm_uses_multiply_then_divide_not_a_reciprocal_rewrite() {
    let input = [
        f64::from(f32::from_bits(0xc00c_c64c)),
        f64::from(f32::from_bits(0x40fa_d210)),
        f64::from(f32::from_bits(0x40eb_33fb)),
        f64::from(f32::from_bits(0x408d_1712)),
    ];
    let weights = [f64::from(f32::from_bits(0xc10a_9a3b)), 1.0, 1.0, 1.0];
    let normalized =
        inferspec_reference::golden_operators::ordered_rms_norm(&input, &weights, 1.0e-5).unwrap();

    assert_eq!(normalized[0].to_bits(), 0x4009_ca54_2220_cd40);

    let mut squares = 0.0;
    for value in input {
        squares += value * value;
    }
    let reciprocal_rewrite = weights[0] * (input[0] * (1.0 / libm::sqrt(squares / 4.0 + 1.0e-5)));
    assert_eq!(reciprocal_rewrite.to_bits(), 0x4009_ca54_2220_cd41);
}

#[test]
fn nonfinite_primitives_fail_even_when_the_final_formula_would_look_finite() {
    assert!(
        inferspec_reference::golden_operators::ordered_rms_norm(
            &[f64::MAX, f64::MAX],
            &[1.0, 1.0],
            1.0,
        )
        .is_err()
    );
    assert!(inferspec_reference::golden_operators::ordered_silu(-1_000.0).is_err());
}

#[test]
fn source_f32_bits_promote_exactly_and_preserve_negative_zero() {
    let model = tiny_model(true);
    let (_, mut tensors) = exact_weights(&model);
    let embedding = tensors.get_mut("model.embed_tokens.weight").unwrap();
    embedding[0] = f32::from_bits(0x3f80_0001);
    embedding[1] = -0.0;
    let weights = SourceWeights::from_bytes(&model, &encode_weights(&model, &tensors)).unwrap();
    let run = ReferenceModel::new(model, weights)
        .unwrap()
        .evaluate(&ScenarioSpec::prefill(vec![0]).unwrap())
        .unwrap();

    let embedding = run.last_values("embedding_out").unwrap();
    assert_eq!(
        embedding[0].to_bits(),
        f64::from(f32::from_bits(0x3f80_0001)).to_bits()
    );
    assert_eq!(embedding[1].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn evaluator_preserves_a_nonzero_binary64_subnormal() {
    let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 4,
        context_length: 1,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: f64::MAX,
        rope_theta: 10_000.0,
        tied_embeddings: true,
    })
    .unwrap();
    let (_, mut tensors) = exact_weights(&model);
    tensors
        .get_mut("model.layers.0.mlp.gate_proj.weight")
        .unwrap()[0] = 1.0e-15;
    tensors
        .get_mut("model.layers.0.mlp.up_proj.weight")
        .unwrap()[0] = 1.0;
    let weights = SourceWeights::from_bytes(&model, &encode_weights(&model, &tensors)).unwrap();
    let run = ReferenceModel::new(model, weights)
        .unwrap()
        .evaluate(&ScenarioSpec::prefill(vec![0]).unwrap())
        .unwrap();

    assert_eq!(
        run.last_values("block[0].mlp_product").unwrap()[0].to_bits(),
        1
    );
}

#[test]
fn one_position_gqa_and_swiglu_have_pinned_intermediates() {
    let model = tiny_model(true);
    let (_, mut tensors) = exact_weights(&model);
    tensors.insert(
        "model.layers.0.self_attn.v_proj.weight".to_owned(),
        vec![2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
    );
    tensors.insert(
        "model.layers.0.self_attn.o_proj.weight".to_owned(),
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight".to_owned(),
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    tensors.insert(
        "model.layers.0.mlp.up_proj.weight".to_owned(),
        vec![
            2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0,
        ],
    );
    tensors.insert(
        "model.layers.0.mlp.down_proj.weight".to_owned(),
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    let weights = SourceWeights::from_bytes(&model, &encode_weights(&model, &tensors)).unwrap();
    let reference = ReferenceModel::new(model, weights).unwrap();
    let run = reference
        .evaluate(&ScenarioSpec::prefill(vec![0]).unwrap())
        .unwrap();

    assert_eq!(
        run.last_values("block[0].attn_out").unwrap(),
        &[2.0, 3.0, 2.0, 3.0]
    );
    let bits = |point| {
        run.last_values(point)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        bits("block[0].ffn_norm_out"),
        [
            0x3ff0_76bf_cd6f_becc,
            0x3ff0_76bf_cd6f_becc,
            0x3fe5_f3aa_673f_a910,
            0x3ff0_76bf_cd6f_becc,
        ]
    );
    assert_eq!(bits("block[0].mlp_gate"), bits("block[0].ffn_norm_out"));
    assert_eq!(
        bits("block[0].mlp_up"),
        [
            0x4000_76bf_cd6f_becc,
            0x4008_b21f_b427_9e32,
            0x4005_f3aa_673f_a910,
            0x4014_946f_c0cb_ae7f,
        ]
    );
    assert_eq!(
        bits("block[0].mlp_product"),
        [
            0x3ff8_f639_b9c4_b828,
            0x4002_b8ab_4b53_8a1e,
            0x3ff4_07ce_f7e3_a615,
            0x400f_33c8_2835_e633,
        ]
    );
    assert_eq!(bits("block[0].mlp_out"), bits("block[0].mlp_product"));
}

#[test]
fn half_split_rope_and_contiguous_gqa_have_hand_authored_bits() {
    let rotated =
        inferspec_reference::golden_operators::half_split_rope(&[1.0, 2.0, 3.0, 4.0], 1, 10_000.0)
            .unwrap();
    assert_eq!(
        rotated
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        vec![
            0xbfff_beea_ceb3_101e,
            0x3fff_5bc0_cd64_e86a,
            0x4003_b2f3_2f8a_0824,
            0x4010_1446_5d3f_e1bd,
        ]
    );

    assert_eq!(
        inferspec_reference::golden_operators::kv_head_for_query(0, 4, 2),
        0
    );
    assert_eq!(
        inferspec_reference::golden_operators::kv_head_for_query(1, 4, 2),
        0
    );
    assert_eq!(
        inferspec_reference::golden_operators::kv_head_for_query(2, 4, 2),
        1
    );
    assert_eq!(
        inferspec_reference::golden_operators::kv_head_for_query(3, 4, 2),
        1
    );
}
