//! Acceptance tests for the validated v0 model and scenario schemas.

use std::num::NonZeroU32;

use inferspec_schema::{CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec, ValidationCode};
use proptest::prelude::*;

fn valid_model() -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 32,
        context_length: 16,
        layer_count: 2,
        hidden_size: 8,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 12,
        rms_norm_epsilon: 1.0e-5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap()
}

fn valid_case_strategy() -> impl Strategy<Value = CaseSpec> {
    (
        1_u32..128,
        1_u32..64,
        1_u32..5,
        1_u32..5,
        1_u32..9,
        1_u32..129,
        any::<bool>(),
        any::<bool>(),
    )
        .prop_flat_map(
            |(vocab, context, layers, kv_heads, group_size, intermediate, tied, decode)| {
                let query_heads = kv_heads * group_size;
                let head_dim = 2 * (1 + (query_heads % 8));
                let hidden = query_heads * head_dim;
                let prompt_len = 1_usize..=(context as usize);
                (
                    Just((
                        vocab,
                        context,
                        layers,
                        query_heads,
                        kv_heads,
                        hidden,
                        intermediate,
                        tied,
                        decode,
                    )),
                    prompt_len,
                )
            },
        )
        .prop_flat_map(|(model_fields, prompt_len)| {
            let (vocab, context, ..) = model_fields;
            (
                Just(model_fields),
                proptest::collection::vec(0_u32..vocab, prompt_len),
                1_u32..=context,
            )
        })
        .prop_map(|(fields, prompt, requested_steps)| {
            let (
                vocab_size,
                context_length,
                layer_count,
                query_head_count,
                kv_head_count,
                hidden_size,
                intermediate_size,
                tied_embeddings,
                decode,
            ) = fields;
            let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
                vocab_size,
                context_length,
                layer_count,
                hidden_size,
                query_head_count,
                kv_head_count,
                intermediate_size,
                rms_norm_epsilon: 1.0e-5,
                rope_theta: 10_000.0,
                tied_embeddings,
            })
            .unwrap();

            let scenario = if decode && prompt.len() < context_length as usize {
                let remaining = context_length - u32::try_from(prompt.len()).unwrap();
                let steps = requested_steps.min(remaining).max(1);
                ScenarioSpec::decode(prompt, NonZeroU32::new(steps).unwrap()).unwrap()
            } else {
                ScenarioSpec::prefill(prompt).unwrap()
            };
            CaseSpec::new(model, scenario).unwrap()
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(10_000))]

    #[test]
    fn ten_thousand_generated_cases_validate_and_round_trip(case in valid_case_strategy()) {
        let model_bytes = inferspec_schema::canonical_json::to_vec(case.model()).unwrap();
        let scenario_bytes = inferspec_schema::canonical_json::to_vec(case.scenario()).unwrap();
        let model: ModelSpec = inferspec_schema::canonical_json::from_slice(&model_bytes).unwrap();
        let scenario: ScenarioSpec = inferspec_schema::canonical_json::from_slice(&scenario_bytes).unwrap();
        let restored = CaseSpec::new(model, scenario).unwrap();

        prop_assert_eq!(&restored, &case);
    }
}

#[test]
fn valid_model_exposes_derived_gqa_and_tensor_facts() {
    let model = valid_model();
    assert_eq!(model.head_dim(), 4);
    assert_eq!(model.query_heads_per_kv_head(), 2);
    assert_eq!(model.expected_tensors().len(), 21);
    assert!(model.parameter_count() > 0);
}

#[test]
fn degenerate_one_query_per_kv_group_is_structurally_valid() {
    let mut input = DenseLlamaGqaV0Input::from(&valid_model());
    input.kv_head_count = input.query_head_count;
    let model = ModelSpec::dense_llama_gqa_v0(input).unwrap();
    assert_eq!(model.query_heads_per_kv_head(), 1);
}

#[test]
fn invalid_model_dimensions_are_rejected_together() {
    let errors = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 0,
        context_length: 0,
        layer_count: 0,
        hidden_size: 7,
        query_head_count: 2,
        kv_head_count: 3,
        intermediate_size: 0,
        rms_norm_epsilon: f64::NAN,
        rope_theta: -1.0,
        tied_embeddings: false,
    })
    .unwrap_err();

    assert!(errors.contains("vocab_size", ValidationCode::Zero));
    assert!(errors.contains("hidden_size", ValidationCode::NotDivisible));
    assert!(errors.contains("kv_head_count", ValidationCode::OutOfRange));
    assert!(errors.contains("rms_norm_epsilon", ValidationCode::NonFinite));
    assert!(errors.contains("rope_theta", ValidationCode::OutOfRange));
}

#[test]
fn odd_rope_head_dimension_is_rejected() {
    let mut input = DenseLlamaGqaV0Input::from(&valid_model());
    input.hidden_size = 6;
    input.query_head_count = 2;
    let errors = ModelSpec::dense_llama_gqa_v0(input).unwrap_err();
    assert!(errors.contains("head_dim", ValidationCode::NotEven));
}

#[test]
fn derived_parameter_overflow_is_rejected_without_allocation() {
    let errors = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: u32::MAX,
        context_length: 1,
        layer_count: u32::MAX,
        hidden_size: u32::MAX - 1,
        query_head_count: 1,
        kv_head_count: 1,
        intermediate_size: u32::MAX,
        rms_norm_epsilon: 1.0e-5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap_err();
    assert!(errors.contains("parameter_count", ValidationCode::Overflow));
}

#[test]
fn scenarios_enforce_nonempty_inputs_and_nonzero_decode() {
    let errors = ScenarioSpec::prefill(Vec::new()).unwrap_err();
    assert!(errors.contains("tokens", ValidationCode::Empty));
}

#[test]
fn case_binding_enforces_vocab_and_context_boundaries() {
    let model = valid_model();
    let out_of_vocab = ScenarioSpec::prefill(vec![31, 32]).unwrap();
    let errors = CaseSpec::new(model.clone(), out_of_vocab).unwrap_err();
    assert!(errors.contains("tokens[1]", ValidationCode::TokenOutOfVocabulary));

    let too_long = ScenarioSpec::prefill(vec![0; 17]).unwrap();
    let errors = CaseSpec::new(model.clone(), too_long).unwrap_err();
    assert!(errors.contains("tokens", ValidationCode::ContextExceeded));

    let exact = ScenarioSpec::decode(vec![0; 15], NonZeroU32::new(1).unwrap()).unwrap();
    assert!(CaseSpec::new(model.clone(), exact).is_ok());

    let overflowing = ScenarioSpec::decode(vec![0; 15], NonZeroU32::new(2).unwrap()).unwrap();
    let errors = CaseSpec::new(model, overflowing).unwrap_err();
    assert!(errors.contains("max_new_tokens", ValidationCode::ContextExceeded));
}

#[test]
fn unknown_fields_and_versions_fail_closed() {
    let model = valid_model();
    let mut value = serde_json::to_value(model).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("future".into(), true.into());
    assert!(serde_json::from_value::<ModelSpec>(value).is_err());

    let mut value = serde_json::to_value(valid_model()).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("version".into(), 1.into());
    assert!(serde_json::from_value::<ModelSpec>(value).is_err());

    let invalid_decode = serde_json::json!({
        "schema": "inferspec.scenario",
        "version": 0,
        "kind": "decode",
        "prompt": [0],
        "max_new_tokens": 0
    });
    assert!(serde_json::from_value::<ScenarioSpec>(invalid_decode).is_err());
}
