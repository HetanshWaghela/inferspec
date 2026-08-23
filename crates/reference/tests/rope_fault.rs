//! Ground-truth tests for the opt-in mathematical `RoPE` position fault.

use inferspec_reference::{
    ReferenceError, ReferenceFaultError, ReferenceFaultPlan, ReferenceModel, RopePositionFault,
    SourceWeights,
};
use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};

fn model_with_layers(layer_count: u32) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 4,
        layer_count,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 1.0,
        rope_theta: 2.0,
        tied_embeddings: true,
    })
    .unwrap()
}

fn all_one_weights(model: &ModelSpec) -> Vec<u8> {
    let mut bytes = Vec::new();
    for tensor in model.expected_tensors() {
        let length = tensor
            .shape()
            .iter()
            .map(|&dimension| usize::try_from(dimension).unwrap())
            .product::<usize>();
        let mut values = vec![1.0_f32; length];
        if tensor.name() == "model.embed_tokens.weight" {
            values.fill(0.0);
            values[0] = 1.0;
        }
        for value in values {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    bytes
}

fn reference() -> ReferenceModel {
    reference_with_layers(1)
}

fn reference_with_layers(layer_count: u32) -> ReferenceModel {
    let model = model_with_layers(layer_count);
    let weights = SourceWeights::from_bytes(&model, &all_one_weights(&model)).unwrap();
    ReferenceModel::new(model, weights).unwrap()
}

fn observation_bits(observation: &inferspec_reference::ReferenceObservation) -> Vec<u64> {
    observation
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn observations_equal_bits(
    left: &inferspec_reference::ReferenceObservation,
    right: &inferspec_reference::ReferenceObservation,
) -> bool {
    left.logical_point() == right.logical_point()
        && left.position() == right.position()
        && left.shape() == right.shape()
        && observation_bits(left) == observation_bits(right)
}

fn runs_equal_bits(
    left: &inferspec_reference::ReferenceRun,
    right: &inferspec_reference::ReferenceRun,
) -> bool {
    left.token_ids() == right.token_ids()
        && left.committed_positions() == right.committed_positions()
        && left.state_digest() == right.state_digest()
        && left.observations().len() == right.observations().len()
        && left
            .observations()
            .iter()
            .zip(right.observations())
            .all(|(left, right)| observations_equal_bits(left, right))
}

fn fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::rope_position(RopePositionFault::new(0, 1, 1))
}

#[test]
fn fault_changes_q_at_the_selected_point_and_nothing_before_it() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &fault_plan())
        .unwrap();

    assert_eq!(clean.observations().len(), faulted.observations().len());
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].q_post_rope" && observation.position() == 1
        })
        .unwrap();
    let clean_target = &clean.observations()[target_index];
    let faulted_target = &faulted.observations()[target_index];
    assert_eq!(clean_target.logical_point(), faulted_target.logical_point());
    assert_eq!(clean_target.position(), faulted_target.position());
    assert_ne!(
        observation_bits(clean_target),
        observation_bits(faulted_target)
    );

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    let first_difference = clean
        .observations()
        .iter()
        .zip(faulted.observations())
        .position(|(clean, faulted)| !observations_equal_bits(clean, faulted));
    assert_eq!(first_difference, Some(target_index));

    let key_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].k_post_rope" && observation.position() == 1
        })
        .unwrap();
    assert!(key_index > target_index);
    assert_ne!(
        observation_bits(&clean.observations()[key_index]),
        observation_bits(&faulted.observations()[key_index])
    );
}

#[test]
fn faulted_runs_are_bit_deterministic_and_clean_evaluation_is_unchanged() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let clean_again = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &fault_plan())
        .unwrap();
    let faulted_again = reference
        .evaluate_with_fault(&scenario, &fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &clean_again));
    assert!(runs_equal_bits(&faulted, &faulted_again));
    assert!(!runs_equal_bits(&clean, &faulted));
}

#[test]
fn invalid_fault_plans_return_typed_errors() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();

    let cases = [
        (
            RopePositionFault::new(1, 0, 1),
            ReferenceFaultError::LayerOutOfBounds {
                layer: 1,
                layer_count: 1,
            },
        ),
        (
            RopePositionFault::new(0, 2, 1),
            ReferenceFaultError::PositionNotEvaluated {
                position: 2,
                evaluated_positions: 2,
            },
        ),
        (
            RopePositionFault::new(0, 0, 0),
            ReferenceFaultError::ZeroOffset,
        ),
        (
            RopePositionFault::new(0, 0, -1),
            ReferenceFaultError::ContextOutOfBounds {
                shifted_position: -1,
                context_length: 4,
            },
        ),
        (
            RopePositionFault::new(0, 1, i64::MAX),
            ReferenceFaultError::PositionArithmeticOverflow,
        ),
    ];

    for (fault, expected) in cases {
        let error = reference
            .evaluate_with_fault(&scenario, &ReferenceFaultPlan::from(fault))
            .unwrap_err();
        assert!(matches!(error, ReferenceError::InvalidFault(actual) if actual == expected));
    }
}

#[test]
fn a_fault_can_target_an_actually_evaluated_decode_position() {
    let reference = reference();
    let scenario = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    let plan = ReferenceFaultPlan::from(RopePositionFault::new(0, 1, 1));

    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].q_post_rope" && observation.position() == 1
        })
        .unwrap();
    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert!(!observations_equal_bits(
        &clean.observations()[target_index],
        &faulted.observations()[target_index]
    ));
}

#[test]
fn a_later_layer_fault_leaves_every_earlier_observation_unchanged() {
    let reference = reference_with_layers(2);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let plan = ReferenceFaultPlan::from(RopePositionFault::new(1, 1, 1));
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();

    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[1].q_post_rope" && observation.position() == 1
        })
        .unwrap();
    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert!(!observations_equal_bits(
        &clean.observations()[target_index],
        &faulted.observations()[target_index]
    ));
}

#[test]
fn largest_valid_shifted_position_is_accepted() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let plan = ReferenceFaultPlan::from(RopePositionFault::new(0, 0, 3));

    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].q_post_rope" && observation.position() == 0
        })
        .unwrap();
    assert!(!observations_equal_bits(
        &clean.observations()[target_index],
        &faulted.observations()[target_index]
    ));
    assert!(
        faulted
            .observations()
            .iter()
            .all(|observation| observation.position() == 0)
    );
}
