//! Ground-truth tests for the opt-in mathematical semantic faults.

use inferspec_reference::{
    ReferenceError, ReferenceFaultError, ReferenceFaultPlan, ReferenceModel, RopePositionFault,
    SourceWeights, WeightTranspositionFault,
};
use inferspec_schema::{
    DenseLlamaGqaV0Input, ModelSpec, RopePositionFault as SchemaRopePositionFault, ScenarioSpec,
    SemanticFault as SchemaSemanticFault,
    WeightTranspositionFault as SchemaWeightTranspositionFault,
};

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

fn asymmetric_q_weights(model: &ModelSpec) -> Vec<u8> {
    let hidden = usize::try_from(model.hidden_size()).unwrap();
    let vocab = usize::try_from(model.vocab_size()).unwrap();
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
            for token in 0..vocab {
                values[token * hidden] = 1.0;
            }
        } else if tensor.name().ends_with(".self_attn.q_proj.weight") {
            let matrix = [
                [1.0_f32, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ];
            for row in 0..hidden {
                for column in 0..hidden {
                    values[row * hidden + column] = matrix[row][column];
                }
            }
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

fn asymmetric_reference_with_layers(layer_count: u32) -> ReferenceModel {
    let model = model_with_layers(layer_count);
    let weights = SourceWeights::from_bytes(&model, &asymmetric_q_weights(&model)).unwrap();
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

fn observation<'a>(
    run: &'a inferspec_reference::ReferenceRun,
    logical_point: &str,
    position: u32,
) -> &'a inferspec_reference::ReferenceObservation {
    run.observations()
        .iter()
        .find(|observation| {
            observation.logical_point() == logical_point && observation.position() == position
        })
        .unwrap()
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

fn weight_fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::weight_transposition(WeightTranspositionFault::new(0, 1))
}

#[test]
fn canonical_schema_faults_map_losslessly_to_reference_plans() {
    assert_eq!(
        ReferenceFaultPlan::from(SchemaSemanticFault::from(SchemaRopePositionFault::new(
            2, 7, -3,
        ))),
        ReferenceFaultPlan::rope_position(RopePositionFault::new(2, 7, -3))
    );
    assert_eq!(
        ReferenceFaultPlan::from(SchemaSemanticFault::from(
            SchemaWeightTranspositionFault::new(3, 11),
        )),
        ReferenceFaultPlan::weight_transposition(WeightTranspositionFault::new(3, 11))
    );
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

#[test]
fn weight_transposition_is_true_row_major_transpose_at_the_decode_target() {
    let reference = asymmetric_reference_with_layers(1);
    let scenario = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &weight_fault_plan())
        .unwrap();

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

    let clean_norm = observation(&clean, "block[0].attention_norm_out", 1).values();
    let mut transposed = [0.0; 4];
    let matrix = [
        [1.0_f64, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ];
    for (row, output) in transposed.iter_mut().enumerate() {
        for (column, &input) in clean_norm.iter().enumerate() {
            // The hand-authored matrix is W[row, column] = row * 4 + column + 1.
            *output += matrix[column][row] * input;
        }
    }
    let mut expected = Vec::new();
    expected.extend(
        inferspec_reference::golden_operators::half_split_rope(&transposed[..2], 1, 2.0).unwrap(),
    );
    expected.extend(
        inferspec_reference::golden_operators::half_split_rope(&transposed[2..], 1, 2.0).unwrap(),
    );
    assert_eq!(
        observation_bits(observation(&faulted, "block[0].q_post_rope", 1)),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].q_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].q_post_rope", 1))
    );

    // The semantic query-projection fault does not touch K/V or the `RoPE` coordinate.
    assert_eq!(
        observation_bits(observation(&clean, "block[0].k_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].k_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].v", 1)),
        observation_bits(observation(&faulted, "block[0].v", 1))
    );
    assert_eq!(
        observation(&clean, "block[0].q_post_rope", 1).position(),
        observation(&faulted, "block[0].q_post_rope", 1).position()
    );
}

#[test]
fn weight_transposition_validates_layer_and_evaluated_position() {
    let reference = asymmetric_reference_with_layers(1);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let cases = [
        (
            WeightTranspositionFault::new(1, 0),
            ReferenceFaultError::WeightLayerOutOfBounds {
                layer: 1,
                layer_count: 1,
            },
        ),
        (
            WeightTranspositionFault::new(0, 2),
            ReferenceFaultError::WeightPositionNotEvaluated {
                position: 2,
                evaluated_positions: 2,
            },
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
fn weight_transposition_at_a_later_layer_leaves_every_earlier_observation_unchanged() {
    let reference = asymmetric_reference_with_layers(2);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let plan = ReferenceFaultPlan::from(WeightTranspositionFault::new(1, 1));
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
    assert_ne!(
        observation_bits(&clean.observations()[target_index]),
        observation_bits(&faulted.observations()[target_index])
    );
}

#[test]
fn weight_transposition_is_bit_deterministic_and_does_not_change_clean_evaluation() {
    let reference = asymmetric_reference_with_layers(1);
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let clean_again = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &weight_fault_plan())
        .unwrap();
    let faulted_again = reference
        .evaluate_with_fault(&scenario, &weight_fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &clean_again));
    assert!(runs_equal_bits(&faulted, &faulted_again));
    assert!(!runs_equal_bits(&clean, &faulted));
}

#[test]
fn symmetric_q_projection_is_fully_bit_equivalent_under_transposition() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &weight_fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &faulted));
}
