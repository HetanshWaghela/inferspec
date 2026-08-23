//! Ground-truth tests for the opt-in mathematical semantic faults.

use inferspec_reference::{
    AttentionSelfOnlyMaskFault, KvKeyPositionAdvanceFault, MlpOutputContributionOmissionFault,
    ReferenceError, ReferenceFaultError, ReferenceFaultPlan, ReferenceModel, RopePositionFault,
    SourceWeights, WeightTranspositionFault,
};
use inferspec_schema::{
    AttentionSelfOnlyMaskFault as SchemaAttentionSelfOnlyMaskFault, DenseLlamaGqaV0Input,
    KvKeyPositionAdvanceFault as SchemaKvKeyPositionAdvanceFault,
    MlpOutputContributionOmissionFault as SchemaMlpOutputContributionOmissionFault, ModelSpec,
    RopePositionFault as SchemaRopePositionFault, ScenarioSpec,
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

fn all_one_weights_except(model: &ModelSpec, zero_tensor: Option<&str>) -> Vec<u8> {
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
        if zero_tensor == Some(tensor.name()) {
            values.fill(0.0);
        }
        for value in values {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    bytes
}

fn all_one_weights(model: &ModelSpec) -> Vec<u8> {
    all_one_weights_except(model, None)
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

fn reference_with_zero_tensor(layer_count: u32, tensor_name: &str) -> ReferenceModel {
    let model = model_with_layers(layer_count);
    let weights =
        SourceWeights::from_bytes(&model, &all_one_weights_except(&model, Some(tensor_name)))
            .unwrap();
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

fn runs_equal_values(
    left: &inferspec_reference::ReferenceRun,
    right: &inferspec_reference::ReferenceRun,
) -> bool {
    fn equal_bits_ignoring_zero_sign(left: f64, right: f64) -> bool {
        const SIGN_MASK: u64 = 1 << 63;
        let left_bits = left.to_bits();
        let right_bits = right.to_bits();
        left_bits == right_bits || (left_bits & !SIGN_MASK == 0 && right_bits & !SIGN_MASK == 0)
    }

    left.token_ids() == right.token_ids()
        && left.committed_positions() == right.committed_positions()
        && left.observations().len() == right.observations().len()
        && left
            .observations()
            .iter()
            .zip(right.observations())
            .all(|(left, right)| {
                left.logical_point() == right.logical_point()
                    && left.position() == right.position()
                    && left.shape() == right.shape()
                    && left
                        .values()
                        .iter()
                        .zip(right.values())
                        .all(|(&left, &right)| equal_bits_ignoring_zero_sign(left, right))
            })
}

fn fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::rope_position(RopePositionFault::new(0, 1, 1))
}

fn weight_fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::weight_transposition(WeightTranspositionFault::new(0, 1))
}

fn kv_key_fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::kv_key_position_advance(KvKeyPositionAdvanceFault::new(0, 1, 1))
}

fn mlp_omission_fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::mlp_output_contribution_omission(MlpOutputContributionOmissionFault::new(
        0, 1,
    ))
}

fn self_only_mask_fault_plan() -> ReferenceFaultPlan {
    ReferenceFaultPlan::attention_self_only_mask(AttentionSelfOnlyMaskFault::new(0, 1))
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
    assert_eq!(
        ReferenceFaultPlan::from(SchemaSemanticFault::from(
            SchemaKvKeyPositionAdvanceFault::new(4, 9, -2),
        )),
        ReferenceFaultPlan::kv_key_position_advance(KvKeyPositionAdvanceFault::new(4, 9, -2))
    );
    assert_eq!(
        ReferenceFaultPlan::from(SchemaSemanticFault::from(
            SchemaMlpOutputContributionOmissionFault::new(5, 12),
        )),
        ReferenceFaultPlan::mlp_output_contribution_omission(
            MlpOutputContributionOmissionFault::new(5, 12),
        )
    );
    assert_eq!(
        ReferenceFaultPlan::from(SchemaSemanticFault::from(
            SchemaAttentionSelfOnlyMaskFault::new(6, 13),
        )),
        ReferenceFaultPlan::attention_self_only_mask(AttentionSelfOnlyMaskFault::new(6, 13))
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
fn kv_key_position_advance_changes_key_at_the_target_and_preserves_q_v() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &kv_key_fault_plan())
        .unwrap();

    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].k_post_rope" && observation.position() == 1
        })
        .unwrap();
    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(clean.committed_positions(), faulted.committed_positions());
    assert_eq!(
        observation_bits(observation(&clean, "block[0].q_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].q_post_rope", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].k_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].k_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].v", 1)),
        observation_bits(observation(&faulted, "block[0].v", 1))
    );
    let first_difference = clean
        .observations()
        .iter()
        .zip(faulted.observations())
        .position(|(clean, faulted)| !observations_equal_bits(clean, faulted));
    assert_eq!(first_difference, Some(target_index));
}

#[test]
fn kv_key_position_advance_targets_an_evaluated_decode_position() {
    let reference = reference();
    let scenario = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &kv_key_fault_plan())
        .unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].k_post_rope" && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].q_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].q_post_rope", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].k_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].k_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].v", 1)),
        observation_bits(observation(&faulted, "block[0].v", 1))
    );
}

#[test]
fn kv_key_position_advance_at_a_later_layer_preserves_earlier_observations() {
    let reference = reference_with_layers(2);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let plan = ReferenceFaultPlan::from(KvKeyPositionAdvanceFault::new(1, 1, 1));
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[1].k_post_rope" && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[1].q_post_rope", 1)),
        observation_bits(observation(&faulted, "block[1].q_post_rope", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[1].k_post_rope", 1)),
        observation_bits(observation(&faulted, "block[1].k_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[1].v", 1)),
        observation_bits(observation(&faulted, "block[1].v", 1))
    );
}

#[test]
fn kv_key_position_advance_validates_layer_position_offset_and_context() {
    let reference = reference();
    let cases = [
        (
            KvKeyPositionAdvanceFault::new(1, 0, 1),
            ReferenceFaultError::KvKeyPositionAdvanceLayerOutOfBounds {
                layer: 1,
                layer_count: 1,
            },
            ScenarioSpec::prefill(vec![0, 0]).unwrap(),
        ),
        (
            KvKeyPositionAdvanceFault::new(0, 2, 1),
            ReferenceFaultError::KvKeyPositionAdvancePositionNotEvaluated {
                position: 2,
                evaluated_positions: 2,
            },
            ScenarioSpec::prefill(vec![0, 0]).unwrap(),
        ),
        (
            KvKeyPositionAdvanceFault::new(0, 0, 0),
            ReferenceFaultError::KvKeyPositionAdvanceZeroOffset,
            ScenarioSpec::prefill(vec![0, 0]).unwrap(),
        ),
        (
            KvKeyPositionAdvanceFault::new(0, 0, -1),
            ReferenceFaultError::KvKeyPositionAdvanceContextOutOfBounds {
                shifted_position: -1,
                context_length: 4,
            },
            ScenarioSpec::prefill(vec![0]).unwrap(),
        ),
        (
            KvKeyPositionAdvanceFault::new(0, 1, i64::MAX),
            ReferenceFaultError::KvKeyPositionAdvanceArithmeticOverflow,
            ScenarioSpec::prefill(vec![0, 0]).unwrap(),
        ),
    ];

    for (fault, expected, scenario) in cases {
        let error = reference
            .evaluate_with_fault(&scenario, &ReferenceFaultPlan::from(fault))
            .unwrap_err();
        assert!(matches!(
            error,
            ReferenceError::InvalidFault(actual) if actual == expected
        ));
    }
}

#[test]
fn kv_key_position_advance_is_bit_deterministic_and_clean_is_unchanged() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let clean_again = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &kv_key_fault_plan())
        .unwrap();
    let faulted_again = reference
        .evaluate_with_fault(&scenario, &kv_key_fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &clean_again));
    assert!(runs_equal_bits(&faulted, &faulted_again));
    assert!(!runs_equal_bits(&clean, &faulted));
}

#[test]
fn rotationally_invariant_keys_are_equivalent_under_key_position_advance() {
    let reference = reference_with_zero_tensor(1, "model.layers.0.self_attn.k_proj.weight");
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &kv_key_fault_plan())
        .unwrap();

    assert!(runs_equal_values(&clean, &faulted));
}

#[test]
fn mlp_output_contribution_omission_changes_resid_out_at_the_target() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &mlp_omission_fault_plan())
        .unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].resid_out" && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].post_attention_residual", 1)),
        observation_bits(observation(&faulted, "block[0].post_attention_residual", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].mlp_out", 1)),
        observation_bits(observation(&faulted, "block[0].mlp_out", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].resid_out", 1)),
        observation_bits(observation(&faulted, "block[0].resid_out", 1))
    );
    let first_difference = clean
        .observations()
        .iter()
        .zip(faulted.observations())
        .position(|(clean, faulted)| !observations_equal_bits(clean, faulted));
    assert_eq!(first_difference, Some(target_index));
}

#[test]
fn mlp_output_contribution_omission_targets_an_evaluated_decode_position() {
    let reference = reference();
    let scenario = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &mlp_omission_fault_plan())
        .unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].resid_out" && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].mlp_out", 1)),
        observation_bits(observation(&faulted, "block[0].mlp_out", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].resid_out", 1)),
        observation_bits(observation(&faulted, "block[0].resid_out", 1))
    );
}

#[test]
fn mlp_output_contribution_omission_at_a_later_layer_preserves_earlier_observations() {
    let reference = reference_with_layers(2);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let plan = ReferenceFaultPlan::from(MlpOutputContributionOmissionFault::new(1, 1));
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[1].resid_out" && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[1].mlp_out", 1)),
        observation_bits(observation(&faulted, "block[1].mlp_out", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[1].resid_out", 1)),
        observation_bits(observation(&faulted, "block[1].resid_out", 1))
    );
}

#[test]
fn mlp_output_contribution_omission_validates_layer_and_evaluated_position() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let cases = [
        (
            MlpOutputContributionOmissionFault::new(1, 0),
            ReferenceFaultError::MlpOutputContributionOmissionLayerOutOfBounds {
                layer: 1,
                layer_count: 1,
            },
        ),
        (
            MlpOutputContributionOmissionFault::new(0, 2),
            ReferenceFaultError::MlpOutputContributionOmissionPositionNotEvaluated {
                position: 2,
                evaluated_positions: 2,
            },
        ),
    ];

    for (fault, expected) in cases {
        let error = reference
            .evaluate_with_fault(&scenario, &ReferenceFaultPlan::from(fault))
            .unwrap_err();
        assert!(matches!(
            error,
            ReferenceError::InvalidFault(actual) if actual == expected
        ));
    }
}

#[test]
fn mlp_output_contribution_omission_is_bit_deterministic_and_clean_is_unchanged() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let clean_again = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &mlp_omission_fault_plan())
        .unwrap();
    let faulted_again = reference
        .evaluate_with_fault(&scenario, &mlp_omission_fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &clean_again));
    assert!(runs_equal_bits(&faulted, &faulted_again));
    assert!(!runs_equal_bits(&clean, &faulted));
}

#[test]
fn zero_mlp_output_is_equivalent_under_mlp_contribution_omission() {
    let reference = reference_with_zero_tensor(1, "model.layers.0.mlp.down_proj.weight");
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &mlp_omission_fault_plan())
        .unwrap();

    assert!(runs_equal_bits(&clean, &faulted));
}

#[test]
fn self_only_mask_preserves_raw_scores_and_selects_only_the_current_key() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &self_only_mask_fault_plan())
        .unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].attention_probabilities"
                && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].q_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].q_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].k_post_rope", 1)),
        observation_bits(observation(&faulted, "block[0].k_post_rope", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].v", 1)),
        observation_bits(observation(&faulted, "block[0].v", 1))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].attention_scores", 1)),
        observation_bits(observation(&faulted, "block[0].attention_scores", 1))
    );
    let expected_probabilities = [0.0_f64, 1.0, 0.0, 1.0]
        .into_iter()
        .map(f64::to_bits)
        .collect::<Vec<_>>();
    assert_eq!(
        observation_bits(observation(&faulted, "block[0].attention_probabilities", 1)),
        expected_probabilities
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[0].attention_probabilities", 1)),
        expected_probabilities
    );
    let first_difference = clean
        .observations()
        .iter()
        .zip(faulted.observations())
        .position(|(clean, faulted)| !observations_equal_bits(clean, faulted));
    assert_eq!(first_difference, Some(target_index));
}

#[test]
fn self_only_mask_targets_an_evaluated_decode_position() {
    let reference = reference();
    let scenario = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &self_only_mask_fault_plan())
        .unwrap();
    let target = observation(&faulted, "block[0].attention_probabilities", 1);
    assert_eq!(target.shape(), &[2, 2]);
    assert_eq!(
        observation_bits(target),
        [0.0_f64, 1.0, 0.0, 1.0]
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[0].attention_scores", 1)),
        observation_bits(observation(&faulted, "block[0].attention_scores", 1))
    );
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[0].attention_probabilities"
                && observation.position() == 1
        })
        .unwrap();
    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
}

#[test]
fn self_only_mask_at_a_later_layer_preserves_earlier_observations() {
    let reference = reference_with_layers(2);
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let plan = ReferenceFaultPlan::from(AttentionSelfOnlyMaskFault::new(1, 1));
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference.evaluate_with_fault(&scenario, &plan).unwrap();
    let target_index = faulted
        .observations()
        .iter()
        .position(|observation| {
            observation.logical_point() == "block[1].attention_probabilities"
                && observation.position() == 1
        })
        .unwrap();

    assert!(
        clean.observations()[..target_index]
            .iter()
            .zip(&faulted.observations()[..target_index])
            .all(|(clean, faulted)| observations_equal_bits(clean, faulted))
    );
    assert_eq!(
        observation_bits(observation(&clean, "block[1].attention_scores", 1)),
        observation_bits(observation(&faulted, "block[1].attention_scores", 1))
    );
    assert_ne!(
        observation_bits(observation(&clean, "block[1].attention_probabilities", 1)),
        observation_bits(observation(&faulted, "block[1].attention_probabilities", 1))
    );
}

#[test]
fn self_only_mask_validates_layer_and_evaluated_position() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let cases = [
        (
            AttentionSelfOnlyMaskFault::new(1, 0),
            ReferenceFaultError::AttentionSelfOnlyMaskLayerOutOfBounds {
                layer: 1,
                layer_count: 1,
            },
        ),
        (
            AttentionSelfOnlyMaskFault::new(0, 2),
            ReferenceFaultError::AttentionSelfOnlyMaskPositionNotEvaluated {
                position: 2,
                evaluated_positions: 2,
            },
        ),
    ];

    for (fault, expected) in cases {
        let error = reference
            .evaluate_with_fault(&scenario, &ReferenceFaultPlan::from(fault))
            .unwrap_err();
        assert!(matches!(
            error,
            ReferenceError::InvalidFault(actual) if actual == expected
        ));
    }
}

#[test]
fn self_only_mask_at_position_zero_is_bit_equivalent() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(
            &scenario,
            &ReferenceFaultPlan::from(AttentionSelfOnlyMaskFault::new(0, 0)),
        )
        .unwrap();

    assert!(runs_equal_bits(&clean, &faulted));
}

#[test]
fn self_only_mask_is_bit_deterministic_and_clean_is_unchanged() {
    let reference = reference();
    let scenario = ScenarioSpec::prefill(vec![0, 0, 0]).unwrap();
    let clean = reference.evaluate(&scenario).unwrap();
    let clean_again = reference.evaluate(&scenario).unwrap();
    let faulted = reference
        .evaluate_with_fault(&scenario, &self_only_mask_fault_plan())
        .unwrap();
    let faulted_again = reference
        .evaluate_with_fault(&scenario, &self_only_mask_fault_plan())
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
