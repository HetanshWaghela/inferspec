use super::*;

#[test]
fn logical_point_grammar_is_canonical_and_layer_bounded() {
    assert_eq!(
        parse_logical_point("block[0].q_post_rope", 2).unwrap(),
        LogicalPoint {
            family: ObservationFamily::AttentionQuery,
            layer: Some(0)
        }
    );
    for invalid in [
        "block[00].q_post_rope",
        "block[+0].q_post_rope",
        "block[-0].q_post_rope",
        "block[ 0].q_post_rope",
        "block[\u{660}].q_post_rope",
        "block[4294967296].q_post_rope",
        "block[2].q_post_rope",
        "block[0].unknown",
        " block[0].q_post_rope",
    ] {
        assert_eq!(
            parse_logical_point(invalid, 2),
            Err(NormalizeError::LogicalPoint),
            "{invalid}"
        );
    }
}

#[test]
fn exact_shapes_cover_every_frozen_family() {
    let model = test_model();
    let expected = [
        (ObservationFamily::EmbeddingOutput, vec![4]),
        (ObservationFamily::AttentionNormOutput, vec![4]),
        (ObservationFamily::AttentionQuery, vec![2, 2]),
        (ObservationFamily::AttentionKey, vec![1, 2]),
        (ObservationFamily::AttentionValue, vec![1, 2]),
        (ObservationFamily::AttentionScores, vec![2, 3]),
        (ObservationFamily::AttentionProbabilities, vec![2, 3]),
        (ObservationFamily::AttentionOutput, vec![4]),
        (ObservationFamily::PostAttentionResidual, vec![4]),
        (ObservationFamily::FfnNormOutput, vec![4]),
        (ObservationFamily::MlpGate, vec![6]),
        (ObservationFamily::MlpUp, vec![6]),
        (ObservationFamily::MlpProduct, vec![6]),
        (ObservationFamily::MlpOutput, vec![4]),
        (ObservationFamily::ResidualOutput, vec![4]),
        (ObservationFamily::FinalNormOutput, vec![4]),
        (ObservationFamily::FinalLogits, vec![3]),
        (ObservationFamily::FilteredLogits, vec![3]),
    ];
    for (family, shape) in expected {
        assert_eq!(expected_shape(&model, family, 2).unwrap(), shape);
    }
}

#[test]
fn decoder_preserves_signed_zero_and_subnormal_bits_and_rejects_nonfinite() {
    let negative_zero = f64::from_bits(1_u64 << 63);
    let values = [negative_zero, f64::from_bits(1)];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    let decoded = decode_f64(&bytes).unwrap();
    assert_eq!(decoded[0].to_bits(), negative_zero.to_bits());
    assert_eq!(decoded[1].to_bits(), 1);
    let observation = |value| CanonicalObservation {
        point: LogicalPoint {
            family: ObservationFamily::EmbeddingOutput,
            layer: None,
        },
        sequence_id: 0,
        position: PositionRange::singleton(0).unwrap(),
        canonical_shape: vec![1],
        values: vec![value].into(),
    };
    assert_ne!(observation(-0.0), observation(0.0));
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            decode_f64(&value.to_bits().to_le_bytes()),
            Err(NormalizeError::NonFinite)
        );
    }
}

#[test]
fn inventory_rejects_duplicate_missing_and_extra_coordinates() {
    let model = test_model();
    let advertised = BTreeMap::from([(
        ObservationFamily::EmbeddingOutput,
        ObservationCoverage::AllEvaluatedPositions,
    )]);
    let observation = CanonicalObservation {
        point: LogicalPoint {
            family: ObservationFamily::EmbeddingOutput,
            layer: None,
        },
        sequence_id: 0,
        position: PositionRange::singleton(0).unwrap(),
        canonical_shape: vec![4],
        values: vec![0.0; 4].into(),
    };
    assert!(validate_inventory(&model, 1, &advertised, std::slice::from_ref(&observation)).is_ok());
    assert_eq!(
        validate_inventory(&model, 1, &advertised, &[observation.clone(), observation]),
        Err(NormalizeError::Inventory)
    );
    assert_eq!(
        validate_inventory(&model, 1, &advertised, &[]),
        Err(NormalizeError::Inventory)
    );
}

#[test]
fn inventory_preflight_rejects_duplicates_without_decoding_blobs() {
    use inferspec_protocol::{DType, Layout, PortablePath, RequestId, StorageKind};

    let bytes = [0_u8; 24];
    let reference = BlobRef::new(
        BlobDigest::digest(&bytes),
        24,
        DType::F64,
        vec![3],
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new("blobs/not-present.f64le").unwrap(),
    )
    .unwrap();
    let request_id = RequestId::new("execute").unwrap();
    let events = [
        ServerMessage::observation(request_id.clone(), 0, "logits", 0, reference.clone()),
        ServerMessage::observation(request_id, 1, "logits", 0, reference),
    ];
    let coverage = BTreeMap::from([(
        ObservationFamily::FinalLogits,
        ObservationCoverage::FinalEvaluatedPosition,
    )]);
    assert_eq!(
        preflight_events(
            &events,
            &test_model(),
            &ScenarioSpec::prefill(vec![0]).unwrap(),
            &coverage,
        )
        .err(),
        Some(NormalizeError::Inventory)
    );
}

#[test]
fn inventory_rejects_huge_declared_layer_space_without_materializing_it() {
    let model = ModelSpec::dense_llama_gqa_v0(inferspec_schema::DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 1,
        layer_count: u32::MAX,
        hidden_size: 2,
        query_head_count: 1,
        kv_head_count: 1,
        intermediate_size: 2,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: true,
    })
    .unwrap();
    let coverage = BTreeMap::from([(
        ObservationFamily::MlpOutput,
        ObservationCoverage::AllEvaluatedPositions,
    )]);
    assert_eq!(
        validate_inventory(&model, 1, &coverage, &[]),
        Err(NormalizeError::Inventory)
    );
}

#[test]
fn token_contract_distinguishes_prefill_and_pending_decode_emission() {
    let model = test_model();
    let prefill = ScenarioSpec::prefill(vec![0, 1]).unwrap();
    assert!(validate_tokens(&model, &prefill, 2, &[0, 1]).is_ok());
    assert_eq!(
        validate_tokens(&model, &prefill, 2, &[0, 1, 2]),
        Err(NormalizeError::Tokens)
    );
    let decode = ScenarioSpec::decode(vec![0], std::num::NonZeroU32::new(2).unwrap()).unwrap();
    assert!(validate_tokens(&model, &decode, 2, &[0, 1, 2]).is_ok());
    assert_eq!(
        validate_tokens(&model, &decode, 2, &[0, 1]),
        Err(NormalizeError::Tokens)
    );
    assert_eq!(
        validate_tokens(&model, &decode, 2, &[0, 1, 3]),
        Err(NormalizeError::Tokens)
    );
}

#[test]
fn canonical_order_ignores_arrival_order_and_unadvertised_hooks_are_unavailable() {
    let make = |family, position| CanonicalObservation {
        point: LogicalPoint {
            family,
            layer: None,
        },
        sequence_id: 0,
        position: PositionRange::singleton(position).unwrap(),
        canonical_shape: vec![4],
        values: vec![0.0; 4].into(),
    };
    let mut observations = [
        make(ObservationFamily::FinalLogits, 1),
        make(ObservationFamily::EmbeddingOutput, 1),
        make(ObservationFamily::EmbeddingOutput, 0),
    ];
    observations.sort_by_key(canonical_sort_key);
    assert_eq!(observations[0].position.start(), 0);
    assert_eq!(
        observations[1].point.family(),
        ObservationFamily::EmbeddingOutput
    );
    assert_eq!(
        observations[2].point.family(),
        ObservationFamily::FinalLogits
    );

    let run = NormalizedRun {
        run_id: RunId::from_canonical_bytes(br#"{"run":"test"}"#).unwrap(),
        execution_context_id: ExecutionContextId([0; 32]),
        adapter_id: "test".into(),
        evaluator_id: "test".into(),
        containment: ExecutionContainment::ProcessGroup,
        committed_positions: 0,
        token_ids: Vec::new(),
        state_digest: Some(BlobDigest::digest(b"state")),
        observations: Vec::new(),
        coverage: BTreeMap::from([(
            ObservationFamily::FinalLogits,
            ObservationCoverage::FinalEvaluatedPosition,
        )]),
    };
    assert!(matches!(
        run.availability(ObservationFamily::FinalLogits),
        ObservationAvailability::Available(_)
    ));
    assert!(matches!(
        run.availability(ObservationFamily::MlpOutput),
        ObservationAvailability::Unavailable
    ));
}

#[test]
fn v0_normalization_requires_a_typed_final_logits_claim() {
    use inferspec_protocol::{
        Architecture, ContextConstraint, Device, NumericType, ObservablePoint,
        ObservationCapability, PositionCoverage,
    };

    let predicate = |observations| {
        CapabilityPredicate::new(
            vec![0],
            vec![Architecture::DenseLlamaGqaV0],
            vec![Device::Cpu],
            vec![NumericType::F32],
            vec![NumericType::F64],
            ContextConstraint::ValidatedModelContext,
            observations,
            Vec::new(),
        )
    };
    assert!(predicate(Vec::new()).is_err());
    for coverage in [
        PositionCoverage::AllEvaluatedPositions,
        PositionCoverage::FinalEvaluatedPosition,
    ] {
        assert!(
            observation_coverage(
                &predicate(vec![ObservationCapability::new(
                    ObservablePoint::FinalLogits,
                    coverage,
                )])
                .unwrap(),
            )
            .is_ok()
        );
    }
}

#[test]
fn v0_normalization_accepts_one_truthful_operational_kv_dtype() {
    use inferspec_protocol::{
        Architecture, ContextConstraint, Device, NumericType, ObservablePoint,
        ObservationCapability, PositionCoverage,
    };

    let predicate = |kv_dtypes| {
        CapabilityPredicate::new(
            vec![0],
            vec![Architecture::DenseLlamaGqaV0],
            vec![Device::Cpu],
            vec![NumericType::F32],
            kv_dtypes,
            ContextConstraint::ValidatedModelContext,
            vec![ObservationCapability::new(
                ObservablePoint::FinalLogits,
                PositionCoverage::FinalEvaluatedPosition,
            )],
            Vec::new(),
        )
        .unwrap()
    };

    assert!(observation_coverage(&predicate(vec![NumericType::F32])).is_ok());
    assert!(observation_coverage(&predicate(vec![NumericType::F64])).is_ok());
    assert_eq!(
        observation_coverage(&predicate(vec![NumericType::F32, NumericType::F64])),
        Err(NormalizeError::Metadata)
    );
}

#[test]
fn semantic_state_presence_must_match_the_typed_capability() {
    use inferspec_protocol::{
        Architecture, ContextConstraint, Device, NumericType, ObservablePoint,
        ObservationCapability, PositionCoverage,
    };

    let predicate = |state_observations| {
        CapabilityPredicate::new(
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
            state_observations,
        )
        .unwrap()
    };
    let digest = BlobDigest::digest(b"state");
    assert!(validate_state_availability(&predicate(Vec::new()), None).is_ok());
    assert_eq!(
        validate_state_availability(&predicate(Vec::new()), Some(digest)),
        Err(NormalizeError::Metadata)
    );
    let state = vec![StateObservation::SemanticKvDigestV0];
    assert!(validate_state_availability(&predicate(state.clone()), Some(digest)).is_ok());
    assert_eq!(
        validate_state_availability(&predicate(state), None),
        Err(NormalizeError::Metadata)
    );
}

#[test]
fn exact_blob_recheck_rejects_length_and_digest_mismatch() {
    use inferspec_protocol::{DType, Layout, PortablePath, StorageKind};

    let expected = 1.0_f64.to_bits().to_le_bytes();
    let reference = BlobRef::new(
        BlobDigest::digest(&expected),
        8,
        DType::F64,
        vec![1],
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new("blobs/value").unwrap(),
    )
    .unwrap();
    assert!(verify_exact_blob_bytes(&reference, &expected).is_ok());
    assert_eq!(
        verify_exact_blob_bytes(&reference, &expected[..4]),
        Err(NormalizeError::Blob)
    );
    assert_eq!(
        verify_exact_blob_bytes(&reference, &2.0_f64.to_bits().to_le_bytes()),
        Err(NormalizeError::Blob)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one table-like proof pins every controlled context dimension"
)]
fn execution_context_identity_separates_controls_from_outputs() {
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let fixture_id = FixtureId::from_canonical_bytes(br#"{"fixture":"test"}"#).unwrap();
    let profile_id = ProfileId::from_canonical_bytes(br#"{"profile":"v0"}"#).unwrap();
    let make_context = |environment, dispatch| {
        NormalizationContext::new(
            fixture_id,
            profile_id,
            BlobDigest::digest(environment),
            BlobDigest::digest(dispatch),
        )
    };
    let final_only = BTreeMap::from([(
        ObservationFamily::FinalLogits,
        ObservationCoverage::FinalEvaluatedPosition,
    )]);
    let all_positions = BTreeMap::from([(
        ObservationFamily::FinalLogits,
        ObservationCoverage::AllEvaluatedPositions,
    )]);
    let base = build_execution_context_id(
        make_context(b"env-a", b"dispatch-a"),
        &scenario,
        "adapter.v1",
        "evaluator.v1",
        ExecutionContainment::ProcessGroup,
        &final_only,
        false,
    )
    .unwrap();
    assert_eq!(
        base,
        build_execution_context_id(
            make_context(b"env-a", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &final_only,
            false,
        )
        .unwrap()
    );
    for changed in [
        build_execution_context_id(
            make_context(b"env-b", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &final_only,
            false,
        )
        .unwrap(),
        build_execution_context_id(
            make_context(b"env-a", b"dispatch-b"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &final_only,
            false,
        )
        .unwrap(),
        build_execution_context_id(
            make_context(b"env-a", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::CgroupV2,
            &final_only,
            false,
        )
        .unwrap(),
        build_execution_context_id(
            make_context(b"env-a", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &all_positions,
            false,
        )
        .unwrap(),
        build_execution_context_id(
            make_context(b"env-a", b"dispatch-a"),
            &scenario,
            "adapter.v1",
            "evaluator.v1",
            ExecutionContainment::ProcessGroup,
            &final_only,
            true,
        )
        .unwrap(),
    ] {
        assert_ne!(base, changed);
    }

    let observation = |value| CanonicalObservation {
        point: LogicalPoint {
            family: ObservationFamily::FinalLogits,
            layer: None,
        },
        sequence_id: 0,
        position: PositionRange::singleton(0).unwrap(),
        canonical_shape: vec![1],
        values: vec![value].into(),
    };
    let first_run = build_run_id(base, 1, &[0], None, &[observation(0.0)]).unwrap();
    let second_run = build_run_id(base, 1, &[0], None, &[observation(1.0)]).unwrap();
    assert_ne!(first_run, second_run);
}

fn test_model() -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(inferspec_schema::DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 8,
        layer_count: 2,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap()
}
