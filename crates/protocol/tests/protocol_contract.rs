//! Acceptance coverage for the frozen adapter wire contract.

use std::io::Cursor;
use std::num::NonZeroU32;

use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, AdapterErrorCode, Architecture, BlobRef, CapabilityPredicate,
    ClientMessage, ContextConstraint, DType, Device, FrameError, ImplementationId, Layout,
    NumericType, ObservablePoint, ObservationCapability, PortablePath, PositionCoverage, RequestId,
    ServerEvent, ServerMessage, SessionError, SessionState, StorageKind, read_message,
    write_message,
};
use inferspec_schema::{BlobDigest, CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};

const LIMIT: u32 = 4096;

#[test]
fn frame_prefix_and_canonical_payload_are_exact() {
    let message = ClientMessage::handshake(RequestId::new("request-1").unwrap());
    let mut bytes = Vec::new();
    write_message(&mut bytes, &message, LIMIT).unwrap();

    let payload = br#"{"kind":"handshake","protocol_version":2,"request_id":"request-1"}"#;
    assert_eq!(
        &bytes[..4],
        &u32::try_from(payload.len()).unwrap().to_be_bytes()
    );
    assert_eq!(&bytes[4..], payload);
    assert_eq!(
        read_message::<_, ClientMessage>(&mut Cursor::new(bytes), LIMIT)
            .unwrap()
            .unwrap(),
        message
    );
}

#[test]
fn decoder_rejects_oversize_truncation_noncanonical_duplicates_and_unknowns() {
    let oversize = (LIMIT + 1).to_be_bytes().to_vec();
    assert!(matches!(
        read_message::<_, ClientMessage>(&mut Cursor::new(oversize), LIMIT),
        Err(FrameError::FrameTooLarge { .. })
    ));

    assert!(matches!(
        read_message::<_, ClientMessage>(&mut Cursor::new([0_u8, 0]), LIMIT),
        Err(FrameError::TruncatedLength)
    ));
    let mut truncated = 10_u32.to_be_bytes().to_vec();
    truncated.extend_from_slice(b"{}");
    assert!(matches!(
        read_message::<_, ClientMessage>(&mut Cursor::new(truncated), LIMIT),
        Err(FrameError::TruncatedPayload { .. })
    ));

    for payload in [
        br#"{ "kind":"handshake","protocol_version":0,"request_id":"a"}"#.as_slice(),
        br#"{"kind":"handshake","protocol_version":0,"protocol_version":0,"request_id":"a"}"#,
        br#"{"extra":0,"kind":"handshake","protocol_version":0,"request_id":"a"}"#,
    ] {
        let mut framed = u32::try_from(payload.len()).unwrap().to_be_bytes().to_vec();
        framed.extend_from_slice(payload);
        assert!(read_message::<_, ClientMessage>(&mut Cursor::new(framed), LIMIT).is_err());
    }
}

#[test]
fn blob_references_are_relative_typed_and_length_consistent() {
    let bytes = [0_u8; 16];
    let blob = BlobRef::new(
        BlobDigest::digest(&bytes),
        u64::try_from(bytes.len()).unwrap(),
        DType::F64,
        vec![2],
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new("blobs/0123456789abcdef.f64le").unwrap(),
    )
    .unwrap();
    assert_eq!(blob.byte_length(), 16);
    assert_eq!(blob.path().as_str(), "blobs/0123456789abcdef.f64le");

    for invalid in [
        "",
        "/absolute",
        "../escape",
        "a/../b",
        "./a",
        "C:/drive",
        "a\\b",
    ] {
        assert!(PortablePath::new(invalid).is_err(), "accepted {invalid}");
    }
    assert!(
        BlobRef::new(
            BlobDigest::digest(&bytes),
            15,
            DType::F64,
            vec![2],
            Layout::RowMajor,
            StorageKind::File,
            PortablePath::new("blob.bin").unwrap(),
        )
        .is_err()
    );

    let cross_platform_length = u64::from(u32::MAX) * 8;
    let large = BlobRef::new(
        BlobDigest::digest(b"fixed-width-length-test"),
        cross_platform_length,
        DType::F64,
        vec![u32::MAX],
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new("large.f64le").unwrap(),
    )
    .unwrap();
    assert_eq!(large.byte_length(), cross_platform_length);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one table-like capability contract test covers construction and strict decoding"
)]
fn capability_claims_are_constraints_and_match_only_the_frozen_profile() {
    for invalid in ["", "contains space", "../path", "unicodé", "x/y"] {
        assert!(ImplementationId::new(invalid).is_err());
    }
    assert!(
        inferspec_schema::canonical_json::from_slice::<ImplementationId>(br#""../path""#).is_err()
    );
    let implementation = ImplementationId::new("engine.commit-123_v1").unwrap();
    let implementation_json = inferspec_schema::canonical_json::to_vec(&implementation).unwrap();
    assert_eq!(
        inferspec_schema::canonical_json::from_slice::<ImplementationId>(&implementation_json)
            .unwrap(),
        implementation
    );
    let capability = CapabilityPredicate::reference_v0();
    assert_eq!(capability.profile_versions(), &[0]);
    assert!(capability.supports_reference_v0_cpu_f32());
    assert!(!capability.supports_profile_version(inferspec_schema::SPEC_VERSION + 1));
    assert!(!capability.observations().is_empty());
    assert_eq!(
        capability.state_observations(),
        &[inferspec_protocol::StateObservation::SemanticKvDigestV0]
    );
    for point in [
        "embedding_out",
        "block[0].attention_norm_out",
        "block[0].q_post_rope",
        "block[0].k_post_rope",
        "block[0].v",
        "block[0].attention_scores",
        "block[0].attention_probabilities",
        "block[0].attn_out",
        "block[0].post_attention_residual",
        "block[0].ffn_norm_out",
        "block[0].mlp_gate",
        "block[0].mlp_up",
        "block[0].mlp_product",
        "block[0].mlp_out",
        "block[0].resid_out",
        "final_norm_out",
        "logits",
        "filtered_logits",
    ] {
        let classified = inferspec_protocol::ObservablePoint::from_logical_point(point)
            .unwrap_or_else(|| panic!("unclassified emitted point: {point}"));
        assert!(capability.supports_observation(classified));
    }
    assert!(inferspec_protocol::ObservablePoint::from_logical_point("block[x].v").is_none());
    assert!(inferspec_protocol::ObservablePoint::from_logical_point("unknown").is_none());

    let empty = br#"{"architectures":[],"context_constraint":"validated_model_context","devices":["cpu"],"kv_dtypes":["f64"],"observations":[{"point":"final_logits","position_coverage":"final_evaluated_position"}],"profile_versions":[0],"state_observations":[],"weight_dtypes":["f32"]}"#;
    assert!(serde_json::from_slice::<CapabilityPredicate>(empty).is_err());

    let partial = CapabilityPredicate::new(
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
        Vec::new(),
    )
    .unwrap();
    assert!(partial.supports_v0_dense_cpu_f32_domain());
    assert!(partial.state_observations().is_empty());

    let candle = CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::StockCandleV0,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .unwrap();
    assert!(candle.supports_v0_dense_cpu_f32_domain());
    assert_eq!(candle.kv_dtypes(), &[NumericType::F32]);
    let encoded_candle = inferspec_schema::canonical_json::to_vec(&candle).unwrap();
    assert!(
        std::str::from_utf8(&encoded_candle)
            .unwrap()
            .contains(r#""context_constraint":"stock_candle_v0""#)
    );

    let stock_case = |prompt_length: usize| {
        let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            vocab_size: 2,
            context_length: 32_768,
            layer_count: 1,
            hidden_size: 2,
            query_head_count: 1,
            kv_head_count: 1,
            intermediate_size: 2,
            rms_norm_epsilon: 0.5,
            rope_theta: 10_000.0,
            tied_embeddings: false,
        })
        .unwrap();
        CaseSpec::new(
            model,
            ScenarioSpec::prefill(vec![0; prompt_length]).unwrap(),
        )
        .unwrap()
    };
    assert!(candle.supports_case(&stock_case(2_048)));
    assert!(!candle.supports_case(&stock_case(2_049)));

    let risky_cache_model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 2,
        layer_count: 1,
        hidden_size: 8,
        query_head_count: 4,
        kv_head_count: 4,
        intermediate_size: 8,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap();
    let safe_cache = CaseSpec::new(
        risky_cache_model.clone(),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(1).unwrap()).unwrap(),
    )
    .unwrap();
    let unsafe_cache = CaseSpec::new(
        risky_cache_model,
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
    )
    .unwrap();
    assert!(candle.supports_case(&safe_cache));
    assert!(!candle.supports_case(&unsafe_cache));

    let ambiguous_kv = CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32, NumericType::F64],
        ContextConstraint::ValidatedModelContext,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .unwrap();
    assert!(!ambiguous_kv.supports_v0_dense_cpu_f32_domain());
    let encoded = inferspec_schema::canonical_json::to_vec(&partial).unwrap();
    assert_eq!(
        inferspec_schema::canonical_json::from_slice::<CapabilityPredicate>(&encoded).unwrap(),
        partial
    );
    assert!(
        CapabilityPredicate::new(
            vec![0],
            vec![Architecture::DenseLlamaGqaV0],
            vec![Device::Cpu],
            vec![NumericType::F32],
            vec![NumericType::F64],
            ContextConstraint::ValidatedModelContext,
            vec![
                ObservationCapability::new(
                    ObservablePoint::FinalLogits,
                    PositionCoverage::AllEvaluatedPositions,
                ),
                ObservationCapability::new(
                    ObservablePoint::FinalLogits,
                    PositionCoverage::FinalEvaluatedPosition,
                ),
            ],
            Vec::new(),
        )
        .is_err()
    );
    let duplicate_claim = br#"{"architectures":["dense_llama_gqa_v0"],"context_constraint":"validated_model_context","devices":["cpu"],"kv_dtypes":["f64"],"observations":[{"point":"final_logits","position_coverage":"all_evaluated_positions"},{"point":"final_logits","position_coverage":"final_evaluated_position"}],"profile_versions":[0],"state_observations":[],"weight_dtypes":["f32"]}"#;
    assert!(serde_json::from_slice::<CapabilityPredicate>(duplicate_claim).is_err());
    assert!(
        CapabilityPredicate::new(
            vec![0],
            vec![Architecture::DenseLlamaGqaV0],
            vec![Device::Cpu],
            vec![NumericType::F32],
            vec![NumericType::F64],
            ContextConstraint::ValidatedModelContext,
            vec![ObservationCapability::new(
                ObservablePoint::FilteredLogits,
                PositionCoverage::FinalEvaluatedPosition,
            )],
            Vec::new(),
        )
        .is_err()
    );
}

#[test]
fn protocol_v2_adds_only_the_exact_llama_cpp_b9986_constraint() {
    assert_eq!(ADAPTER_PROTOCOL_VERSION, 2);
    let capability = CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::StockLlamaCppB9986V0,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .unwrap();
    assert!(capability.supports_v0_dense_cpu_f32_domain());

    let case = |input: DenseLlamaGqaV0Input, tied_embeddings| {
        let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            tied_embeddings,
            ..input
        })
        .unwrap();
        CaseSpec::new(model, ScenarioSpec::prefill(vec![0, 1]).unwrap()).unwrap()
    };
    let exact = DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    };
    assert!(capability.supports_case(&case(exact.clone(), false)));
    assert!(capability.supports_case(&case(exact.clone(), true)));

    let unsupported = [
        DenseLlamaGqaV0Input {
            vocab_size: 4,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            context_length: 5,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            layer_count: 2,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            hidden_size: 8,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            query_head_count: 1,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            kv_head_count: 2,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            intermediate_size: 8,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            rms_norm_epsilon: 0.1,
            ..exact.clone()
        },
        DenseLlamaGqaV0Input {
            rope_theta: 10_000.1,
            ..exact
        },
    ];
    for input in unsupported {
        assert!(!capability.supports_case(&case(input, false)));
    }

    let encoded = inferspec_schema::canonical_json::to_vec(&capability).unwrap();
    assert!(
        std::str::from_utf8(&encoded)
            .unwrap()
            .contains(r#""context_constraint":"stock_llama_cpp_b9986_v0""#)
    );
    assert_eq!(
        inferspec_schema::canonical_json::from_slice::<CapabilityPredicate>(&encoded).unwrap(),
        capability
    );
}

#[test]
fn generic_handshake_preserves_caller_owned_identity_and_capabilities() {
    let request_id = RequestId::new("candle-handshake").unwrap();
    let adapter_id = ImplementationId::new("inferspec.candle-stock.v1").unwrap();
    let evaluator_id = ImplementationId::new("candle.llama-0_11_0-cpu-f32.v1").unwrap();
    let capabilities = CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::ValidatedModelContext,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .unwrap();

    assert_eq!(
        ServerMessage::handshake(
            request_id.clone(),
            adapter_id.clone(),
            evaluator_id.clone(),
            capabilities.clone(),
        ),
        ServerMessage::Handshake {
            protocol_version: ADAPTER_PROTOCOL_VERSION,
            request_id,
            adapter_id,
            evaluator_id,
            capabilities,
        }
    );
}

#[test]
fn unavailable_state_digest_must_be_absent_not_null() {
    let token_bytes = 0_u32.to_le_bytes();
    let tokens = BlobRef::new(
        BlobDigest::digest(&token_bytes),
        4,
        DType::U32,
        vec![1],
        Layout::RowMajor,
        StorageKind::File,
        PortablePath::new("blobs/token").unwrap(),
    )
    .unwrap();
    let message = ServerMessage::complete(RequestId::new("run").unwrap(), 0, tokens, 1, None);
    let missing = inferspec_schema::canonical_json::to_vec(&message).unwrap();
    assert!(!String::from_utf8_lossy(&missing).contains("state_digest"));
    assert!(inferspec_schema::canonical_json::from_slice::<ServerMessage>(&missing).is_ok());

    let mut explicit_null = serde_json::to_value(message).unwrap();
    explicit_null
        .as_object_mut()
        .unwrap()
        .insert("state_digest".into(), serde_json::Value::Null);
    let explicit_null = inferspec_schema::canonical_json::to_vec(&explicit_null).unwrap();
    assert!(inferspec_schema::canonical_json::from_slice::<ServerMessage>(&explicit_null).is_err());
}

#[test]
fn session_rejects_wrong_version_order_duplicate_requests_and_event_gaps() {
    let request = RequestId::new("r1").unwrap();
    let mut state = SessionState::new();
    assert!(matches!(
        state.accept_client(&ClientMessage::execute(
            request.clone(),
            PortablePath::new("fixture").unwrap(),
            PortablePath::new("blobs").unwrap(),
        )),
        Err(SessionError::HandshakeRequired)
    ));
    state
        .accept_client(&ClientMessage::handshake(request.clone()))
        .unwrap();
    assert!(matches!(
        state.accept_client(&ClientMessage::handshake(request.clone())),
        Err(SessionError::HandshakeAlreadyCompleted)
    ));
    let execute = ClientMessage::execute(
        RequestId::new("run").unwrap(),
        PortablePath::new("fixture").unwrap(),
        PortablePath::new("blobs").unwrap(),
    );
    state.accept_client(&execute).unwrap();
    assert!(matches!(
        state.accept_client(&execute),
        Err(SessionError::DuplicateRequest(_))
    ));

    let wrong = ClientMessage::handshake_with_version(
        RequestId::new("wrong").unwrap(),
        ADAPTER_PROTOCOL_VERSION + 1,
    );
    assert!(matches!(
        SessionState::new().accept_client(&wrong),
        Err(SessionError::UnsupportedVersion { .. })
    ));

    let mut events = ServerEvent::new(RequestId::new("run").unwrap());
    events
        .accept(&ServerMessage::error(
            RequestId::new("run").unwrap(),
            0,
            AdapterErrorCode::InvalidRequest,
            "invalid request",
        ))
        .unwrap();
    assert!(matches!(
        events.accept(&ServerMessage::error(
            RequestId::new("run").unwrap(),
            2,
            AdapterErrorCode::InvalidRequest,
            "invalid request",
        )),
        Err(SessionError::RequestAlreadyTerminal(_))
    ));

    let mut gaps = ServerEvent::new(RequestId::new("gap").unwrap());
    assert!(matches!(
        gaps.accept(&ServerMessage::error(
            RequestId::new("gap").unwrap(),
            1,
            AdapterErrorCode::InvalidRequest,
            "invalid request",
        )),
        Err(SessionError::UnexpectedSequence { .. })
    ));
}
