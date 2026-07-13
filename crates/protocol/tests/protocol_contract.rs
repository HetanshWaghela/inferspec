//! Acceptance coverage for the frozen adapter wire contract.

use std::io::Cursor;

use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, AdapterErrorCode, BlobRef, CapabilityPredicate, ClientMessage, DType,
    FrameError, Layout, PortablePath, RequestId, ServerEvent, ServerMessage, SessionError,
    SessionState, StorageKind, read_message, write_message,
};
use inferspec_schema::BlobDigest;

const LIMIT: u32 = 4096;

#[test]
fn frame_prefix_and_canonical_payload_are_exact() {
    let message = ClientMessage::handshake(RequestId::new("request-1").unwrap());
    let mut bytes = Vec::new();
    write_message(&mut bytes, &message, LIMIT).unwrap();

    let payload = br#"{"kind":"handshake","protocol_version":0,"request_id":"request-1"}"#;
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
fn capability_claims_are_constraints_and_match_only_the_frozen_profile() {
    let capability = CapabilityPredicate::reference_v0();
    assert_eq!(capability.profile_versions(), &[0]);
    assert!(capability.supports_reference_v0_cpu_f32());
    assert!(!capability.supports_profile_version(ADAPTER_PROTOCOL_VERSION + 1));
    assert!(!capability.observable_points().is_empty());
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
        assert!(capability.observable_points().contains(&classified));
    }
    assert!(inferspec_protocol::ObservablePoint::from_logical_point("block[x].v").is_none());
    assert!(inferspec_protocol::ObservablePoint::from_logical_point("unknown").is_none());

    let empty = br#"{"architectures":[],"context_constraint":"validated_model_context","devices":["cpu"],"kv_dtypes":["f64"],"observable_points":["final_logits"],"profile_versions":[0],"weight_dtypes":["f32"]}"#;
    assert!(serde_json::from_slice::<CapabilityPredicate>(empty).is_err());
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
