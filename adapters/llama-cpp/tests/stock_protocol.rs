//! End-to-end acceptance coverage for the stock llama.cpp b9986 adapter.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Write};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
use inferspec_llama_cpp_adapter::{
    INSTRUMENTED_ADAPTER_ID, INSTRUMENTED_EVALUATOR_ID, InstrumentationVerdict, STOCK_ADAPTER_ID,
    STOCK_EVALUATOR_ID, assess_instrumentation_sensitivity, instrumented_capabilities,
    stock_capabilities,
};
use inferspec_normalize::{
    NormalizedRun, Normalizer, ObservationAvailability, ObservationCoverage, ObservationFamily,
    StateDigestAvailability,
};
use inferspec_oracles::{ComparisonProfile, RepeatabilityAssessment, RepeatabilityProbe};
use inferspec_protocol::{
    AdapterErrorCode, ClientMessage, ContextConstraint, NumericType, ObservablePoint, PortablePath,
    PositionCoverage, RequestId, ServerMessage, read_message, write_message,
};
use inferspec_runner::{AdapterProgram, RunFailure, Runner, RunnerLimits};
use inferspec_schema::canonical_json;
use inferspec_schema::{CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde::Serialize;

const MIB: u64 = 1024 * 1024;
const FRAME_LIMIT: u32 = 64 * 1024;

#[path = "support/llama_identity.rs"]
mod identity;
use identity::{ExecutionModeIdentity, actual_identity_evidence};

struct TestFixture {
    _root: tempfile::TempDir,
    bundle: FixtureBundle,
    case: CaseSpec,
}

#[derive(Debug, Clone, Copy)]
enum FixtureMutation {
    None,
    ZeroWeights,
    DisagreeingSource,
    OutputHeadDelta,
}

#[test]
fn stock_handshake_claims_only_the_exact_cpu_f32_final_logits_subset() {
    let claimed = stock_capabilities();
    assert!(claimed.supports_v0_dense_cpu_f32_domain());
    assert_eq!(claimed.kv_dtypes(), &[NumericType::F32]);
    assert_eq!(
        claimed.context_constraint(),
        ContextConstraint::StockLlamaCppB9986V0
    );
    assert_eq!(claimed.observations().len(), 1);
    assert_eq!(
        claimed.observations()[0].point(),
        ObservablePoint::FinalLogits
    );
    assert_eq!(
        claimed.observations()[0].position_coverage(),
        PositionCoverage::FinalEvaluatedPosition
    );
    assert!(claimed.state_observations().is_empty());

    let fixture = fixture(
        model(false, 0.5),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        FixtureMutation::None,
    );
    let transport = run(&fixture).unwrap();
    match transport.handshake() {
        ServerMessage::Handshake {
            adapter_id,
            evaluator_id,
            capabilities,
            ..
        } => {
            assert_eq!(adapter_id.as_str(), STOCK_ADAPTER_ID);
            assert_eq!(evaluator_id.as_str(), STOCK_EVALUATOR_ID);
            assert_eq!(capabilities, &claimed);
        }
        other => panic!("expected handshake, got {other:?}"),
    }
}

#[test]
fn stock_protocol_preserves_prefill_decode_pending_and_exact_widening() {
    let prefill = fixture(
        model(false, 0.5),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        FixtureMutation::None,
    );
    let prefill = normalize(&prefill).unwrap();
    assert_eq!(prefill.committed_positions(), 2);
    assert_eq!(prefill.token_ids(), &[0, 1]);
    assert_final_logits_only(&prefill, 1);

    let decode = fixture(
        model(true, 0.5),
        ScenarioSpec::decode(vec![2], NonZeroU32::new(2).unwrap()).unwrap(),
        FixtureMutation::None,
    );
    let decode = normalize(&decode).unwrap();
    assert_eq!(decode.committed_positions(), 2);
    assert_eq!(decode.token_ids().len(), 3);
    assert_eq!(decode.token_ids()[0], 2);
    assert_final_logits_only(&decode, 1);
    assert_eq!(decode.state_digest(), StateDigestAvailability::Unavailable);
}

#[test]
fn exact_logit_ties_select_the_lowest_token_id() {
    let fixture = fixture(
        model(false, 0.5),
        ScenarioSpec::decode(vec![2], NonZeroU32::new(2).unwrap()).unwrap(),
        FixtureMutation::ZeroWeights,
    );
    let normalized = normalize(&fixture).unwrap();
    assert_eq!(normalized.token_ids(), &[2, 0, 0]);
    let logits = normalized.observations().next().unwrap().values();
    assert!(logits.iter().all(|value| value.to_bits() == 0));
}

#[test]
fn exact_predicate_rejection_precedes_semantic_weight_validation() {
    let fixture = fixture(
        model(false, 0.1),
        ScenarioSpec::prefill(vec![0]).unwrap(),
        FixtureMutation::DisagreeingSource,
    );
    assert!(matches!(
        run(&fixture),
        Err(RunFailure::Adapter {
            code: AdapterErrorCode::UnsupportedCapability
        })
    ));
}

#[test]
fn admitted_source_disagreement_is_a_typed_invalid_fixture() {
    let fixture = fixture(
        model(false, 0.5),
        ScenarioSpec::prefill(vec![0]).unwrap(),
        FixtureMutation::DisagreeingSource,
    );
    assert!(matches!(
        run(&fixture),
        Err(RunFailure::Adapter {
            code: AdapterErrorCode::InvalidFixture
        })
    ));
}

#[test]
fn final_logits_are_caused_by_the_loaded_output_head() {
    let scenario = ScenarioSpec::prefill(vec![0, 1]).unwrap();
    let baseline = fixture(model(false, 0.5), scenario.clone(), FixtureMutation::None);
    let changed = fixture(
        model(false, 0.5),
        scenario,
        FixtureMutation::OutputHeadDelta,
    );
    let baseline = normalize(&baseline).unwrap();
    let changed = normalize(&changed).unwrap();
    assert_ne!(final_logits(&baseline), final_logits(&changed));
}

#[test]
fn every_frozen_prefill_and_decode_shape_runs_end_to_end() {
    let scenarios = [
        ScenarioSpec::prefill(vec![0]).unwrap(),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(1).unwrap()).unwrap(),
        ScenarioSpec::decode(vec![0, 1], NonZeroU32::new(2).unwrap()).unwrap(),
    ];
    for scenario in scenarios {
        let fixture = fixture(model(false, 0.5), scenario, FixtureMutation::None);
        let run = normalize(&fixture).unwrap();
        assert_eq!(
            run.observations().next().unwrap().position_range().start() + 1,
            run.committed_positions()
        );
    }
}

#[test]
fn invalid_sequence_version_and_confined_path_fail_as_typed_requests() {
    let execute = ClientMessage::execute(
        RequestId::new("execute-first").unwrap(),
        PortablePath::new("fixture").unwrap(),
        PortablePath::new("blobs").unwrap(),
    );
    let messages = invoke_protocol(&[execute]);
    assert!(matches!(
        messages.as_slice(),
        [ServerMessage::Error {
            code: AdapterErrorCode::InvalidRequest,
            ..
        }]
    ));

    let messages = invoke_protocol(&[
        ClientMessage::handshake_with_version(RequestId::new("old-version").unwrap(), 1),
        ClientMessage::execute(
            RequestId::new("missing-path").unwrap(),
            PortablePath::new("fixture").unwrap(),
            PortablePath::new("blobs").unwrap(),
        ),
    ]);
    assert!(matches!(
        messages.as_slice(),
        [
            ServerMessage::Error {
                code: AdapterErrorCode::InvalidRequest,
                ..
            },
            ServerMessage::Error {
                code: AdapterErrorCode::InvalidRequest,
                ..
            }
        ]
    ));

    let messages = invoke_protocol(&[
        ClientMessage::handshake(RequestId::new("handshake").unwrap()),
        ClientMessage::execute(
            RequestId::new("missing-path").unwrap(),
            PortablePath::new("fixture").unwrap(),
            PortablePath::new("blobs").unwrap(),
        ),
    ]);
    assert!(matches!(
        messages.as_slice(),
        [
            ServerMessage::Handshake { .. },
            ServerMessage::Error {
                code: AdapterErrorCode::InvalidRequest,
                ..
            }
        ]
    ));
}

#[test]
fn instrumented_protocol_is_separate_and_emits_only_approved_final_position_families() {
    let claimed = instrumented_capabilities();
    assert_eq!(claimed.observations().len(), 5);
    for point in [
        ObservablePoint::AttentionQuery,
        ObservablePoint::AttentionKey,
        ObservablePoint::AttentionValue,
        ObservablePoint::FinalNormOutput,
        ObservablePoint::FinalLogits,
    ] {
        let claim = claimed
            .observations()
            .iter()
            .find(|claim| claim.point() == point)
            .unwrap();
        assert_eq!(
            claim.position_coverage(),
            PositionCoverage::FinalEvaluatedPosition
        );
    }
    assert!(claimed.state_observations().is_empty());

    let fixture = fixture(
        model(false, 0.5),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        FixtureMutation::None,
    );
    let transport = run_with_program(&fixture, &instrumented_program()).unwrap();
    match transport.handshake() {
        ServerMessage::Handshake {
            adapter_id,
            evaluator_id,
            capabilities,
            ..
        } => {
            assert_eq!(adapter_id.as_str(), INSTRUMENTED_ADAPTER_ID);
            assert_eq!(evaluator_id.as_str(), INSTRUMENTED_EVALUATOR_ID);
            assert_eq!(capabilities, &claimed);
        }
        other => panic!("expected handshake, got {other:?}"),
    }

    let instrumented = normalize_with_program(
        &fixture,
        &instrumented_program(),
        ExecutionModeIdentity::Instrumented,
    )
    .unwrap();
    let stock = normalize(&fixture).unwrap();
    assert_eq!(
        instrumented.committed_positions(),
        stock.committed_positions()
    );
    assert_eq!(instrumented.token_ids(), stock.token_ids());
    assert_eq!(final_logits(&instrumented), final_logits(&stock));
    let actual = instrumented
        .observations()
        .map(|observation| {
            (
                observation.logical_point().family(),
                observation.canonical_shape().to_vec(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        actual,
        BTreeMap::from([
            (ObservationFamily::AttentionQuery, vec![2, 2]),
            (ObservationFamily::AttentionKey, vec![1, 2]),
            (ObservationFamily::AttentionValue, vec![1, 2]),
            (ObservationFamily::FinalNormOutput, vec![4]),
            (ObservationFamily::FinalLogits, vec![3]),
        ])
    );
    assert!(
        instrumented
            .observations()
            .all(|observation| values_are_exact_f32_widenings(observation.values()))
    );
}

#[test]
fn three_fresh_processes_per_mode_are_repeatable_and_instrumentation_neutral() {
    let fixture = fixture(
        model(false, 0.5),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(4).unwrap()).unwrap(),
        FixtureMutation::None,
    );
    let stock_identity = actual_identity_evidence(ExecutionModeIdentity::Stock);
    let instrumented_identity = actual_identity_evidence(ExecutionModeIdentity::Instrumented);
    assert_eq!(
        stock_identity.environment,
        instrumented_identity.environment
    );
    assert_ne!(stock_identity.dispatch, instrumented_identity.dispatch);

    let stock = (0..3)
        .map(|_| normalize_with_identity(&fixture, &program(), stock_identity).unwrap())
        .collect::<Vec<_>>();
    let instrumented = (0..3)
        .map(|_| {
            normalize_with_identity(&fixture, &instrumented_program(), instrumented_identity)
                .unwrap()
        })
        .collect::<Vec<_>>();

    for runs in [&stock, &instrumented] {
        let borrowed = runs.iter().collect::<Vec<_>>();
        match RepeatabilityProbe::measure(&borrowed).unwrap() {
            RepeatabilityAssessment::Stable(evidence) => assert_eq!(evidence.run_count(), 3),
            RepeatabilityAssessment::Nondeterministic(noise) => panic!(
                "llama.cpp produced {} exact outputs across {} controlled runs",
                noise.distinct_output_count(),
                noise.run_count()
            ),
        }
    }

    for (stock, instrumented) in stock.iter().zip(&instrumented) {
        assert_eq!(stock.token_ids(), instrumented.token_ids());
        assert_eq!(
            stock.committed_positions(),
            instrumented.committed_positions()
        );
        assert_eq!(
            assess_instrumentation_sensitivity(
                &final_logit_values(stock),
                &final_logit_values(instrumented),
            ),
            InstrumentationVerdict::BitExact
        );
    }

    for dispatch in [
        &stock_identity.dispatch_json,
        &instrumented_identity.dispatch_json,
    ] {
        let dispatch: serde_json::Value = serde_json::from_slice(dispatch).unwrap();
        assert_eq!(dispatch["version"], 2);
        let expected_system_links = if cfg!(all(target_os = "windows", target_env = "msvc")) {
            "advapi32\n"
        } else if cfg!(target_vendor = "apple")
            || cfg!(target_os = "freebsd")
            || cfg!(target_os = "openbsd")
        {
            "c++\n"
        } else {
            "stdc++\n"
        };
        assert_eq!(
            dispatch["explicit_system_link_libraries"],
            expected_system_links
        );
        assert_eq!(
            dispatch["source_policy"],
            "b9986+inferspec.ggml-graph-size-defined-arithmetic.v1"
        );
        assert_eq!(
            dispatch["source_patch_sha256"],
            "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017"
        );
        assert_eq!(
            dispatch["effective_ggml_c_sha256"],
            "f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d"
        );
    }

    eprintln!(
        "environment_identity={}\nstock_dispatch_identity={}\n\
         instrumented_dispatch_identity={}\nenvironment_digest={}\n\
         stock_dispatch_digest={}\ninstrumented_dispatch_digest={}\n\
         stock_execution_context={}\ninstrumented_execution_context={}\n\
         stock_run_id={}\ninstrumented_run_id={}",
        String::from_utf8_lossy(&stock_identity.environment_json),
        String::from_utf8_lossy(&stock_identity.dispatch_json),
        String::from_utf8_lossy(&instrumented_identity.dispatch_json),
        stock_identity.environment,
        stock_identity.dispatch,
        instrumented_identity.dispatch,
        stock[0].execution_context_id(),
        instrumented[0].execution_context_id(),
        stock[0].run_id(),
        instrumented[0].run_id(),
    );
}

fn model(tied_embeddings: bool, rms_norm_epsilon: f64) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon,
        rope_theta: 10_000.0,
        tied_embeddings,
    })
    .unwrap()
}

fn fixture(model: ModelSpec, scenario: ScenarioSpec, mutation: FixtureMutation) -> TestFixture {
    let root = tempfile::tempdir().unwrap();
    let inputs = tempfile::tempdir_in(root.path()).unwrap();
    let mut tensors = model
        .expected_tensors()
        .enumerate()
        .map(|(tensor_index, spec)| {
            let shape = spec
                .shape()
                .iter()
                .map(|dimension| usize::try_from(*dimension).unwrap())
                .collect::<Vec<_>>();
            let values = (0..shape.iter().product())
                .map(|value_index| {
                    if matches!(mutation, FixtureMutation::ZeroWeights) {
                        0.0
                    } else if spec.name().contains("layernorm")
                        || spec.name() == "model.norm.weight"
                    {
                        1.0
                    } else {
                        let ordinal = tensor_index * 17 + value_index;
                        (f32::from(u8::try_from(ordinal % 11).unwrap()) - 5.0) / 16.0
                    }
                })
                .collect::<Vec<_>>();
            (spec.name().to_owned(), shape, values)
        })
        .collect::<Vec<_>>();
    if matches!(mutation, FixtureMutation::OutputHeadDelta) {
        let (_, _, values) = tensors
            .iter_mut()
            .find(|(name, _, _)| name == "lm_head.weight")
            .expect("the output-head causality fixture is untied");
        for value in values {
            *value += 0.5;
        }
    }
    let safetensors_bytes = serialize_safetensors(&tensors);
    let mut source_bytes = tensors
        .iter()
        .flat_map(|(_, _, values)| values)
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    if matches!(mutation, FixtureMutation::DisagreeingSource) {
        source_bytes[0] ^= 1;
    }

    let safetensors = inputs.path().join("model.safetensors");
    let config = inputs.path().join("config.json");
    let tokenizer = inputs.path().join("tokenizer.json");
    let source = inputs.path().join("source-weights.bin");
    fs::write(&safetensors, safetensors_bytes).unwrap();
    fs::write(&config, canonical_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(&source, source_bytes).unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(&scenario).unwrap(),
        source,
        br#"{"generator":"a3-llama-07-acceptance","version":0}"#.to_vec(),
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    let case = CaseSpec::new(model, scenario).unwrap();
    drop(inputs);
    TestFixture {
        _root: root,
        bundle,
        case,
    }
}

fn serialize_safetensors(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    #[derive(Serialize)]
    struct Header {
        dtype: &'static str,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }

    let mut offset = 0;
    let mut header = BTreeMap::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = offset;
        for value in values {
            data.extend_from_slice(&value.to_bits().to_le_bytes());
            offset += 4;
        }
        header.insert(
            name,
            Header {
                dtype: "F32",
                shape: shape.clone(),
                data_offsets: [start, offset],
            },
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let padding = (8 - header.len() % 8) % 8;
    let mut bytes = u64::try_from(header.len() + padding)
        .unwrap()
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend(std::iter::repeat_n(b' ', padding));
    bytes.extend_from_slice(&data);
    bytes
}

fn llama_cpp_b9986_tiny_v0() -> Runner {
    Runner::new(
        RunnerLimits::new(
            Duration::from_secs(60),
            128 * 1024,
            128 * 1024,
            64 * 1024,
            MIB,
            4 * MIB,
        )
        .unwrap(),
    )
}

fn program() -> AdapterProgram {
    AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_inferspec-llama-cpp-stock")),
        std::iter::empty::<&str>(),
    )
    .unwrap()
    .with_cpu_thread_count(NonZeroUsize::new(1).unwrap())
}

fn instrumented_program() -> AdapterProgram {
    AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_inferspec-llama-cpp-instrumented")),
        std::iter::empty::<&str>(),
    )
    .unwrap()
    .with_cpu_thread_count(NonZeroUsize::new(1).unwrap())
}

fn invoke_protocol(messages: &[ClientMessage]) -> Vec<ServerMessage> {
    let working = tempfile::tempdir().unwrap();
    let mut input = Vec::new();
    for message in messages {
        write_message(&mut input, message, FRAME_LIMIT).unwrap();
    }
    let mut child = Command::new(env!("CARGO_BIN_EXE_inferspec-llama-cpp-stock"))
        .current_dir(working.path())
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&input).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "adapter stderr was nonempty");
    assert!(output.stderr.is_empty());
    let mut cursor = Cursor::new(output.stdout);
    let mut decoded = Vec::new();
    while let Some(message) = read_message(&mut cursor, FRAME_LIMIT).unwrap() {
        decoded.push(message);
    }
    decoded
}

fn run(fixture: &TestFixture) -> Result<inferspec_runner::RunSuccess, RunFailure> {
    run_with_program(fixture, &program())
}

fn run_with_program(
    fixture: &TestFixture,
    program: &AdapterProgram,
) -> Result<inferspec_runner::RunSuccess, RunFailure> {
    llama_cpp_b9986_tiny_v0().execute(program, &fixture.bundle)
}

fn normalize(fixture: &TestFixture) -> Result<NormalizedRun, Box<dyn std::error::Error>> {
    normalize_with_program(fixture, &program(), ExecutionModeIdentity::Stock)
}

fn normalize_with_program(
    fixture: &TestFixture,
    program: &AdapterProgram,
    mode: ExecutionModeIdentity,
) -> Result<NormalizedRun, Box<dyn std::error::Error>> {
    normalize_with_identity(fixture, program, actual_identity_evidence(mode))
}

fn normalize_with_identity(
    fixture: &TestFixture,
    program: &AdapterProgram,
    identity: &identity::IdentityEvidence,
) -> Result<NormalizedRun, Box<dyn std::error::Error>> {
    let transport = run_with_program(fixture, program)?;
    let profile = ComparisonProfile::load_committed()?;
    let normalizer = Normalizer::new(
        &fixture.bundle,
        &fixture.case,
        profile.id(),
        identity.environment,
        identity.dispatch,
    )?;
    Ok(normalizer.normalize(&transport)?)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the assertion proves every protocol f64 is an exact widening of finite f32"
)]
fn assert_final_logits_only(run: &NormalizedRun, position: u32) {
    assert_eq!(run.adapter_id(), STOCK_ADAPTER_ID);
    assert_eq!(run.evaluator_id(), STOCK_EVALUATOR_ID);
    assert_eq!(run.observations().len(), 1);
    let observation = run.observations().next().unwrap();
    assert_eq!(
        observation.logical_point().family(),
        ObservationFamily::FinalLogits
    );
    assert_eq!(observation.position_range().start(), position);
    assert_eq!(observation.canonical_shape(), &[3]);
    assert!(observation.values().iter().all(|value| {
        if !value.is_finite() {
            return false;
        }
        let narrowed = *value as f32;
        f64::from(narrowed).to_bits() == value.to_bits()
    }));
    let ObservationAvailability::Available(view) = run.availability(ObservationFamily::FinalLogits)
    else {
        panic!("final logits must be available");
    };
    assert_eq!(
        view.position_coverage(),
        ObservationCoverage::FinalEvaluatedPosition
    );
    for family in ObservationFamily::ALL {
        if family != ObservationFamily::FinalLogits {
            assert!(matches!(
                run.availability(family),
                ObservationAvailability::Unavailable
            ));
        }
    }
}

fn final_logits(run: &NormalizedRun) -> Vec<u64> {
    run.observations()
        .find(|observation| observation.logical_point().family() == ObservationFamily::FinalLogits)
        .unwrap()
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn final_logit_values(run: &NormalizedRun) -> Vec<f64> {
    run.observations()
        .find(|observation| observation.logical_point().family() == ObservationFamily::FinalLogits)
        .unwrap()
        .values()
        .to_vec()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the assertion proves every protocol f64 is an exact widening of finite f32"
)]
fn values_are_exact_f32_widenings(values: &[f64]) -> bool {
    values.iter().all(|value| {
        let narrowed = *value as f32;
        value.is_finite() && f64::from(narrowed).to_bits() == value.to_bits()
    })
}
