//! Acceptance coverage for the bounded stock Candle CPU proof spike.

use std::collections::BTreeMap;
use std::fs;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::time::Duration;

use inferspec_candle_adapter::{ADAPTER_ID, EVALUATOR_ID, capabilities};
use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
use inferspec_normalize::{
    NormalizedRun, Normalizer, ObservationAvailability, ObservationCoverage, ObservationFamily,
    StateDigestAvailability,
};
use inferspec_oracles::{ComparisonProfile, RepeatabilityAssessment, RepeatabilityProbe};
use inferspec_protocol::{
    AdapterErrorCode, ContextConstraint, NumericType, ObservablePoint, PositionCoverage,
    ServerMessage,
};
use inferspec_runner::{AdapterProgram, RunFailure, Runner, RunnerLimits};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde::Serialize;

const THREAD_COUNT: usize = 1;

#[path = "support/identity.rs"]
mod identity;
use identity::{
    actual_identity_evidence, identity_digest, synthetic_dispatch_identity,
    synthetic_environment_identity,
};

#[derive(Clone, Serialize)]
struct EnvironmentIdentity {
    schema: String,
    version: u32,
    operating_system: String,
    operating_system_version: String,
    architecture: String,
    cpu_model: String,
    cpu_features: String,
    rayon_num_threads: String,
    candle_num_threads: String,
    inherited_environment: String,
}

#[derive(Clone, Serialize)]
struct DispatchIdentity {
    schema: String,
    version: u32,
    candle_versions: String,
    candle_source_commit: String,
    stock_model_path: String,
    backend: String,
    weight_dtype: String,
    kv_dtype: String,
    accelerator_features: String,
    compiler: String,
    target_triple: String,
    effective_rustflags: String,
    rustc_cfg: String,
    cargo_profile: String,
    cargo_features: String,
    lockfile_digest: String,
    feature_graph_digest: String,
    adapter_source_digest: String,
    adapter_binary_digest: String,
    artifact_trust: String,
}

struct IdentityEvidence {
    environment_json: Vec<u8>,
    dispatch_json: Vec<u8>,
    environment: BlobDigest,
    dispatch: BlobDigest,
}

#[derive(Debug, Clone, Copy)]
enum ArtifactMutation {
    None,
    Malformed,
    DuplicateName,
    MissingTensor,
    NonFinite,
    OutputHeadDelta,
    WrongDtype,
    WrongShape,
    SourceBitsDiffer,
}

impl ArtifactMutation {
    const fn tag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Malformed => "malformed",
            Self::DuplicateName => "duplicate-name",
            Self::MissingTensor => "missing-tensor",
            Self::NonFinite => "non-finite",
            Self::OutputHeadDelta => "output-head-delta",
            Self::WrongDtype => "wrong-dtype",
            Self::WrongShape => "wrong-shape",
            Self::SourceBitsDiffer => "source-bits-differ",
        }
    }
}

#[derive(Clone)]
struct TestTensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

struct TestFixture {
    _root: tempfile::TempDir,
    bundle: FixtureBundle,
    case: CaseSpec,
}

#[test]
fn handshake_truthfully_claims_only_stock_cpu_f32_final_logits() {
    let claimed = capabilities();
    assert!(claimed.supports_v0_dense_cpu_f32_domain());
    assert_eq!(claimed.kv_dtypes(), &[NumericType::F32]);
    assert_eq!(
        claimed.context_constraint(),
        ContextConstraint::StockCandleV0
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
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    let transport = run(&fixture).unwrap();
    match transport.handshake() {
        ServerMessage::Handshake {
            adapter_id,
            evaluator_id,
            capabilities: actual,
            ..
        } => {
            assert_eq!(adapter_id.as_str(), ADAPTER_ID);
            assert_eq!(evaluator_id.as_str(), EVALUATOR_ID);
            assert_eq!(actual, &claimed);
        }
        other => panic!("expected a handshake, got {other:?}"),
    }
}

#[test]
fn stock_mapping_accepts_exact_parameters_and_rejects_silent_narrowing() {
    for tied_embeddings in [false, true] {
        let fixture = fixture(
            standard_model(tied_embeddings, 0.5, 10_000.0),
            ScenarioSpec::prefill(vec![0, 1]).unwrap(),
            ArtifactMutation::None,
            false,
        );
        let normalized = normalize_once(&fixture).unwrap();
        assert_eq!(normalized.committed_positions(), 2);
        assert_eq!(normalized.token_ids(), &[0, 1]);
    }

    for model in [
        standard_model(false, 0.1, 10_000.0),
        standard_model(false, 0.5, 10_000.1),
    ] {
        let fixture = fixture(
            model,
            ScenarioSpec::prefill(vec![0]).unwrap(),
            ArtifactMutation::None,
            false,
        );
        assert!(matches!(
            run(&fixture),
            Err(RunFailure::Adapter {
                code: AdapterErrorCode::UnsupportedCapability
            })
        ));
    }
}

#[test]
fn artifact_preflight_rejects_malformed_duplicate_nonfinite_and_structural_mismatches() {
    for mutation in [
        ArtifactMutation::Malformed,
        ArtifactMutation::DuplicateName,
        ArtifactMutation::MissingTensor,
        ArtifactMutation::NonFinite,
        ArtifactMutation::WrongDtype,
        ArtifactMutation::WrongShape,
        ArtifactMutation::SourceBitsDiffer,
    ] {
        let fixture = fixture(
            standard_model(false, 0.5, 10_000.0),
            ScenarioSpec::prefill(vec![0]).unwrap(),
            mutation,
            false,
        );
        assert!(
            matches!(
                run(&fixture),
                Err(RunFailure::Adapter {
                    code: AdapterErrorCode::InvalidFixture
                })
            ),
            "{mutation:?} must fail as a typed fixture error before stock loading"
        );
    }
}

#[test]
fn final_logits_are_caused_by_stock_candle_weight_inputs() {
    let scenario = ScenarioSpec::prefill(vec![0, 1]).unwrap();
    let baseline = fixture(
        standard_model(false, 0.5, 10_000.0),
        scenario.clone(),
        ArtifactMutation::None,
        false,
    );
    let changed = fixture(
        standard_model(false, 0.5, 10_000.0),
        scenario,
        ArtifactMutation::OutputHeadDelta,
        false,
    );
    let baseline = normalize_once(&baseline).unwrap();
    let changed = normalize_once(&changed).unwrap();
    let logits = |run: &NormalizedRun| {
        run.observations()
            .find(|observation| {
                observation.logical_point().family() == ObservationFamily::FinalLogits
            })
            .unwrap()
            .values()
            .to_vec()
    };
    assert_ne!(logits(&baseline), logits(&changed));
    assert_final_logits_only(&baseline, 1, 3);
    assert_final_logits_only(&changed, 1, 3);
}

#[test]
fn missing_or_nonunit_runner_thread_controls_are_internal_failures() {
    let fixture = fixture(
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::prefill(vec![0]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    for count in [None, NonZeroUsize::new(2)] {
        let program = adapter_program_with_thread_count(count);
        assert!(matches!(
            runner().execute(&program, &fixture.bundle),
            Err(RunFailure::Adapter {
                code: AdapterErrorCode::Internal
            })
        ));
    }
}

#[test]
fn context_above_the_frozen_plugin_bound_is_unsupported_before_allocation() {
    let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 32_769,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap();
    let fixture = fixture(
        model,
        ScenarioSpec::prefill(vec![0]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(matches!(
        run(&fixture),
        Err(RunFailure::Adapter {
            code: AdapterErrorCode::UnsupportedCapability
        })
    ));
}

#[test]
fn quadratic_prefill_above_the_approved_budget_is_unsupported_before_candle() {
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
    let fixture = fixture(
        model,
        ScenarioSpec::prefill(vec![0; 2_049]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(matches!(
        run(&fixture),
        Err(RunFailure::Adapter {
            code: AdapterErrorCode::UnsupportedCapability
        })
    ));
}

#[test]
fn prefill_and_decode_preserve_v0_committed_and_pending_semantics() {
    let prefill = fixture(
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    let prefill_run = normalize_once(&prefill).unwrap();
    assert_eq!(prefill_run.committed_positions(), 2);
    assert_eq!(prefill_run.token_ids(), &[0, 1]);
    assert_final_logits_only(&prefill_run, 1, 3);

    let decode = fixture(
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        ArtifactMutation::None,
        false,
    );
    let decode_run = normalize_once(&decode).unwrap();
    assert_eq!(decode_run.committed_positions(), 2);
    assert_eq!(decode_run.token_ids().len(), 3);
    assert_eq!(decode_run.token_ids()[0], 0);
    assert_final_logits_only(&decode_run, 1, 3);
    assert_eq!(
        decode_run.state_digest(),
        StateDigestAvailability::Unavailable
    );
}

#[test]
fn exact_top_logit_ties_select_the_lowest_token_id() {
    let fixture = fixture(
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::decode(vec![2], NonZeroU32::new(2).unwrap()).unwrap(),
        ArtifactMutation::None,
        true,
    );
    let normalized = normalize_once(&fixture).unwrap();
    assert_eq!(normalized.token_ids(), &[2, 0, 0]);
    let final_logits = normalized
        .observations()
        .find(|observation| observation.logical_point().family() == ObservationFamily::FinalLogits)
        .unwrap();
    assert!(final_logits.values().iter().all(|value| *value == 0.0));
}

#[test]
fn only_decode_cases_exposed_to_the_stock_cache_bug_are_unsupported() {
    let risky_model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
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

    let safe_prefill = fixture(
        risky_model.clone(),
        ScenarioSpec::prefill(vec![0, 1]).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(normalize_once(&safe_prefill).is_ok());

    let safe_single_emission = fixture(
        risky_model.clone(),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(1).unwrap()).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(normalize_once(&safe_single_emission).is_ok());

    let affected_decode = fixture(
        risky_model,
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(matches!(
        run(&affected_decode),
        Err(RunFailure::Adapter {
            code: AdapterErrorCode::UnsupportedCapability
        })
    ));

    let equal_boundary = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 2,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 2,
        intermediate_size: 6,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap();
    let safe_equal_boundary = fixture(
        equal_boundary,
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        ArtifactMutation::None,
        false,
    );
    assert!(normalize_once(&safe_equal_boundary).is_ok());
}

#[test]
fn three_fresh_stock_subprocesses_are_exactly_repeatable_without_comparison() {
    let fixture = fixture(
        standard_model(false, 0.5, 10_000.0),
        ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
        ArtifactMutation::None,
        false,
    );
    let runs = (0..3)
        .map(|_| normalize_once(&fixture).unwrap())
        .collect::<Vec<_>>();
    assert!(
        runs.windows(2)
            .all(|pair| pair[0].execution_context_id() == pair[1].execution_context_id())
    );
    let borrowed = runs.iter().collect::<Vec<_>>();
    let identity = actual_identity_evidence();
    eprintln!(
        "environment_identity={}\ndispatch_identity={}\nenvironment_digest={} \
         dispatch_digest={} execution_context_id={} run_id={}",
        String::from_utf8_lossy(&identity.environment_json),
        String::from_utf8_lossy(&identity.dispatch_json),
        identity.environment,
        identity.dispatch,
        runs[0].execution_context_id(),
        runs[0].run_id()
    );
    match RepeatabilityProbe::measure(&borrowed).unwrap() {
        RepeatabilityAssessment::Stable(evidence) => assert_eq!(evidence.run_count(), 3),
        RepeatabilityAssessment::Nondeterministic(noise) => panic!(
            "stock Candle produced {} exact outputs across {} controlled runs",
            noise.distinct_output_count(),
            noise.run_count()
        ),
    }
}

#[test]
fn every_controlled_identity_field_separates_repeatability_context() {
    let environment = synthetic_environment_identity();
    let baseline = identity_digest(&environment);
    macro_rules! environment_separates {
        ($field:ident, $value:expr) => {{
            let mut changed = environment.clone();
            changed.$field = $value.into();
            assert_ne!(baseline, identity_digest(&changed), stringify!($field));
        }};
    }
    environment_separates!(schema, "changed-schema");
    let mut changed_version = environment.clone();
    changed_version.version += 1;
    assert_ne!(baseline, identity_digest(&changed_version), "version");
    environment_separates!(operating_system, "changed-os");
    environment_separates!(operating_system_version, "changed-os-version");
    environment_separates!(architecture, "changed-architecture");
    environment_separates!(cpu_model, "changed-cpu-model");
    environment_separates!(cpu_features, "changed-cpu");
    environment_separates!(rayon_num_threads, "2");
    environment_separates!(candle_num_threads, "2");
    environment_separates!(inherited_environment, "present");

    let dispatch = synthetic_dispatch_identity();
    let baseline = identity_digest(&dispatch);
    macro_rules! dispatch_separates {
        ($field:ident, $value:expr) => {{
            let mut changed = dispatch.clone();
            changed.$field = $value.into();
            assert_ne!(baseline, identity_digest(&changed), stringify!($field));
        }};
    }
    dispatch_separates!(schema, "changed-schema");
    let mut changed_version = dispatch.clone();
    changed_version.version += 1;
    assert_ne!(baseline, identity_digest(&changed_version), "version");
    dispatch_separates!(candle_versions, "changed-versions");
    dispatch_separates!(candle_source_commit, "changed-commit");
    dispatch_separates!(stock_model_path, "changed-path");
    dispatch_separates!(backend, "changed-backend");
    dispatch_separates!(weight_dtype, "f64");
    dispatch_separates!(kv_dtype, "f64");
    dispatch_separates!(accelerator_features, "metal");
    dispatch_separates!(compiler, "changed-compiler");
    dispatch_separates!(target_triple, "changed-target");
    dispatch_separates!(effective_rustflags, "changed-flags");
    dispatch_separates!(rustc_cfg, "changed-cfg");
    dispatch_separates!(cargo_profile, "changed-profile");
    dispatch_separates!(cargo_features, "changed-features");
    dispatch_separates!(lockfile_digest, "changed-lock");
    dispatch_separates!(feature_graph_digest, "changed-graph");
    dispatch_separates!(adapter_source_digest, "changed-source");
    dispatch_separates!(adapter_binary_digest, "changed-binary");
    dispatch_separates!(artifact_trust, "untrusted");
}

fn standard_model(tied_embeddings: bool, rms_norm_epsilon: f64, rope_theta: f64) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 6,
        rms_norm_epsilon,
        rope_theta,
        tied_embeddings,
    })
    .unwrap()
}

fn fixture(
    model: ModelSpec,
    scenario: ScenarioSpec,
    mutation: ArtifactMutation,
    zero_weights: bool,
) -> TestFixture {
    let root = tempfile::tempdir().unwrap();
    let source = tempfile::tempdir_in(root.path()).unwrap();
    let mut tensors = tensors(&model, zero_weights);
    if matches!(mutation, ArtifactMutation::NonFinite) {
        tensors[0].values[0] = f32::NAN;
    }
    if matches!(mutation, ArtifactMutation::OutputHeadDelta) {
        let output_head = tensors
            .iter_mut()
            .find(|tensor| tensor.name == "lm_head.weight")
            .expect("the causality fixture uses untied embeddings");
        for value in &mut output_head.values {
            *value += 0.5;
        }
    }
    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let source_weights = source.path().join("source-weights.bin");
    fs::write(&safetensors, serialize_safetensors(&tensors, mutation)).unwrap();
    fs::write(&config, canonical_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(&source_weights, source_weight_bytes(&tensors)).unwrap();
    let provenance = format!(
        r#"{{"generator":"a3-candle-01-acceptance","mutation":"{}","version":0}}"#,
        mutation.tag()
    )
    .into_bytes();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(&scenario).unwrap(),
        source_weights,
        provenance,
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    let case = CaseSpec::new(model, scenario).unwrap();
    drop(source);
    TestFixture {
        _root: root,
        bundle,
        case,
    }
}

fn tensors(model: &ModelSpec, zero_weights: bool) -> Vec<TestTensor> {
    model
        .expected_tensors()
        .enumerate()
        .map(|(tensor_index, spec)| {
            let shape = spec
                .shape()
                .iter()
                .map(|&dimension| usize::try_from(dimension).unwrap())
                .collect::<Vec<_>>();
            let length = shape.iter().product();
            let values = (0..length)
                .map(|value_index| {
                    if zero_weights {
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
                .collect();
            TestTensor {
                name: spec.name().to_owned(),
                shape,
                values,
            }
        })
        .collect()
}

fn source_weight_bytes(tensors: &[TestTensor]) -> Vec<u8> {
    tensors
        .iter()
        .flat_map(|tensor| &tensor.values)
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect()
}

fn serialize_safetensors(tensors: &[TestTensor], mutation: ArtifactMutation) -> Vec<u8> {
    #[derive(Serialize)]
    struct Header {
        dtype: &'static str,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }

    let included = match mutation {
        ArtifactMutation::MissingTensor => &tensors[..tensors.len() - 1],
        _ => tensors,
    };
    let mut offset = 0_usize;
    let mut headers = Vec::new();
    let mut data = Vec::new();
    for (index, tensor) in included.iter().enumerate() {
        let start = offset;
        let wrong_dtype = index == 0 && matches!(mutation, ArtifactMutation::WrongDtype);
        for (value_index, value) in tensor.values.iter().enumerate() {
            let value = if index == 0
                && value_index == 0
                && matches!(mutation, ArtifactMutation::SourceBitsDiffer)
            {
                *value + 0.25
            } else {
                *value
            };
            if wrong_dtype {
                data.extend_from_slice(&f64::from(value).to_bits().to_le_bytes());
                offset += 8;
            } else {
                data.extend_from_slice(&value.to_bits().to_le_bytes());
                offset += 4;
            }
        }
        let mut shape = tensor.shape.clone();
        if index == 0 && matches!(mutation, ArtifactMutation::WrongShape) {
            shape.reverse();
        }
        headers.push((
            tensor.name.as_str(),
            Header {
                dtype: if wrong_dtype { "F64" } else { "F32" },
                shape,
                data_offsets: [start, offset],
            },
        ));
    }
    if matches!(mutation, ArtifactMutation::Malformed) {
        return b"not-a-safetensors-file".to_vec();
    }
    let header = if matches!(mutation, ArtifactMutation::DuplicateName) {
        let entries = headers
            .iter()
            .map(|(name, value)| {
                format!(
                    "{}:{}",
                    serde_json::to_string(name).unwrap(),
                    serde_json::to_string(value).unwrap()
                )
            })
            .collect::<Vec<_>>();
        format!("{{{},{}}}", entries.join(","), entries[0]).into_bytes()
    } else {
        serde_json::to_vec(&headers.into_iter().collect::<BTreeMap<_, _>>()).unwrap()
    };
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

fn adapter_program() -> AdapterProgram {
    adapter_program_with_thread_count(NonZeroUsize::new(THREAD_COUNT))
}

fn adapter_program_with_thread_count(count: Option<NonZeroUsize>) -> AdapterProgram {
    let program = AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_inferspec-candle-adapter")),
        std::iter::empty::<&str>(),
    )
    .unwrap();
    match count {
        Some(count) => program.with_cpu_thread_count(count),
        None => program,
    }
}

fn runner() -> Runner {
    Runner::new(
        RunnerLimits::new(
            Duration::from_secs(10),
            128 * 1024,
            32 * 1024,
            32 * 1024,
            4 * 1024 * 1024,
            8 * 1024 * 1024,
        )
        .unwrap(),
    )
}

fn run(fixture: &TestFixture) -> Result<inferspec_runner::RunSuccess, RunFailure> {
    runner().execute(&adapter_program(), &fixture.bundle)
}

fn normalize_once(fixture: &TestFixture) -> Result<NormalizedRun, Box<dyn std::error::Error>> {
    let transport = run(fixture)?;
    let profile = ComparisonProfile::load_committed()?;
    let identity = actual_identity_evidence();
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
    reason = "the assertion deliberately proves every canonical f64 came from one finite f32"
)]
fn assert_final_logits_only(run: &NormalizedRun, position: u32, vocab_size: usize) {
    assert_eq!(run.adapter_id(), ADAPTER_ID);
    assert_eq!(run.evaluator_id(), EVALUATOR_ID);
    assert_eq!(run.observations().len(), 1);
    let observation = run.observations().next().unwrap();
    assert_eq!(
        observation.logical_point().family(),
        ObservationFamily::FinalLogits
    );
    assert_eq!(observation.position_range().start(), position);
    assert_eq!(
        observation.canonical_shape(),
        &[u32::try_from(vocab_size).unwrap()]
    );
    assert_eq!(observation.values().len(), vocab_size);
    assert!(observation.values().iter().all(|value| value.is_finite()));
    assert!(observation.values().iter().all(|value| {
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
