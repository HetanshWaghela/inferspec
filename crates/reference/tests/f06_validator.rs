//! Acceptance bridge between the Rust reference goldens and the independent v0 validator.

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use inferspec_reference::{EVALUATOR_ID, ReferenceModel, SourceWeights};
use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde_json::{Value, json};

fn workspace_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn projected_model() -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 5,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 5,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap()
}

fn exact_model() -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 3,
        context_length: 5,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 1,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 1.0,
        rope_theta: 1.0,
        tied_embeddings: false,
    })
    .unwrap()
}

fn zero_weights(model: &ModelSpec) -> BTreeMap<String, Vec<f32>> {
    model
        .expected_tensors()
        .map(|tensor| {
            let length = tensor
                .shape()
                .iter()
                .map(|&dimension| dimension as usize)
                .product();
            let mut values = vec![0.0; length];
            if tensor.name().ends_with("layernorm.weight") || tensor.name() == "model.norm.weight" {
                values.fill(1.0);
            }
            (tensor.name().to_owned(), values)
        })
        .collect()
}

fn projected_weights(model: &ModelSpec) -> BTreeMap<String, Vec<f32>> {
    let mut weights = zero_weights(model);
    weights.insert(
        "model.embed_tokens.weight".into(),
        vec![
            1.0, 0.5, -0.25, 0.75, -0.5, 1.0, 0.25, -0.75, 0.25, -0.5, 1.0, 0.125,
        ],
    );
    weights.insert(
        "model.layers.0.input_layernorm.weight".into(),
        vec![1.0, 0.75, 1.25, 0.5],
    );
    weights.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        vec![
            0.5, -0.25, 0.75, 0.125, 0.25, 0.5, -0.125, 0.375, -0.5, 0.25, 0.5, 0.75, 0.125,
            -0.375, 0.25, 0.5,
        ],
    );
    weights.insert(
        "model.layers.0.self_attn.k_proj.weight".into(),
        vec![0.75, -0.25, 0.5, 0.125, -0.5, 0.375, 0.25, 0.625],
    );
    weights.insert(
        "model.layers.0.self_attn.v_proj.weight".into(),
        vec![0.25, 0.5, -0.375, 0.75, -0.625, 0.125, 0.5, 0.25],
    );
    weights.insert(
        "model.layers.0.self_attn.o_proj.weight".into(),
        vec![
            0.5, 0.25, -0.125, 0.75, -0.25, 0.625, 0.5, 0.125, 0.375, -0.5, 0.25, 0.625, 0.125,
            0.375, -0.75, 0.5,
        ],
    );
    weights.insert(
        "model.layers.0.post_attention_layernorm.weight".into(),
        vec![0.875, 1.125, 0.625, 1.25],
    );
    weights.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        vec![
            0.5, -0.25, 0.125, 0.75, -0.375, 0.625, 0.5, 0.125, 0.25, 0.5, -0.75, 0.375, 0.625,
            0.125, 0.25, -0.5, -0.125, 0.75, 0.375, 0.5,
        ],
    );
    weights.insert(
        "model.layers.0.mlp.up_proj.weight".into(),
        vec![
            0.25, 0.5, -0.375, 0.625, 0.75, -0.125, 0.25, 0.5, -0.5, 0.375, 0.625, 0.125, 0.125,
            -0.625, 0.5, 0.75, 0.375, 0.25, -0.5, 0.625,
        ],
    );
    weights.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        vec![
            0.5, -0.25, 0.125, 0.375, 0.625, -0.125, 0.75, 0.25, -0.5, 0.375, 0.625, 0.125, -0.375,
            0.5, 0.25, 0.25, -0.5, 0.625, 0.125, 0.75,
        ],
    );
    weights.insert("model.norm.weight".into(), vec![1.0, 0.75, 1.25, 0.625]);
    weights.insert(
        "lm_head.weight".into(),
        vec![
            0.5, -0.25, 0.75, 0.125, -0.375, 0.625, 0.25, 0.5, 0.25, 0.5, -0.625, 0.75,
        ],
    );
    weights
}

fn source_bytes(model: &ModelSpec, weights: &BTreeMap<String, Vec<f32>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for tensor in model.expected_tensors() {
        for value in &weights[tensor.name()] {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    bytes
}

fn golden_case(
    case_id: &str,
    relation: &str,
    reason: &str,
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    weights: &BTreeMap<String, Vec<f32>>,
) -> Vec<u8> {
    let reference = ReferenceModel::new(
        model.clone(),
        SourceWeights::from_bytes(model, &source_bytes(model, weights)).unwrap(),
    )
    .unwrap();
    let run = reference.evaluate(scenario).unwrap();
    let tensors = model
        .expected_tensors()
        .map(|tensor| {
            json!({
                "f32_bits": weights[tensor.name()]
                    .iter()
                    .map(|value| format!("{:08x}", value.to_bits()))
                    .collect::<Vec<_>>(),
                "name": tensor.name(),
                "shape": tensor.shape(),
            })
        })
        .collect::<Vec<_>>();
    let observations = run
        .observations()
        .iter()
        .map(|observation| {
            json!({
                "f64_bits": observation.values()
                    .iter()
                    .map(|value| format!("{:016x}", value.to_bits()))
                    .collect::<Vec<_>>(),
                "logical_point": observation.logical_point(),
                "position": observation.position(),
                "shape": observation.shape(),
            })
        })
        .collect::<Vec<_>>();
    let scenario_value = if let Some(max_new_tokens) = scenario.max_new_tokens() {
        json!({
            "kind": "decode",
            "max_new_tokens": max_new_tokens.get(),
            "tokens": scenario.tokens(),
        })
    } else {
        json!({"kind": "prefill", "tokens": scenario.tokens()})
    };
    let document = json!({
        "case_id": case_id,
        "format_version": 0,
        "model": {
            "context_length": model.context_length(),
            "hidden_size": model.hidden_size(),
            "intermediate_size": model.intermediate_size(),
            "kv_head_count": model.kv_head_count(),
            "layer_count": model.layer_count(),
            "query_head_count": model.query_head_count(),
            "rms_norm_epsilon_f64_bits": format!("{:016x}", model.rms_norm_epsilon().to_bits()),
            "rope_theta_f64_bits": format!("{:016x}", model.rope_theta().to_bits()),
            "tied_embeddings": model.tied_embeddings(),
            "vocab_size": model.vocab_size(),
        },
        "profile": "inferspec.v0.dense-llama-gqa",
        "reference": {
            "committed_positions": run.committed_positions(),
            "observations": observations,
            "state_digest": run.state_digest(),
            "token_ids": run.token_ids(),
        },
        "scenario": scenario_value,
        "validation_relation": {
            "evaluator_id": EVALUATOR_ID,
            "kind": relation,
            "reason": reason,
        },
        "weights": tensors,
    });
    let mut encoded = serde_json::to_vec_pretty(&document).unwrap();
    encoded.push(b'\n');
    encoded
}

fn cases() -> [(PathBuf, Vec<u8>); 2] {
    let exact_model = exact_model();
    let projected_model = projected_model();
    [
        (
            workspace_path("fixtures/golden/v0/exact-zero.json"),
            golden_case(
                "v0-exact-zero",
                "exact_f64",
                "zero data-path tensors, unit norm weights, epsilon=1, position-zero identity RoPE, sqrt(1)=1, exp(0)=1, and single-key softmax keep every primitive exact",
                &exact_model,
                &ScenarioSpec::prefill(vec![0]).unwrap(),
                &zero_weights(&exact_model),
            ),
        ),
        (
            workspace_path("fixtures/golden/v0/projected-nontrivial.json"),
            golden_case(
                "v0-projected-nontrivial",
                "projected_f32",
                "nonzero-angle RoPE, softmax, RMSNorm, and SwiGLU use nontrivial transcendentals",
                &projected_model,
                &ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap(),
                &projected_weights(&projected_model),
            ),
        ),
    ]
}

fn python_interpreter() -> &'static str {
    static PYTHON: OnceLock<String> = OnceLock::new();
    PYTHON.get_or_init(|| {
        let candidates = std::env::var("INFERSPEC_PYTHON").map_or_else(
            |_| vec!["python3".into(), "python".into()],
            |configured| vec![configured],
        );
        for candidate in candidates {
            if let Ok(output) = Command::new(&candidate)
                .args([
                    "-c",
                    "import sys; raise SystemExit(sys.version_info < (3, 9))",
                ])
                .output()
                && output.status.success()
            {
                return candidate;
            }
        }
        panic!("Python 3.9+ is required; set INFERSPEC_PYTHON to its executable")
    })
}

fn validator_output(case: &Path, fault: Option<&str>) -> Output {
    let validator = workspace_path("validators/v0/validator.py");
    let mut command = Command::new(python_interpreter());
    command
        .args(["-I", "-B"])
        .arg(validator)
        .arg("validate")
        .arg(case);
    if let Some(fault) = fault {
        command.args(["--fault", fault]);
    }
    command.output().unwrap()
}

#[test]
fn validator_projection_and_metadata_unit_tests_pass() {
    let tests = workspace_path("validators/v0/test_validator.py");
    let output = Command::new(python_interpreter())
        .args(["-I", "-B"])
        .arg(tests)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "Python validator unit tests failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn generated_goldens_match_current_rust_reference() {
    for (path, expected) in cases() {
        if std::env::var_os("INFERSPEC_REGENERATE_F06_GOLDENS").is_some() {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, &expected).unwrap();
        }
        let actual = fs::read(&path).unwrap_or_else(|error| {
            panic!(
                "{} is absent or unreadable ({error}); regenerate with INFERSPEC_REGENERATE_F06_GOLDENS=1",
                path.display()
            )
        });
        assert_eq!(actual, expected, "{} is stale", path.display());
    }
}

#[test]
fn independent_validator_agrees_and_rejects_required_faults() {
    for (case, _) in cases() {
        let agreement = validator_output(&case, None);
        assert!(
            agreement.status.success(),
            "validator rejected {}:\nstdout: {}\nstderr: {}",
            case.display(),
            String::from_utf8_lossy(&agreement.stdout),
            String::from_utf8_lossy(&agreement.stderr),
        );
    }

    let projected = workspace_path("fixtures/golden/v0/projected-nontrivial.json");
    for fault in [
        "rope-position",
        "mask",
        "transpose",
        "kv-position",
        "omission",
    ] {
        let broken = validator_output(&projected, Some(fault));
        assert!(!broken.status.success(), "fault {fault} escaped validation");
        let report: Value = serde_json::from_slice(&broken.stdout).unwrap();
        assert_eq!(report["status"], "mismatch");
        assert_eq!(report["relation"], "projected_f32");
        assert!(report["mismatch_count"].as_u64().unwrap() > 0);
        assert!(
            report["mismatches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|mismatch| {
                    mismatch["kind"] == "floating_relation"
                        && mismatch["relation"] == "projected_f32"
                })
        );
    }
}
