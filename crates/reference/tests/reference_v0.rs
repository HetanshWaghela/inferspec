//! Bundle-level acceptance cases for the v0 mathematical reference.

use std::fs;
use std::num::NonZeroU32;

use inferspec_fixture::{FixtureBundle, FixtureSources, FixtureStore};
use inferspec_reference::ReferenceModel;
use inferspec_schema::canonical_json;
use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec};
use serde::Serialize;
use tempfile::TempDir;

#[derive(Clone)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

struct PublishedFixture {
    _source: TempDir,
    _store: TempDir,
    bundle: FixtureBundle,
}

fn model(tied_embeddings: bool) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 4,
        layer_count: 1,
        hidden_size: 2,
        query_head_count: 1,
        kv_head_count: 1,
        intermediate_size: 2,
        rms_norm_epsilon: 1.0,
        rope_theta: 2.0,
        tied_embeddings,
    })
    .unwrap()
}

fn exact_model(tied_embeddings: bool) -> ModelSpec {
    ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 1,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 1.0,
        rope_theta: 2.0,
        tied_embeddings,
    })
    .unwrap()
}

fn tensors(model: &ModelSpec, nontrivial: bool) -> Vec<Tensor> {
    model
        .expected_tensors()
        .map(|spec| {
            let shape: Vec<usize> = spec
                .shape()
                .iter()
                .map(|dimension| usize::try_from(*dimension).unwrap())
                .collect();
            let length = shape.iter().product();
            let values = match spec.name() {
                "model.embed_tokens.weight" if nontrivial => vec![1.0, 0.0, 0.0, 1.0],
                "model.layers.0.input_layernorm.weight"
                | "model.layers.0.post_attention_layernorm.weight"
                | "model.norm.weight" => vec![1.0; length],
                "model.layers.0.self_attn.q_proj.weight"
                | "model.layers.0.self_attn.k_proj.weight"
                | "model.layers.0.self_attn.v_proj.weight"
                | "model.layers.0.self_attn.o_proj.weight"
                | "lm_head.weight"
                    if nontrivial =>
                {
                    vec![1.0, 0.0, 0.0, 1.0]
                }
                _ => vec![0.0; length],
            };
            Tensor {
                name: spec.name().to_owned(),
                shape,
                values,
            }
        })
        .collect()
}

fn serialize_safetensors(tensors: &[Tensor]) -> Vec<u8> {
    serialize_safetensors_inner(tensors, false, None)
}

fn serialize_safetensors_inner(
    tensors: &[Tensor],
    duplicate_first: bool,
    first_dtype: Option<&'static str>,
) -> Vec<u8> {
    #[derive(Serialize)]
    struct Header {
        dtype: &'static str,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }

    let mut offset = 0_usize;
    let mut headers = Vec::new();
    let mut data = Vec::new();
    for (tensor_index, tensor) in tensors.iter().enumerate() {
        let start = offset;
        for value in &tensor.values {
            data.extend_from_slice(&value.to_bits().to_le_bytes());
            offset += 4;
        }
        headers.push((
            tensor.name.clone(),
            Header {
                dtype: if tensor_index == 0 {
                    first_dtype.unwrap_or("F32")
                } else {
                    "F32"
                },
                shape: tensor.shape.clone(),
                data_offsets: [start, offset],
            },
        ));
    }
    let mut header = vec![b'{'];
    for (index, (name, value)) in headers.iter().enumerate() {
        if index != 0 {
            header.push(b',');
        }
        header.extend_from_slice(&serde_json::to_vec(name).unwrap());
        header.push(b':');
        header.extend_from_slice(&serde_json::to_vec(value).unwrap());
    }
    if duplicate_first {
        let (name, value) = headers.first().unwrap();
        header.push(b',');
        header.extend_from_slice(&serde_json::to_vec(name).unwrap());
        header.push(b':');
        header.extend_from_slice(&serde_json::to_vec(value).unwrap());
    }
    header.push(b'}');
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut bytes = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&data);
    bytes
}

fn publish(model: &ModelSpec, scenario: &ScenarioSpec, tensors: &[Tensor]) -> PublishedFixture {
    publish_case(
        model,
        scenario,
        tensors,
        tensors,
        "exact_f64",
        "zero and identity operator chain",
    )
}

fn publish_projected(
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    tensors: &[Tensor],
) -> PublishedFixture {
    publish_case(
        model,
        scenario,
        tensors,
        tensors,
        "projected_f32",
        "nonzero-angle RoPE and nontrivial transcendental chain",
    )
}

fn publish_distinct(
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    source_tensors: &[Tensor],
    safetensors_tensors: &[Tensor],
) -> PublishedFixture {
    publish_case(
        model,
        scenario,
        source_tensors,
        safetensors_tensors,
        "exact_f64",
        "weight-artifact structural validation",
    )
}

fn publish_case(
    model: &ModelSpec,
    scenario: &ScenarioSpec,
    source_tensors: &[Tensor],
    safetensors_tensors: &[Tensor],
    relation: &str,
    reason: &str,
) -> PublishedFixture {
    let source = tempfile::tempdir().unwrap();
    let store = tempfile::tempdir().unwrap();
    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let source_weights = source.path().join("source-weights.bin");

    fs::write(&safetensors, serialize_safetensors(safetensors_tensors)).unwrap();
    fs::write(&config, canonical_json::to_vec(model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(
        &source_weights,
        source_tensors
            .iter()
            .flat_map(|tensor| tensor.values.iter())
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(scenario).unwrap(),
        source_weights,
        format!(
            "{{\"evaluator_id\":\"{}\",\"generator\":\"f05-acceptance\",\"validation_relation\":{{\"kind\":\"{relation}\",\"reason\":\"{reason}\"}},\"version\":0}}",
            inferspec_reference::EVALUATOR_ID
        )
        .into_bytes(),
    );
    let handle = FixtureStore::new(store.path())
        .unwrap()
        .publish(&sources)
        .unwrap();
    let bundle = FixtureBundle::open(handle.path()).unwrap();
    PublishedFixture {
        _source: source,
        _store: store,
        bundle,
    }
}

fn point<'a>(
    run: &'a inferspec_reference::ReferenceRun,
    logical_point: &str,
    position: u32,
) -> &'a inferspec_reference::ReferenceObservation {
    run.observations()
        .iter()
        .find(|observation| {
            observation.logical_point() == logical_point && observation.position() == position
        })
        .unwrap_or_else(|| panic!("missing {logical_point} at position {position}"))
}

fn observation_snapshot_digest(run: &inferspec_reference::ReferenceRun) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"inferspec.f05-observation-snapshot.v0\0");
    for observation in run.observations() {
        let name = observation.logical_point().as_bytes();
        hasher.update(&u32::try_from(name.len()).unwrap().to_le_bytes());
        hasher.update(name);
        hasher.update(&observation.position().to_le_bytes());
        hasher.update(
            &u32::try_from(observation.shape().len())
                .unwrap()
                .to_le_bytes(),
        );
        for dimension in observation.shape() {
            hasher.update(&dimension.to_le_bytes());
        }
        hasher.update(
            &u32::try_from(observation.values().len())
                .unwrap()
                .to_le_bytes(),
        );
        for value in observation.values() {
            hasher.update(&value.to_bits().to_le_bytes());
        }
    }
    hasher.finalize().to_hex().to_string()
}

#[test]
fn exact_zero_identity_full_forward_is_hand_checkable() {
    let spec = exact_model(false);
    let scenario = ScenarioSpec::prefill(vec![1]).unwrap();
    let fixture = publish(&spec, &scenario, &tensors(&spec, false));
    let reference = ReferenceModel::load(&fixture.bundle).unwrap();
    let run = reference.execute(&scenario).unwrap();

    assert_eq!(run.token_ids(), [1]);
    assert_eq!(run.committed_positions(), 1);
    for name in [
        "embedding_out",
        "block[0].attn_out",
        "block[0].mlp_out",
        "block[0].resid_out",
        "final_norm_out",
        "logits",
        "filtered_logits",
    ] {
        assert!(
            point(&run, name, 0)
                .values()
                .iter()
                .all(|value| value.to_bits() == 0)
        );
    }
    assert_eq!(
        run.state_digest(),
        "b8adb249c6b2777b53c390b5ba0cea7c70ea72855b569f843e993e4cbf3c9269"
    );
    assert!(
        run.state_digest()
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );

    let observed = run
        .observations()
        .iter()
        .map(inferspec_reference::Observation::logical_point)
        .collect::<Vec<_>>();
    assert_eq!(
        observed,
        [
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
        ]
    );
    for observation in run.observations() {
        let expected_shape: &[u32] = match observation.logical_point() {
            "block[0].q_post_rope" | "block[0].k_post_rope" | "block[0].v" => &[1, 4],
            "block[0].attention_scores" | "block[0].attention_probabilities" => &[1, 1],
            "logits" | "filtered_logits" => &[2],
            _ => &[4],
        };
        assert_eq!(observation.position(), 0);
        assert_eq!(observation.shape(), expected_shape);
        if observation.logical_point() == "block[0].attention_probabilities" {
            assert_eq!(observation.values(), &[1.0]);
        } else {
            assert!(
                observation
                    .values()
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
        }
    }
}

#[test]
fn decode_commits_only_consumed_tokens_and_exact_ties_choose_lowest_id() {
    let spec = exact_model(false);
    let scenario = ScenarioSpec::decode(vec![1], NonZeroU32::new(2).unwrap()).unwrap();
    let fixture = publish(&spec, &scenario, &tensors(&spec, false));
    let reference = ReferenceModel::load(&fixture.bundle).unwrap();
    let run = reference.execute(&scenario).unwrap();

    assert_eq!(run.token_ids(), [1, 0, 0]);
    assert_eq!(run.committed_positions(), 2);
    assert_eq!(point(&run, "logits", 1).values(), [0.0, 0.0]);
    assert_eq!(
        point(&run, "filtered_logits", 1).values(),
        point(&run, "logits", 1).values()
    );
}

#[test]
fn nontrivial_operator_chain_has_pinned_binary64_goldens() {
    let spec = model(false);
    let scenario = ScenarioSpec::prefill(vec![0, 1]).unwrap();
    let fixture = publish_projected(&spec, &scenario, &tensors(&spec, true));
    let reference = ReferenceModel::load(&fixture.bundle).unwrap();
    let run = reference.execute(&scenario).unwrap();

    assert_eq!(
        run.state_digest(),
        "8d10096412226777482217017bafce8e2de2df00db89b925845840940a5d8a81"
    );
    assert_eq!(
        observation_snapshot_digest(&run),
        "30984ee219b32adb08aec29eb7b6022f4ded502101d1804fec85aa7765fe2c0b"
    );

    assert_eq!(
        point(&run, "block[0].q_post_rope", 1)
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0xbfe5_fc61_70ca_b68b, 0x3fdc_3be2_1eb3_0e17]
    );
    assert_eq!(
        point(&run, "logits", 1)
            .values()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [0x3fc4_82a9_4a68_193f, 0x3ff0_ba72_f094_e4e3]
    );
}

#[test]
fn source_weights_and_safetensors_must_match_exactly() {
    let spec = exact_model(false);
    let scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let mut source_tensors = tensors(&spec, false);
    let fixture = publish(&spec, &scenario, &source_tensors);
    assert!(ReferenceModel::load(&fixture.bundle).is_ok());

    source_tensors[0].values[0] = f32::NAN;
    let non_finite = publish(&spec, &scenario, &source_tensors);
    assert!(ReferenceModel::load(&non_finite.bundle).is_err());

    let canonical = tensors(&spec, false);

    let mut different_bits = canonical.clone();
    different_bits[0].values[0] = 1.0;
    let mismatch = publish_distinct(&spec, &scenario, &canonical, &different_bits);
    assert!(ReferenceModel::load(&mismatch.bundle).is_err());

    let missing = publish_distinct(&spec, &scenario, &canonical, &canonical[1..]);
    assert!(ReferenceModel::load(&missing.bundle).is_err());

    let mut extra_tensors = canonical.clone();
    extra_tensors.push(Tensor {
        name: "unexpected.weight".to_owned(),
        shape: vec![1],
        values: vec![0.0],
    });
    let extra = publish_distinct(&spec, &scenario, &canonical, &extra_tensors);
    assert!(ReferenceModel::load(&extra.bundle).is_err());

    let mut wrong_shape = canonical.clone();
    wrong_shape[0].shape = vec![1, 4];
    let shape = publish_distinct(&spec, &scenario, &canonical, &wrong_shape);
    assert!(ReferenceModel::load(&shape.bundle).is_err());

    let duplicate = publish(&spec, &scenario, &canonical);
    fs::write(
        duplicate.bundle.path().join("model.safetensors"),
        serialize_safetensors_inner(&canonical, true, None),
    )
    .unwrap();
    assert!(ReferenceModel::load(&duplicate.bundle).is_err());

    let wrong_dtype = publish(&spec, &scenario, &canonical);
    fs::write(
        wrong_dtype.bundle.path().join("model.safetensors"),
        serialize_safetensors_inner(&canonical, false, Some("I32")),
    )
    .unwrap();
    assert!(ReferenceModel::load(&wrong_dtype.bundle).is_err());
}

#[test]
fn incremental_decode_matches_the_same_evaluated_full_prefix() {
    let spec = model(false);
    let fixture_tensors = tensors(&spec, true);
    let decode_scenario = ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap();
    let decode_fixture = publish_projected(&spec, &decode_scenario, &fixture_tensors);
    let reference = ReferenceModel::load(&decode_fixture.bundle).unwrap();
    let decode = reference.execute(&decode_scenario).unwrap();

    let evaluated_prefix = ScenarioSpec::prefill(decode.token_ids()[..2].to_vec()).unwrap();
    let prefill = reference.execute(&evaluated_prefix).unwrap();

    assert_eq!(decode.committed_positions(), prefill.committed_positions());
    assert_eq!(decode.observations(), prefill.observations());
    assert_eq!(decode.state_digest(), prefill.state_digest());
}

#[test]
fn earlier_causal_observations_do_not_depend_on_future_tokens() {
    let spec = model(false);
    let fixture_tensors = tensors(&spec, true);
    let single_scenario = ScenarioSpec::prefill(vec![0]).unwrap();
    let fixture = publish_projected(&spec, &single_scenario, &fixture_tensors);
    let reference = ReferenceModel::load(&fixture.bundle).unwrap();
    let single = reference.execute(&single_scenario).unwrap();
    let longer = reference
        .execute(&ScenarioSpec::prefill(vec![0, 1]).unwrap())
        .unwrap();

    let first_position = longer
        .observations()
        .iter()
        .filter(|observation| observation.position() == 0)
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(single.observations(), first_position);
}
