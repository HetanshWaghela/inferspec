//! Public observation ABI acceptance coverage for F-09.

#![cfg(feature = "f09-test")]

use std::env;
use std::fs;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::Duration;

use inferspec_fixture::{FixtureSources, FixtureStore};
use inferspec_normalize::{
    NormalizeError, Normalizer, ObservationAvailability, ObservationCoverage, ObservationFamily,
    StateDigestAvailability,
};
use inferspec_runner::{AdapterProgram, Runner, RunnerLimits};
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, DenseLlamaGqaV0Input, ModelSpec, ProfileId, ScenarioSpec};

#[test]
fn real_reference_run_normalizes_deterministically_without_transport_bytes() {
    let (root, fixture, fixture_id, model, scenario) = build_reference_fixture();
    let adapter = AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_f09-reference-adapter")),
        std::iter::empty::<&str>(),
    )
    .unwrap();
    let runner = Runner::new(
        RunnerLimits::new(
            Duration::from_secs(4),
            128 * 1024,
            32 * 1024,
            32 * 1024,
            4 * 1024 * 1024,
            4 * 1024 * 1024,
        )
        .unwrap(),
    );
    let bundle = inferspec_fixture::FixtureBundle::open(&fixture).unwrap();
    assert_eq!(bundle.id(), fixture_id);
    let case = inferspec_schema::CaseSpec::new(model, scenario).unwrap();
    let normalizer = Normalizer::new(
        &bundle,
        &case,
        ProfileId::from_canonical_bytes(br#"{"profile":"v0"}"#).unwrap(),
        BlobDigest::digest(b"test-environment"),
        BlobDigest::digest(b"scalar-dispatch"),
    )
    .unwrap();

    let first_transport = runner.execute(&adapter, &bundle).unwrap();
    let second_transport = runner.execute(&adapter, &bundle).unwrap();
    let first = normalizer.normalize(&first_transport).unwrap();
    let second = normalizer.normalize(&second_transport).unwrap();

    assert_eq!(first.run_id(), second.run_id());
    assert_eq!(first.execution_context_id(), second.execution_context_id());
    assert_eq!(first.token_ids(), second.token_ids());
    assert_eq!(first.state_digest(), second.state_digest());
    assert_eq!(
        first.observations().collect::<Vec<_>>(),
        second.observations().collect::<Vec<_>>()
    );
    assert_eq!(first.observations().count(), 36);
    for family in ObservationFamily::ALL {
        assert!(matches!(
            first.availability(family),
            ObservationAvailability::Available(_)
        ));
    }

    let debug = format!("{first:?}");
    assert!(!debug.contains("blobs/"));
    assert!(!debug.contains("path"));
    drop(root);
}

#[test]
fn partial_capability_normalizes_final_logits_and_reports_hidden_state_unavailable() {
    let (root, fixture, fixture_id, model, scenario) = build_reference_fixture();
    let adapter = AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_f09-reference-adapter")),
        ["partial"],
    )
    .unwrap();
    let limits = RunnerLimits::new(
        Duration::from_secs(4),
        128 * 1024,
        32 * 1024,
        32 * 1024,
        4 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    let bundle = inferspec_fixture::FixtureBundle::open(&fixture).unwrap();
    let transport = Runner::new(limits).execute(&adapter, &bundle).unwrap();
    assert_eq!(bundle.id(), fixture_id);
    let case = inferspec_schema::CaseSpec::new(model, scenario).unwrap();
    let normalizer = Normalizer::new(
        &bundle,
        &case,
        ProfileId::from_canonical_bytes(br#"{"profile":"v0"}"#).unwrap(),
        BlobDigest::digest(b"test-environment"),
        BlobDigest::digest(b"partial-dispatch"),
    )
    .unwrap();
    let result = normalizer.normalize(&transport).unwrap();
    let observations = result.observations().collect::<Vec<_>>();
    assert_eq!(observations.len(), 1);
    assert_eq!(
        observations[0].logical_point().family(),
        ObservationFamily::FinalLogits
    );
    assert_eq!(observations[0].position_range().start(), 1);
    let ObservationAvailability::Available(view) =
        result.availability(ObservationFamily::FinalLogits)
    else {
        panic!("final logits must be available");
    };
    assert_eq!(
        view.position_coverage(),
        ObservationCoverage::FinalEvaluatedPosition
    );
    assert!(matches!(
        result.availability(ObservationFamily::MlpOutput),
        ObservationAvailability::Unavailable
    ));
    assert_eq!(result.state_digest(), StateDigestAvailability::Unavailable);
    drop(root);
}

#[test]
fn oracle_manifest_cannot_depend_on_transport_or_runner_crates() {
    let manifest = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../oracles/Cargo.toml"
    ))
    .unwrap();
    assert!(!manifest.contains("inferspec-protocol"));
    assert!(!manifest.contains("inferspec-runner"));

    let source = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs")).unwrap();
    for forbidden_export in [
        "impl From<ObservablePoint> for ObservationFamily",
        "impl From<PositionCoverage> for ObservationCoverage",
        "impl From<ContainmentMechanism> for ExecutionContainment",
    ] {
        assert!(!source.contains(forbidden_export));
    }
}

#[test]
fn normalizer_rejects_case_and_runner_fixture_cross_wiring() {
    let (root_a, fixture_a, _, model, scenario) = build_reference_fixture_with_tag("fixture-a");
    let (root_b, fixture_b, _, _, _) = build_reference_fixture_with_tag("fixture-b");
    let bundle_a = inferspec_fixture::FixtureBundle::open(&fixture_a).unwrap();
    let bundle_b = inferspec_fixture::FixtureBundle::open(&fixture_b).unwrap();
    let case = inferspec_schema::CaseSpec::new(model.clone(), scenario).unwrap();
    let profile = ProfileId::from_canonical_bytes(br#"{"profile":"v0"}"#).unwrap();

    let mismatched_case =
        inferspec_schema::CaseSpec::new(model, ScenarioSpec::prefill(vec![0]).unwrap()).unwrap();
    assert_eq!(
        Normalizer::new(
            &bundle_a,
            &mismatched_case,
            profile,
            BlobDigest::digest(b"environment"),
            BlobDigest::digest(b"dispatch"),
        )
        .unwrap_err(),
        NormalizeError::Fixture
    );

    let normalizer = Normalizer::new(
        &bundle_a,
        &case,
        profile,
        BlobDigest::digest(b"environment"),
        BlobDigest::digest(b"dispatch"),
    )
    .unwrap();
    let adapter = AdapterProgram::new(
        PathBuf::from(env!("CARGO_BIN_EXE_f09-reference-adapter")),
        ["partial"],
    )
    .unwrap();
    let limits = RunnerLimits::new(
        Duration::from_secs(4),
        128 * 1024,
        32 * 1024,
        32 * 1024,
        4 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    let mismatched_run = Runner::new(limits).execute(&adapter, &bundle_b).unwrap();
    assert_eq!(
        normalizer.normalize(&mismatched_run),
        Err(NormalizeError::Fixture)
    );
    drop((root_a, root_b));
}

fn build_reference_fixture() -> (
    tempfile::TempDir,
    PathBuf,
    inferspec_schema::FixtureId,
    ModelSpec,
    ScenarioSpec,
) {
    build_reference_fixture_with_tag("f09-normalizer-test")
}

fn build_reference_fixture_with_tag(
    tag: &str,
) -> (
    tempfile::TempDir,
    PathBuf,
    inferspec_schema::FixtureId,
    ModelSpec,
    ScenarioSpec,
) {
    let root = tempfile::tempdir().unwrap();
    let source = tempfile::tempdir_in(root.path()).unwrap();
    let model = ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
        vocab_size: 2,
        context_length: 4,
        layer_count: 1,
        hidden_size: 4,
        query_head_count: 2,
        kv_head_count: 1,
        intermediate_size: 4,
        rms_norm_epsilon: 0.5,
        rope_theta: 10_000.0,
        tied_embeddings: false,
    })
    .unwrap();
    let scenario = ScenarioSpec::decode(vec![0], NonZeroU32::new(2).unwrap()).unwrap();
    let tensors = fixture_tensors(&model);
    let safetensors = source.path().join("model.safetensors");
    let config = source.path().join("config.json");
    let tokenizer = source.path().join("tokenizer.json");
    let weights = source.path().join("source-weights.bin");
    fs::write(&safetensors, serialize_safetensors(&tensors)).unwrap();
    fs::write(&config, canonical_json::to_vec(&model).unwrap()).unwrap();
    fs::write(&tokenizer, br#"{"kind":"byte-bpe","version":0}"#).unwrap();
    fs::write(
        &weights,
        tensors
            .iter()
            .flat_map(|(_, _, values)| values)
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let sources = FixtureSources::new(
        safetensors,
        config,
        tokenizer,
        canonical_json::to_vec(&scenario).unwrap(),
        weights,
        format!(r#"{{"generator":"{tag}","version":0}}"#).into_bytes(),
    );
    let store = FixtureStore::new(root.path().join("fixtures")).unwrap();
    let handle = store.publish(&sources).unwrap();
    (
        root,
        handle.path().to_path_buf(),
        handle.id(),
        model,
        scenario,
    )
}

type TestTensor = (String, Vec<usize>, Vec<f32>);

fn fixture_tensors(model: &ModelSpec) -> Vec<TestTensor> {
    model
        .expected_tensors()
        .enumerate()
        .map(|(tensor_index, spec)| {
            let shape = spec
                .shape()
                .iter()
                .map(|&dimension| usize::try_from(dimension).unwrap())
                .collect::<Vec<_>>();
            let values = (0..shape.iter().product())
                .map(|value_index| {
                    if spec.name().contains("layernorm") || spec.name() == "model.norm.weight" {
                        1.0
                    } else {
                        let ordinal = tensor_index * 17 + value_index;
                        (f32::from(u8::try_from(ordinal % 11).unwrap()) - 5.0) / 16.0
                    }
                })
                .collect();
            (spec.name().to_owned(), shape, values)
        })
        .collect()
}

fn serialize_safetensors(tensors: &[TestTensor]) -> Vec<u8> {
    #[derive(serde::Serialize)]
    struct Header<'a> {
        dtype: &'static str,
        shape: &'a [usize],
        data_offsets: [usize; 2],
    }

    let mut offset = 0_usize;
    let mut headers = Vec::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = offset;
        for value in values {
            data.extend_from_slice(&value.to_bits().to_le_bytes());
            offset += 4;
        }
        headers.push((
            name,
            Header {
                dtype: "F32",
                shape,
                data_offsets: [start, offset],
            },
        ));
    }
    headers.sort_by(|left, right| left.0.cmp(right.0));
    let header = serde_json::to_vec(
        &headers
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>(),
    )
    .unwrap();
    let padding = (8 - (header.len() % 8)) % 8;
    let mut encoded = Vec::new();
    encoded.extend_from_slice(&u64::try_from(header.len() + padding).unwrap().to_le_bytes());
    encoded.extend_from_slice(&header);
    encoded.extend(std::iter::repeat_n(b' ', padding));
    encoded.extend_from_slice(&data);
    encoded
}
