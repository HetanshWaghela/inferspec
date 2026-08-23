//! End-to-end checks for generated fixture materialization and publication.

use std::fs;

use inferspec_fixture::{FixtureBundle, FixtureStore};
use inferspec_gen::{Generator, materialize};
use inferspec_reference::{ReferenceModel, SourceWeights};
use inferspec_schema::canonical_json;
use inferspec_schema::{
    ExecutionProvenance, ModelSpec, RequiredPin, ScenarioSpec, UnavailableReason,
};

#[test]
fn materialization_is_reopenable_faithful_and_deterministic() {
    let fixture = Generator::new().generate(17);
    let root = tempfile::tempdir().expect("temporary root");
    let first_staging = root.path().join("first");
    let second_staging = root.path().join("second");
    let different_seed_staging = root.path().join("different-seed");

    let first_sources = materialize(&fixture, &first_staging).expect("first materialization");
    let second_sources = materialize(&fixture, &second_staging).expect("second materialization");

    for filename in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "weights.bin",
    ] {
        assert_eq!(
            fs::read(first_staging.join(filename)).expect("first staged file"),
            fs::read(second_staging.join(filename)).expect("second staged file"),
            "materialization changed {filename}"
        );
    }
    assert_eq!(
        first_sources.scenario_canonical_json(),
        second_sources.scenario_canonical_json()
    );
    assert_eq!(
        first_sources.provenance_canonical_json(),
        second_sources.provenance_canonical_json()
    );
    let different_seed_fixture = Generator::new().generate(18);
    let different_seed_sources = materialize(&different_seed_fixture, &different_seed_staging)
        .expect("different-seed materialization");
    assert_eq!(
        first_sources.provenance_canonical_json(),
        different_seed_sources.provenance_canonical_json(),
        "execution provenance must bind the reviewed generator family, not one seed"
    );

    let config = fs::read(first_staging.join("config.json")).expect("config");
    let decoded_model: ModelSpec = canonical_json::from_slice(&config).expect("ModelSpec wire");
    assert_eq!(decoded_model, *fixture.model());
    assert!(canonical_json::verify(&config).is_ok());
    let tokenizer = fs::read(first_staging.join("tokenizer.json")).expect("tokenizer");
    assert!(canonical_json::verify(&tokenizer).is_ok());

    let scenario: ScenarioSpec =
        canonical_json::from_slice(first_sources.scenario_canonical_json()).expect("scenario");
    assert_eq!(scenario, *fixture.scenario());
    assert!(canonical_json::verify(first_sources.scenario_canonical_json()).is_ok());

    let provenance =
        ExecutionProvenance::from_canonical_json(first_sources.provenance_canonical_json())
            .expect("strict canonical provenance");
    assert!(canonical_json::verify(first_sources.provenance_canonical_json()).is_ok());
    assert_all_required_pins_are_honestly_unavailable(&provenance);

    let source_bytes = fs::read(first_staging.join("weights.bin")).expect("source weights");
    let source_weights =
        SourceWeights::from_bytes(fixture.model(), &source_bytes).expect("source weights");
    let safetensors = fs::read(first_staging.join("model.safetensors")).expect("safetensors");
    source_weights
        .verify_safetensors(&safetensors)
        .expect("safetensors exactly match source weights");

    let store = FixtureStore::new(root.path().join("store")).expect("fixture store");
    let first_handle = store.publish(&first_sources).expect("first publication");
    let second_handle = store.publish(&second_sources).expect("second publication");
    assert_eq!(first_handle.id(), second_handle.id());

    let bundle = FixtureBundle::open(first_handle.path()).expect("published bundle reopens");
    assert_eq!(bundle.id(), first_handle.id());
    ReferenceModel::load(&bundle).expect("reference model loads published bundle");
    let reopened_provenance = bundle
        .execution_provenance()
        .expect("published provenance reopens");
    assert_all_required_pins_are_honestly_unavailable(&reopened_provenance);
}

fn assert_all_required_pins_are_honestly_unavailable(provenance: &ExecutionProvenance) {
    let requirements = provenance.requirements();
    assert!(matches!(
        &requirements.batch_ubatch,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.threads_affinity,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.rust_isa,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.native_build,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.runtime_dispatch,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.floating_point,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.attention,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
    assert!(matches!(
        &requirements.sampling,
        RequiredPin::Unavailable {
            reason: UnavailableReason::NotAudited
        }
    ));
}
