//! Generator-to-bundle bridge: materialize one generated fixture for publication.
//!
//! Writes the four bundle blobs (model safetensors, config, tokenizer, source
//! weights) into a caller-supplied staging directory and assembles the two
//! canonical control documents (scenario, execution provenance) so the result
//! is directly publishable through `inferspec_fixture::FixtureStore`.
//!
//! Honesty contract: this bridge only establishes generation facts.  Every
//! required execution-context pin this campaign cannot establish is recorded
//! as `{"state": "unavailable", "reason": "not_audited"}`; no pin is marked
//! recorded to satisfy validation.  The model artifact is a real, valid
//! safetensors file whose tensor inventory, shapes, and f32 payload are
//! exactly the fixture's model contract and source weights.

use std::fs;
use std::io;
use std::path::Path;

use inferspec_fixture::{BundleError, FixtureSources};
use inferspec_provenance::{RegistryError, reviewed_profile};
use inferspec_schema::canonical_json;
use inferspec_schema::{
    ExecutionProvenance, ExecutionProvenanceError, GeneratorKind, ModelSpec, ReviewedProfileId,
};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use thiserror::Error;

use crate::GeneratedFixture;

/// Failure while materializing one generated fixture.
#[derive(Debug, Error)]
pub enum MaterializeError {
    /// A staging-directory file operation failed.
    #[error("staging write failed: {0}")]
    Io(#[from] io::Error),
    /// The scenario, model config, or provenance control document could not be
    /// canonically serialized.
    #[error("canonical serialization failed: {0}")]
    CanonicalJson(#[from] canonical_json::CanonicalJsonError),
    /// The assembled provenance document failed strict v0 validation.
    ///
    /// This is deliberately propagated rather than worked around: an invalid
    /// honest document is a bug to fix, never a reason to fabricate values.
    #[error("provenance document is not valid strict v0: {0}")]
    Provenance(#[from] ExecutionProvenanceError),
    /// The source-controlled reviewed profile could not supply the generator identity.
    #[error("reviewed profile lookup failed: {0}")]
    ReviewedProfile(#[from] RegistryError),
    /// The reviewed profile does not name this generator family and version.
    #[error("reviewed profile generator identity does not match this generator family/version")]
    ReviewedGeneratorMismatch,
    /// Safetensors serialization of the model artifact failed.
    #[error("safetensors serialization failed: {0}")]
    Safetensors(String),
    /// Bundle-source assembly rejected the materialized inputs.
    #[error("bundle source assembly failed: {0}")]
    Bundle(#[from] BundleError),
    /// The generated weights do not tile the model's declared tensor contract;
    /// the fixture is internally inconsistent.
    #[error(
        "fixture weight byte length {actual} does not match the model contract length {expected}"
    )]
    WeightLengthMismatch {
        /// Byte length declared by the model tensor contract.
        expected: usize,
        /// Byte length actually carried by the fixture weights.
        actual: usize,
    },
}

/// Materializes one generated fixture into publishable bundle inputs.
///
/// Writes `model.safetensors`, `config.json`, `tokenizer.json`, and
/// `weights.bin` into `staging_dir` (created if absent), then returns sources
/// ready for [`inferspec_fixture::FixtureStore::publish`].  Identical
/// fixtures produce byte-identical staged files.
///
/// # Errors
///
/// Returns [`MaterializeError`] on filesystem failure, non-canonical control
/// documents, invalid provenance, or a fixture whose weights disagree with
/// its own model tensor contract.
pub fn materialize(
    fixture: &GeneratedFixture,
    staging_dir: &Path,
) -> Result<FixtureSources, MaterializeError> {
    fs::create_dir_all(staging_dir)?;

    let model_path = staging_dir.join("model.safetensors");
    let config_path = staging_dir.join("config.json");
    let tokenizer_path = staging_dir.join("tokenizer.json");
    let weights_path = staging_dir.join("weights.bin");

    fs::write(&model_path, serialize_model_safetensors(fixture)?)?;
    // `ReferenceModel::load` consumes the schema's existing ModelSpec wire
    // directly. Canonicalizing it also makes the staged bytes independently
    // reproducible before the fixture manifest binds them.
    fs::write(&config_path, canonical_json::to_vec(fixture.model())?)?;
    fs::write(&tokenizer_path, br#"{"kind":"byte-bpe","version":0}"#)?;
    fs::write(&weights_path, fixture.weights())?;

    let scenario_canonical = canonical_json::to_vec(fixture.scenario())?;
    let provenance = provenance_document()?;
    let sources = FixtureSources::new_with_execution_provenance(
        &model_path,
        &config_path,
        &tokenizer_path,
        scenario_canonical,
        &weights_path,
        &provenance,
    )?;
    Ok(sources)
}

/// Serializes the fixture's model as a real safetensors file.
///
/// Tensor names, shapes, element order, and dtype come from the model's own
/// expected-tensor contract; the payload is the exact little-endian f32
/// source-weight stream in that same order.  `safetensors::serialize` orders
/// tensors by name internally, so output bytes are deterministic.
fn serialize_model_safetensors(fixture: &GeneratedFixture) -> Result<Vec<u8>, MaterializeError> {
    let weights = fixture.weights();
    let expected = expected_weight_bytes(fixture.model())?;
    let actual = weights.len();
    if actual != expected {
        return Err(MaterializeError::WeightLengthMismatch { expected, actual });
    }

    let mut offset = 0_usize;
    let mut views = Vec::new();
    for spec in fixture.model().expected_tensors() {
        let element_count = spec
            .shape()
            .iter()
            .try_fold(1_usize, |accumulator, dimension| {
                let dimension = usize::try_from(*dimension).map_err(|_| {
                    MaterializeError::Safetensors(format!(
                        "tensor {} dimension overflows this platform",
                        spec.name()
                    ))
                })?;
                accumulator.checked_mul(dimension).ok_or_else(|| {
                    MaterializeError::Safetensors(format!(
                        "tensor {} element count overflows",
                        spec.name()
                    ))
                })
            })?;
        let byte_count = element_count.checked_mul(4).ok_or_else(|| {
            MaterializeError::Safetensors(format!("tensor {} byte length overflows", spec.name()))
        })?;
        let end = offset.checked_add(byte_count).ok_or_else(|| {
            MaterializeError::Safetensors(format!("tensor {} offset overflows", spec.name()))
        })?;
        let slice = weights
            .get(offset..end)
            .ok_or(MaterializeError::WeightLengthMismatch { expected, actual })?;
        let shape = spec
            .shape()
            .iter()
            .map(|dimension| {
                usize::try_from(*dimension).map_err(|_| {
                    MaterializeError::Safetensors(format!(
                        "tensor {} dimension overflows this platform",
                        spec.name()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        views.push((
            spec.name().to_owned(),
            TensorView::new(Dtype::F32, shape, slice)
                .map_err(|error| MaterializeError::Safetensors(error.to_string()))?,
        ));
        offset = end;
    }
    if offset != expected {
        return Err(MaterializeError::Safetensors(format!(
            "model tensor contract totals {offset} bytes, expected {expected}"
        )));
    }
    safetensors::serialize(views, None)
        .map_err(|error| MaterializeError::Safetensors(error.to_string()))
}

/// Returns the model contract's exact little-endian f32 byte length.
fn expected_weight_bytes(model: &ModelSpec) -> Result<usize, MaterializeError> {
    model
        .parameter_count()
        .checked_mul(4)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or_else(|| {
            MaterializeError::Safetensors(
                "model parameter byte length overflows this platform".to_owned(),
            )
        })
}

/// Builds the strict-v0 execution-provenance document.
///
/// Only generation facts are established here.  Every required pin this
/// generation-only campaign cannot establish is `unavailable/not_audited`;
/// nothing is fabricated to satisfy validation.
fn provenance_document() -> Result<ExecutionProvenance, MaterializeError> {
    let reviewed_profile_id = ReviewedProfileId::parse("reference.scalar.v0")?;
    let generation = reviewed_profile(&reviewed_profile_id)?.generation_identity();
    if generation.kind != GeneratorKind::SeededChoiceSequence
        || generation.version != crate::GENERATOR_VERSION
    {
        return Err(MaterializeError::ReviewedGeneratorMismatch);
    }
    let unavailable = || {
        serde_json::json!({
            "state": "unavailable",
            "reason": "not_audited",
        })
    };
    let value = serde_json::json!({
        "schema": "inferspec.execution-provenance",
        "version": 0,
        "generation": generation,
        "reviewed_profile": reviewed_profile_id,
        "required": {
            "batch_ubatch": unavailable(),
            "threads_affinity": unavailable(),
            "rust_isa": unavailable(),
            "native_build": unavailable(),
            "runtime_dispatch": unavailable(),
            "floating_point": unavailable(),
            "attention": unavailable(),
            "sampling": unavailable(),
        },
        "advisory": {
            "labels": {
                "fixture_purpose": "generation_campaign_v0",
            },
        },
    });
    let bytes = canonical_json::to_vec(&value)?;
    Ok(ExecutionProvenance::from_canonical_json(&bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Generator;

    #[test]
    fn generated_provenance_uses_the_reviewed_family_identity_not_seed_identity() {
        let first = provenance_document().unwrap();
        let second = provenance_document().unwrap();
        let profile_id = ReviewedProfileId::parse("reference.scalar.v0").unwrap();
        let expected = reviewed_profile(&profile_id).unwrap().generation_identity();

        assert_eq!(first.generation(), &expected);
        assert_eq!(second.generation(), &expected);
        assert_eq!(first.generation(), second.generation());
    }

    #[test]
    fn malformed_weight_length_reports_model_as_expected_and_fixture_as_actual() {
        let mut fixture = Generator::new().generate(0);
        fixture.weights.truncate(3);

        let error = serialize_model_safetensors(&fixture).expect_err("length must be rejected");
        assert_weight_length_mismatch(error, &fixture, 3);
    }

    #[test]
    fn extra_weight_length_reports_model_as_expected_and_fixture_as_actual() {
        let mut fixture = Generator::new().generate(0);
        fixture.weights.push(0);

        let error = serialize_model_safetensors(&fixture).expect_err("length must be rejected");
        assert_weight_length_mismatch(error, &fixture, fixture.weights.len());
    }

    fn assert_weight_length_mismatch(
        error: MaterializeError,
        fixture: &crate::GeneratedFixture,
        expected_actual: usize,
    ) {
        match error {
            MaterializeError::WeightLengthMismatch { expected, actual } => {
                assert_eq!(
                    expected,
                    usize::try_from(fixture.model.parameter_count() * 4)
                        .expect("generated model fits usize")
                );
                assert_eq!(actual, expected_actual);
            }
            other => panic!("unexpected materialization error: {other:?}"),
        }
    }
}
