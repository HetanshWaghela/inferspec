use std::collections::BTreeSet;
use std::fs;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama};
use inferspec_fixture::{
    CONFIG_JSON, FixtureBundle, MODEL_SAFETENSORS, SCENARIO_CANONICAL_JSON, SOURCE_WEIGHTS_BIN,
};
use inferspec_schema::canonical_json;
use inferspec_schema::{CaseSpec, ModelSpec, ScenarioSpec};
use safetensors::{Dtype, SafeTensors};
use serde::Deserializer;
use serde::de::{self, IgnoredAny, MapAccess, Visitor};
use thiserror::Error;

/// Failure classes used by the protocol server without exposing engine details.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub(crate) enum EngineError {
    /// The canonical case is outside the exact stock-Candle subset.
    #[error("unsupported stock Candle capability")]
    Unsupported,
    /// The runner did not establish the frozen execution controls.
    #[error("invalid stock Candle execution environment")]
    Environment,
    /// The verified bundle does not satisfy the engine artifact contract.
    #[error("invalid stock Candle fixture")]
    Fixture,
    /// Stock Candle failed or returned an invalid result.
    #[error("stock Candle evaluation failed")]
    Evaluation,
}

/// One final-logit-only stock execution.
pub(crate) struct CandleRun {
    logits: Vec<f32>,
    token_ids: Vec<u32>,
    committed_positions: u32,
}

impl CandleRun {
    pub(crate) fn logits(&self) -> &[f32] {
        &self.logits
    }

    pub(crate) fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    pub(crate) const fn committed_positions(&self) -> u32 {
        self.committed_positions
    }
}

pub(crate) fn execute(bundle: &FixtureBundle) -> Result<CandleRun, EngineError> {
    verify_thread_controls()?;
    let model_bytes =
        fs::read(bundle.path().join(CONFIG_JSON)).map_err(|_| EngineError::Fixture)?;
    let scenario_bytes =
        fs::read(bundle.path().join(SCENARIO_CANONICAL_JSON)).map_err(|_| EngineError::Fixture)?;
    let model: ModelSpec =
        canonical_json::from_slice(&model_bytes).map_err(|_| EngineError::Fixture)?;
    let scenario: ScenarioSpec =
        canonical_json::from_slice(&scenario_bytes).map_err(|_| EngineError::Fixture)?;
    let case = CaseSpec::new(model.clone(), scenario.clone()).map_err(|_| EngineError::Fixture)?;
    if !crate::capabilities().supports_case(&case) {
        return Err(EngineError::Unsupported);
    }

    let config = config_for(&model)?;
    let source =
        fs::read(bundle.path().join(SOURCE_WEIGHTS_BIN)).map_err(|_| EngineError::Fixture)?;
    let safetensors =
        fs::read(bundle.path().join(MODEL_SAFETENSORS)).map_err(|_| EngineError::Fixture)?;
    validate_artifacts(&model, &source, &safetensors)?;

    let device = Device::Cpu;
    let builder = VarBuilder::from_buffered_safetensors(safetensors, DType::F32, &device)
        .map_err(|_| EngineError::Fixture)?;
    let engine = Llama::load(builder, &config).map_err(|_| EngineError::Fixture)?;
    let mut cache =
        Cache::new(true, DType::F32, &config, &device).map_err(|_| EngineError::Evaluation)?;

    let prompt = Tensor::new(scenario.tokens(), &device)
        .and_then(|tokens| tokens.unsqueeze(0))
        .map_err(|_| EngineError::Evaluation)?;
    let mut logits = forward_logits(&engine, &prompt, 0, &mut cache, model.vocab_size())?;
    let mut token_ids = scenario.tokens().to_vec();
    let mut committed_positions =
        u32::try_from(token_ids.len()).map_err(|_| EngineError::Evaluation)?;

    if let Some(steps) = scenario.max_new_tokens() {
        for emission in 0..steps.get() {
            let token = greedy_token(&logits)?;
            token_ids.push(token);
            if emission + 1 < steps.get() {
                let input = Tensor::new(&[token], &device)
                    .and_then(|tokens| tokens.unsqueeze(0))
                    .map_err(|_| EngineError::Evaluation)?;
                logits = forward_logits(
                    &engine,
                    &input,
                    usize::try_from(committed_positions).map_err(|_| EngineError::Evaluation)?,
                    &mut cache,
                    model.vocab_size(),
                )?;
                committed_positions = committed_positions
                    .checked_add(1)
                    .ok_or(EngineError::Evaluation)?;
            }
        }
    }

    Ok(CandleRun {
        logits,
        token_ids,
        committed_positions,
    })
}

fn verify_thread_controls() -> Result<(), EngineError> {
    let is_one = |name| std::env::var_os(name).is_some_and(|value| value == "1");
    (is_one("RAYON_NUM_THREADS") && is_one("CANDLE_NUM_THREADS"))
        .then_some(())
        .ok_or(EngineError::Environment)
}

fn forward_logits(
    engine: &Llama,
    input: &Tensor,
    index_pos: usize,
    cache: &mut Cache,
    vocab_size: u32,
) -> Result<Vec<f32>, EngineError> {
    let logits = engine
        .forward(input, index_pos, cache)
        .and_then(|tensor| tensor.squeeze(0))
        .and_then(|tensor| tensor.to_vec1::<f32>())
        .map_err(|_| EngineError::Evaluation)?;
    if logits.len() != usize::try_from(vocab_size).map_err(|_| EngineError::Evaluation)?
        || logits.iter().any(|value| !value.is_finite())
    {
        return Err(EngineError::Evaluation);
    }
    Ok(logits)
}

fn config_for(model: &ModelSpec) -> Result<Config, EngineError> {
    let epsilon = exact_f32(model.rms_norm_epsilon())?;
    let theta = exact_f32(model.rope_theta())?;
    let dimension = |value| usize::try_from(value).map_err(|_| EngineError::Unsupported);
    Ok(Config {
        hidden_size: dimension(model.hidden_size())?,
        intermediate_size: dimension(model.intermediate_size())?,
        vocab_size: dimension(model.vocab_size())?,
        num_hidden_layers: dimension(model.layer_count())?,
        num_attention_heads: dimension(model.query_head_count())?,
        num_key_value_heads: dimension(model.kv_head_count())?,
        use_flash_attn: false,
        rms_norm_eps: f64::from(epsilon),
        rope_theta: theta,
        bos_token_id: None,
        eos_token_id: None,
        rope_scaling: None,
        max_position_embeddings: dimension(model.context_length())?,
        tie_word_embeddings: model.tied_embeddings(),
    })
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "the stock subset requires exact f64-to-f32 round-trip equality"
)]
fn exact_f32(value: f64) -> Result<f32, EngineError> {
    let narrowed = value as f32;
    if f64::from(narrowed) == value {
        Ok(narrowed)
    } else {
        Err(EngineError::Unsupported)
    }
}

fn greedy_token(logits: &[f32]) -> Result<u32, EngineError> {
    let (&first, rest) = logits.split_first().ok_or(EngineError::Evaluation)?;
    if !first.is_finite() {
        return Err(EngineError::Evaluation);
    }
    let mut best_index = 0_usize;
    let mut best_value = first;
    for (index, &value) in rest.iter().enumerate() {
        if !value.is_finite() {
            return Err(EngineError::Evaluation);
        }
        if value > best_value {
            best_index = index + 1;
            best_value = value;
        }
    }
    u32::try_from(best_index).map_err(|_| EngineError::Evaluation)
}

fn validate_artifacts(model: &ModelSpec, source: &[u8], encoded: &[u8]) -> Result<(), EngineError> {
    let expected_source_len = model
        .parameter_count()
        .checked_mul(4)
        .and_then(|length| usize::try_from(length).ok())
        .ok_or(EngineError::Fixture)?;
    if source.len() != expected_source_len {
        return Err(EngineError::Fixture);
    }
    reject_duplicate_header_names(encoded)?;
    let safe = SafeTensors::deserialize(encoded).map_err(|_| EngineError::Fixture)?;
    let actual_names = safe.names().into_iter().collect::<BTreeSet<_>>();
    let expected_names = model
        .expected_tensors()
        .map(|tensor| tensor.name().to_owned())
        .collect::<BTreeSet<_>>();
    if actual_names != expected_names.iter().map(String::as_str).collect() {
        return Err(EngineError::Fixture);
    }

    let mut offset = 0_usize;
    for expected in model.expected_tensors() {
        let element_count = expected
            .shape()
            .iter()
            .try_fold(1_usize, |count, dimension| {
                count.checked_mul(usize::try_from(*dimension).ok()?)
            });
        let byte_count = element_count
            .and_then(|count| count.checked_mul(4))
            .ok_or(EngineError::Fixture)?;
        let end = offset.checked_add(byte_count).ok_or(EngineError::Fixture)?;
        let expected_bytes = source.get(offset..end).ok_or(EngineError::Fixture)?;
        if expected_bytes.chunks_exact(4).any(|bytes| {
            let encoded: [u8; 4] = bytes.try_into().expect("chunks have exact width");
            !f32::from_bits(u32::from_le_bytes(encoded)).is_finite()
        }) {
            return Err(EngineError::Fixture);
        }
        let actual = safe
            .tensor(expected.name())
            .map_err(|_| EngineError::Fixture)?;
        let expected_shape = expected
            .shape()
            .iter()
            .map(|dimension| usize::try_from(*dimension).map_err(|_| EngineError::Fixture))
            .collect::<Result<Vec<_>, _>>()?;
        if actual.dtype() != Dtype::F32
            || actual.shape() != expected_shape
            || actual.data() != expected_bytes
        {
            return Err(EngineError::Fixture);
        }
        offset = end;
    }
    (offset == source.len())
        .then_some(())
        .ok_or(EngineError::Fixture)
}

fn reject_duplicate_header_names(encoded: &[u8]) -> Result<(), EngineError> {
    let length: [u8; 8] = encoded
        .get(..8)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(EngineError::Fixture)?;
    let header_length =
        usize::try_from(u64::from_le_bytes(length)).map_err(|_| EngineError::Fixture)?;
    let header_end = 8_usize
        .checked_add(header_length)
        .ok_or(EngineError::Fixture)?;
    let header = encoded.get(8..header_end).ok_or(EngineError::Fixture)?;
    let mut deserializer = serde_json::Deserializer::from_slice(header);
    deserializer
        .deserialize_map(UniqueHeaderVisitor)
        .map_err(|_| EngineError::Fixture)?;
    deserializer.end().map_err(|_| EngineError::Fixture)
}

struct UniqueHeaderVisitor;

impl<'de> Visitor<'de> for UniqueHeaderVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a safetensors header with unique top-level names")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut names = BTreeSet::new();
        while let Some(name) = map.next_key::<String>()? {
            if !names.insert(name) {
                return Err(de::Error::custom("duplicate safetensors tensor name"));
            }
            map.next_value::<IgnoredAny>()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use inferspec_schema::{DenseLlamaGqaV0Input, ModelSpec};

    use super::{EngineError, config_for, greedy_token};

    fn model(epsilon: f64, theta: f64, tied: bool) -> ModelSpec {
        ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input {
            vocab_size: 7,
            context_length: 9,
            layer_count: 2,
            hidden_size: 8,
            query_head_count: 4,
            kv_head_count: 2,
            intermediate_size: 12,
            rms_norm_epsilon: epsilon,
            rope_theta: theta,
            tied_embeddings: tied,
        })
        .unwrap()
    }

    #[test]
    fn every_model_field_maps_without_an_engine_default() {
        for tied in [false, true] {
            let config = config_for(&model(0.5, 10_000.0, tied)).unwrap();
            assert_eq!(config.hidden_size, 8);
            assert_eq!(config.intermediate_size, 12);
            assert_eq!(config.vocab_size, 7);
            assert_eq!(config.num_hidden_layers, 2);
            assert_eq!(config.num_attention_heads, 4);
            assert_eq!(config.num_key_value_heads, 2);
            assert!(!config.use_flash_attn);
            assert_eq!(config.rms_norm_eps.to_bits(), 0.5_f64.to_bits());
            assert_eq!(config.rope_theta.to_bits(), 10_000.0_f32.to_bits());
            assert_eq!(config.bos_token_id, None);
            assert!(config.eos_token_id.is_none());
            assert!(config.rope_scaling.is_none());
            assert_eq!(config.max_position_embeddings, 9);
            assert_eq!(config.tie_word_embeddings, tied);
        }
    }

    #[test]
    fn engine_parameters_must_round_trip_exactly_through_f32() {
        assert_eq!(
            config_for(&model(0.1, 10_000.0, false)).unwrap_err(),
            EngineError::Unsupported
        );
        assert_eq!(
            config_for(&model(0.5, 0.1, false)).unwrap_err(),
            EngineError::Unsupported
        );
    }

    #[test]
    fn greedy_selection_is_ascending_strict_and_finite() {
        assert_eq!(greedy_token(&[1.0, 2.0, 2.0]).unwrap(), 1);
        assert_eq!(greedy_token(&[-3.0]).unwrap(), 0);
        assert_eq!(greedy_token(&[]), Err(EngineError::Evaluation));
        assert_eq!(greedy_token(&[0.0, f32::NAN]), Err(EngineError::Evaluation));
        assert_eq!(greedy_token(&[f32::INFINITY]), Err(EngineError::Evaluation));
    }
}
