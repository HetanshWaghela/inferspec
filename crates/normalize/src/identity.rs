use std::collections::BTreeMap;

use inferspec_protocol::ADAPTER_PROTOCOL_VERSION;
use inferspec_schema::canonical_json;
use inferspec_schema::{BlobDigest, RunId, ScenarioSpec};
use serde::Serialize;

use super::{
    CanonicalObservation, ExecutionContainment, ExecutionContextId, LogicalPoint,
    NormalizationContext, NormalizeError, ObservationCoverage, ObservationFamily,
};

#[derive(Serialize)]
struct IdentityObservation<'a> {
    sequence_id: u32,
    position_start: u32,
    position_end: u32,
    point: LogicalPoint,
    shape: &'a [u32],
    value_bits: Vec<String>,
}

#[derive(Serialize)]
struct ExecutionContextRecord<'a> {
    schema: &'static str,
    version: u32,
    fixture_id: String,
    scenario_digest: String,
    profile_id: String,
    profile_version: u32,
    adapter_protocol_version: u32,
    adapter_id: &'a str,
    evaluator_id: &'a str,
    containment: ExecutionContainment,
    environment_digest: String,
    dispatch_digest: String,
    advertised: Vec<IdentityCapability>,
    state_capabilities: Vec<IdentityStateCapability>,
}

#[derive(Serialize)]
struct RunIdentityRecord<'a> {
    schema: &'static str,
    version: u32,
    execution_context_id: String,
    committed_positions: u32,
    token_ids: &'a [u32],
    state_digest: Option<String>,
    observations: Vec<IdentityObservation<'a>>,
}

#[derive(Serialize)]
struct IdentityCapability {
    family: ObservationFamily,
    position_coverage: ObservationCoverage,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum IdentityStateCapability {
    SemanticKvDigestV0,
}

pub(super) fn build_execution_context_id(
    context: NormalizationContext,
    scenario: &ScenarioSpec,
    adapter_id: &str,
    evaluator_id: &str,
    containment: ExecutionContainment,
    coverage: &BTreeMap<ObservationFamily, ObservationCoverage>,
    state_capability: bool,
) -> Result<ExecutionContextId, NormalizeError> {
    let scenario_bytes = canonical_json::to_vec(scenario).map_err(|_| NormalizeError::Identity)?;
    let record = ExecutionContextRecord {
        schema: "inferspec.execution-context",
        version: 0,
        fixture_id: context.fixture_id.to_string(),
        scenario_digest: BlobDigest::digest(&scenario_bytes).to_string(),
        profile_id: context.profile_id.to_string(),
        profile_version: 0,
        adapter_protocol_version: ADAPTER_PROTOCOL_VERSION,
        adapter_id,
        evaluator_id,
        containment,
        environment_digest: context.environment_digest.to_string(),
        dispatch_digest: context.dispatch_digest.to_string(),
        advertised: coverage
            .iter()
            .map(|(&family, &position_coverage)| IdentityCapability {
                family,
                position_coverage,
            })
            .collect(),
        state_capabilities: if state_capability {
            vec![IdentityStateCapability::SemanticKvDigestV0]
        } else {
            Vec::new()
        },
    };
    let bytes = canonical_json::to_vec(&record).map_err(|_| NormalizeError::Identity)?;
    let mut hasher = blake3::Hasher::new_derive_key("inferspec execution context identity v1");
    hasher.update(&bytes);
    Ok(ExecutionContextId(*hasher.finalize().as_bytes()))
}

pub(super) fn build_run_id(
    execution_context_id: ExecutionContextId,
    committed_positions: u32,
    token_ids: &[u32],
    state_digest: Option<BlobDigest>,
    observations: &[CanonicalObservation],
) -> Result<RunId, NormalizeError> {
    let observations = observations
        .iter()
        .map(|observation| IdentityObservation {
            sequence_id: observation.sequence_id,
            position_start: observation.position.start,
            position_end: observation.position.end,
            point: observation.point,
            shape: &observation.canonical_shape,
            value_bits: observation
                .values
                .iter()
                .map(|value| format!("{:016x}", value.to_bits()))
                .collect(),
        })
        .collect();
    let record = RunIdentityRecord {
        schema: "inferspec.normalized-run",
        version: 0,
        execution_context_id: execution_context_id.to_string(),
        committed_positions,
        token_ids,
        state_digest: state_digest.map(|digest| digest.to_string()),
        observations,
    };
    let bytes = canonical_json::to_vec(&record).map_err(|_| NormalizeError::Identity)?;
    RunId::from_canonical_bytes(&bytes).map_err(|_| NormalizeError::Identity)
}
