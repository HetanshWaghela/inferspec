//! Separately identified llama.cpp b9986 plus graph-size-fix proof adapter.

mod gguf;
mod native;
mod native_build;
mod server;

use inferspec_protocol::{
    Architecture, CapabilityPredicate, ContextConstraint, Device, NumericType, ObservablePoint,
    ObservationCapability, PositionCoverage,
};

pub use gguf::{DerivedArtifactEvidence, GgufError, derive_artifact_evidence};
pub use native_build::{NativeBuildEvidence, native_build_evidence};
pub use server::{serve_instrumented_stdio, serve_stock_stdio};

/// Stable no-callback candidate-adapter identity for the bounded proof path.
pub const STOCK_ADAPTER_ID: &str = "inferspec.llama-cpp-b9986-graph-size-fix-uninstrumented-cpu.v1";

/// Stable evaluator identity for corrected llama.cpp b9986 CPU/f32 execution.
pub const STOCK_EVALUATOR_ID: &str = "llama.cpp-b9986-plus-graph-size-fix-f32.v1";

/// Stable instrumented candidate-adapter identity for the bounded graph-callback path.
pub const INSTRUMENTED_ADAPTER_ID: &str =
    "inferspec.llama-cpp-b9986-graph-size-fix-instrumented-cpu.v1";

/// Stable evaluator identity for corrected llama.cpp b9986 public callback execution.
pub const INSTRUMENTED_EVALUATOR_ID: &str = "llama.cpp-b9986-plus-graph-size-fix-cb-eval-f32.v1";

const PREFILL_GRAPH_SIGNATURES: [&str; 4] = [
    "f38b41cb0b13d77dce738ca99e6210a2125b39878b275b24673e9f944642ba4e",
    "ab80cfb87c3cc6a457191f2aafb774024b1f97e8222446553669c3903e9a036c",
    "9877cbea12f1a843814c47c601d194a15e09e562594e5246dcc6b0ccd9e350e8",
    "57a1d9cc714cacc3a98a7f65ffcf00f7d51367fbdd1ff42dbc1f324c8901f8c1",
];
const DECODE_GRAPH_SIGNATURE: &str =
    "7b34d7ab8d9ef8acd55d1f37db23be233284f05423a57e691640377d0e6c913f";

/// Exact result of the stock-versus-instrumented final-logit safety check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstrumentationVerdict {
    /// Every final-logit binary64 representation is identical.
    BitExact,
    /// A length or bit-pattern difference requires the spike to stop.
    InstrumentationSensitive,
}

/// Read-only identity of the internally validated callback graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphSignatureEvidence;

impl GraphSignatureEvidence {
    /// Returns the pinned prefill graph digest for each admitted prompt width in order.
    #[must_use]
    pub const fn prefill(self) -> &'static [&'static str; 4] {
        &PREFILL_GRAPH_SIGNATURES
    }

    /// Returns the pinned cached-decode graph digest.
    #[must_use]
    pub const fn decode(self) -> &'static str {
        DECODE_GRAPH_SIGNATURE
    }
}

/// Returns the exact graph digests used by instrumented dispatch validation.
#[must_use]
pub const fn graph_signature_evidence() -> GraphSignatureEvidence {
    GraphSignatureEvidence
}

/// Classifies only the required bitwise stock-versus-instrumented safety check.
///
/// This function does not define a numerical tolerance or a cross-engine comparison.
#[must_use]
pub fn assess_instrumentation_sensitivity(
    stock_final_logits: &[f64],
    instrumented_final_logits: &[f64],
) -> InstrumentationVerdict {
    if stock_final_logits.len() == instrumented_final_logits.len()
        && stock_final_logits
            .iter()
            .zip(instrumented_final_logits)
            .all(|(stock, instrumented)| stock.to_bits() == instrumented.to_bits())
    {
        InstrumentationVerdict::BitExact
    } else {
        InstrumentationVerdict::InstrumentationSensitive
    }
}

/// Returns the exact capability predicate exposed by the stock executable.
///
/// # Panics
///
/// Panics only if this compile-time frozen predicate becomes noncanonical.
#[must_use]
pub fn stock_capabilities() -> CapabilityPredicate {
    capabilities(vec![ObservationCapability::new(
        ObservablePoint::FinalLogits,
        PositionCoverage::FinalEvaluatedPosition,
    )])
}

/// Returns the exact capability predicate exposed by the instrumented executable.
///
/// # Panics
///
/// Panics only if this compile-time frozen predicate becomes noncanonical.
#[must_use]
pub fn instrumented_capabilities() -> CapabilityPredicate {
    capabilities(
        [
            ObservablePoint::AttentionKey,
            ObservablePoint::AttentionQuery,
            ObservablePoint::AttentionValue,
            ObservablePoint::FinalNormOutput,
            ObservablePoint::FinalLogits,
        ]
        .into_iter()
        .map(|point| ObservationCapability::new(point, PositionCoverage::FinalEvaluatedPosition))
        .collect(),
    )
}

fn capabilities(observations: Vec<ObservationCapability>) -> CapabilityPredicate {
    CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::StockLlamaCppB9986V0,
        observations,
        Vec::new(),
    )
    .expect("the frozen llama.cpp candidate capability is canonical")
}
