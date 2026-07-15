//! Pinned llama.cpp b9986 proof adapter.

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

/// Stable stock-adapter implementation identity for the bounded proof path.
pub const STOCK_ADAPTER_ID: &str = "inferspec.llama-cpp-b9986-stock-cpu.v1";

/// Stable evaluator identity for unmodified llama.cpp b9986 CPU/f32 execution.
pub const STOCK_EVALUATOR_ID: &str = "llama.cpp-b9986-stock-f32.v1";

/// Stable instrumented-adapter identity for the bounded graph-callback path.
pub const INSTRUMENTED_ADAPTER_ID: &str = "inferspec.llama-cpp-b9986-instrumented-cpu.v1";

/// Stable evaluator identity for llama.cpp b9986 public callback execution.
pub const INSTRUMENTED_EVALUATOR_ID: &str = "llama.cpp-b9986-cb-eval-f32.v1";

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
    .expect("the frozen stock llama.cpp capability is canonical")
}
