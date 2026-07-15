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
pub use server::serve_stock_stdio;

/// Stable stock-adapter implementation identity for the bounded proof path.
pub const STOCK_ADAPTER_ID: &str = "inferspec.llama-cpp-b9986-stock-cpu.v1";

/// Stable evaluator identity for unmodified llama.cpp b9986 CPU/f32 execution.
pub const STOCK_EVALUATOR_ID: &str = "llama.cpp-b9986-stock-f32.v1";

/// Returns the exact capability predicate exposed by the stock executable.
///
/// # Panics
///
/// Panics only if this compile-time frozen predicate becomes noncanonical.
#[must_use]
pub fn stock_capabilities() -> CapabilityPredicate {
    CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::StockLlamaCppB9986V0,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .expect("the frozen stock llama.cpp capability is canonical")
}
