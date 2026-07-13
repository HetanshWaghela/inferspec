//! Stock Candle CPU adapter for the bounded `InferSpec` proof spike.

use std::process::ExitCode;

mod engine;
mod server;

use inferspec_protocol::{
    Architecture, CapabilityPredicate, ContextConstraint, Device, NumericType, ObservablePoint,
    ObservationCapability, PositionCoverage,
};

/// Stable adapter implementation identity for the bounded stock path.
pub const ADAPTER_ID: &str = "inferspec.candle-0_11_0-stock-cpu.v1";

/// Stable evaluator identity for Candle's unmodified Llama f32 forward path.
pub const EVALUATOR_ID: &str = "candle.llama-0_11_0-stock-f32.v1";

/// Returns the exact capabilities truthfully exposed by the stock adapter.
///
/// # Panics
///
/// Panics only if this compile-time frozen predicate is changed to a
/// noncanonical capability set.
#[must_use]
pub fn capabilities() -> CapabilityPredicate {
    CapabilityPredicate::new(
        vec![0],
        vec![Architecture::DenseLlamaGqaV0],
        vec![Device::Cpu],
        vec![NumericType::F32],
        vec![NumericType::F32],
        ContextConstraint::StockCandleV0,
        vec![ObservationCapability::new(
            ObservablePoint::FinalLogits,
            PositionCoverage::FinalEvaluatedPosition,
        )],
        Vec::new(),
    )
    .expect("the frozen stock Candle capability is canonical")
}

/// Serves the adapter protocol on process stdin and stdout.
#[must_use]
pub fn serve_stdio() -> ExitCode {
    server::serve_stdio()
}
