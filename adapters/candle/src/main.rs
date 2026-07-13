//! Binary entry point for the stock Candle proof adapter.

fn main() -> std::process::ExitCode {
    inferspec_candle_adapter::serve_stdio()
}
