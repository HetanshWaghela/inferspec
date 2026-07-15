//! Binary entry point for the instrumented llama.cpp b9986 proof adapter.

fn main() -> std::process::ExitCode {
    inferspec_llama_cpp_adapter::serve_instrumented_stdio()
}
