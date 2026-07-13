//! Reusable stdio entry point for exercising the reference adapter in hosts.

#[expect(
    dead_code,
    reason = "the binary entry point is intentionally present in the shared implementation module"
)]
#[path = "main.rs"]
mod implementation;

/// Serves the frozen reference adapter protocol on process stdin/stdout.
#[must_use]
pub fn serve_stdio() -> std::process::ExitCode {
    implementation::serve_stdio()
}
