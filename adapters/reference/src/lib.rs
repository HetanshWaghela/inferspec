//! Reusable stdio entry point for exercising the reference adapter in hosts.

mod server;

/// Serves the frozen reference adapter protocol on process stdin/stdout.
#[must_use]
pub fn serve_stdio() -> std::process::ExitCode {
    server::serve_stdio()
}
