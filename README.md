# InferSpec

InferSpec is an evidence-gated conformance and differential-testing system for LLM inference
engines. The project is currently implementing its proof phase. It does not yet make conformance
claims about any engine.

The governing plan is [inferspec_final_flexible_plan.md](inferspec_final_flexible_plan.md). The
versioned specification boundary lives under `spec/`, while implementation crates remain isolated
behind narrow interfaces in this workspace.

## Prerequisites

- `rustup`; the repository pins the exact Rust toolchain and required components.
- `cargo-deny` for local dependency-policy checks.

## Quality gates

Run the same checks required by CI:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo doc --workspace --all-features --no-deps
cargo deny check
```

Generated fixtures, run artifacts, and engine outputs must not be committed unless they have been
explicitly promoted into the public test corpus. Never place credentials in adapter environments or
fixture bundles.

