# InferSpec

InferSpec is an evidence-gated conformance and differential-testing system for LLM inference
engines. The project is currently implementing its proof phase. It does not yet make conformance
claims about any engine.

The governing plan is [inferspec_final_flexible_plan.md](inferspec_final_flexible_plan.md). The
versioned specification boundary lives under `spec/`, while implementation crates remain isolated
behind narrow interfaces in this workspace.

The current execution plan is [plan.md](plan.md), which sequences work inside the governing plan
and changes no normative semantics.

## Prerequisites

- `rustup`; the repository pins the exact Rust toolchain and required components.
- Python 3.9 or newer for the independent F-06 validator. Set `INFERSPEC_PYTHON` when the
  interpreter is not available as `python3` or `python`.
- `cargo-deny` for local dependency-policy checks.

## Quality gates

Run the same checks required by CI:

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked
cargo deny --locked check
python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'
python3 research/product-validation/tools/dv01_validator.py check-templates \
  research/product-validation/templates
python3 research/product-validation/tools/dv01_validator.py check-policy \
  research/product-validation/policy/dv01-v0-draft.json
```

Generated fixtures, run artifacts, and engine outputs must not be committed unless they have been
explicitly promoted into the public test corpus. Never place credentials in adapter environments or
fixture bundles.

## Structural fixture campaigns

The generation command constructs, validates, materializes, and content-addresses a bounded fixture
campaign. The store must be a dedicated path outside this source workspace:

```sh
cargo run --locked --bin inferspec -- generate \
  --count 1000 --seed 0 --store /absolute/path/outside/inferspec
```

`--count` is limited to 1,000. Successful stdout is one strict-canonical JSON document with no
trailing newline; it records generation counts and a path-independent corpus identity. This is
structural generation evidence only. It does not establish engine execution, replay, comparison,
or conformance.

## W1.1a Rust ISA evidence

The source-controlled launcher below is the only W1.1a build evidence path. It rejects ambient
Rust compiler and target-flag overrides before Cargo starts, runs fixed locked root and Candle
requests, and leaves its JSON report in a temporary directory:

```sh
python3 tools/w1_1a_rust_isa_evidence.py
```

The accepted Candle exception is available only on the reviewed Apple AArch64 host and target,
with the accepted lockfile bytes and positive FP16 capability probe. The launcher records generic,
feature-free host-support compilation and target-only `+fp16` compilation separately. Direct Cargo
commands are not W1.1a evidence.

The retained generic-only Candle control is a fixed negative control, not positive evidence. It
must fail with the expected `fullfp16` diagnostic:

```sh
python3 tools/w1_1a_rust_isa_evidence.py --candle-generic-control
```
