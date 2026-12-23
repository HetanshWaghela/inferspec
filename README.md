<h1 align="center">InferSpec</h1>

<p align="center">
  <b>Differential testing for LLM inference engines.</b><br>
  Do engines like llama.cpp, Candle and vLLM actually compute the same function?<br>
  InferSpec checks engines against an exact float64 reference, and refuses to call anything a bug until it knows what normal noise looks like.
</p>

<p align="center">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Rust 1.94" src="https://img.shields.io/badge/rust-1.94-orange">
  <img alt="Status: early proof phase" src="https://img.shields.io/badge/status-early%20proof%20phase-lightgrey">
</p>

---

## The problem

Inference engines say they support an architecture, a precision or a cache mode. Each one backs
that up with its own tests, quality evals, or "outputs are close" checks under tolerances chosen to
absorb legitimate float differences. None of that says what function the engine is supposed to
compute. So a real bug, like a RoPE position offset, a transposed weight or a KV-cache key written
at the wrong position, can sit inside the tolerance and look exactly like float noise.

InferSpec turns "supports X" into something you can check.

## How it works

```mermaid
flowchart LR
    G["Seeded generator<br/>tiny Llama-style models"] --> R["float64 scalar reference<br/>(exact answer)"]
    G --> A["Engine adapters<br/>Candle · llama.cpp"]
    F["5 planted faults<br/>with known answers"] --> R
    R --> C{"Compare<br/>final logits"}
    A --> C
    C --> N["Noise floor first:<br/>how much does each engine<br/>differ from itself?"]
    N --> D["Only then: divergence<br/>→ small reproducer"]
```

- **An exact reference.** A scalar float64 implementation with written-down semantics for the
  supported family (dense decoder-only, GQA, RMSNorm, half-split RoPE, SwiGLU, greedy decoding),
  checked in turn by an independent Python re-implementation in [`validators/v0`](validators/v0).
- **Generated models.** A seeded generator builds tiny, valid-by-construction models and scenarios,
  stored by content hash, so every case can be replayed exactly.
- **Planted faults.** Five semantic faults can be injected into the reference: RoPE position,
  weight transposition, KV key position advance, omitted MLP output and a self-only attention mask.
  That lets the harness itself be scored on whether it notices them, and where.
- **Isolated engines.** Each engine runs as a resource-bounded subprocess behind a versioned,
  canonical-JSON adapter protocol. The observation is the final logits, with optional hidden states.
- **No verdict without a noise floor.** The comparison policy is deliberately unavailable. Until a
  preregistered calibration measures how much correct runs differ from each other, the strongest
  thing the harness will say about two runs is "identical" or "not identical", plus descriptive
  numbers.

## Results so far

| Engine | What ran | What we saw | What it means |
|---|---|---|---|
| **Candle** (CPU, f32) | 5 calibration cases against the reference | Top-5 tokens agree in membership and rank. Final logits differ. Each side is deterministic across 3 runs. | A real, repeatable gap. Bug or noise is still open, because no tolerance has been set yet. [Record](decisions/f10-keystone-unbuild-recorded-divergence-v0.md) |
| **llama.cpp** b9986, b10107 | Adapter under unsuppressed UBSan | `applying non-zero offset 96 to null pointer` in `incr_ptr_aligned`, reached via `ggml_graph_nbytes`. Still present in b10107. | Undefined behavior in ggml's graph-size calculation, not yet reported upstream. The adapter is paused rather than suppressed. [Review](decisions/llama-cpp-b9986-ubsan-review.md) · [Retest](decisions/llama-cpp-b10107-ubsan-retest.md) |
| **Generator** | 1,000 generated fixtures | All structurally valid and unique, zero failures. | Structural validity only. Says nothing about engines. [Evidence](decisions/gate-a-item-1-evidence.md) |

<details>
<summary>More detail on the llama.cpp finding and the Candle caveat</summary>

<br>

**llama.cpp.** The report fires while `llama_init_from_model` reserves its graph. The helper is
byte-identical in b10107, and a direct call to `ggml_graph_overhead_custom` on an unmodified,
UBSan-built b10107 hits the same report. Once that one was removed with a local patch, a second
upstream family appeared: calls through mismatched function pointer types (`ggml_vec_dot_f32`
called as `ggml_vec_dot_t` at `ggml-cpu.c:1243`; the b9986 source has 58 such casts). That family
was reported upstream in 2024 (issue 6202) and closed by stale automation without a fix.

**Candle.** The build and dependency identity recorded for these runs is still a placeholder, a
known defect logged in the decision record rather than hidden. The collected artifact is not
checked in because it depends on the host build; the per-case table is in the record.

</details>

## Status

Early proof phase. Work paused in September 2026; the next step is measuring engine noise floors on
GPU. **InferSpec makes no conformance claim about any engine.**

The first milestone ("Gate A") has nine acceptance criteria. **Three are met:**

- [x] 1,000 generated fixtures are structurally valid
- [x] The Rust reference and the independent Python validator agree on the golden cases
- [x] Same-engine repeatability is checked before any cross-engine comparison is allowed

**Six are open**, among them:

- [ ] Adapter load rates
- [ ] A clean pair of engines with no unresolved divergence
- [ ] Detection and localization of the planted faults
- [ ] Reducing a real divergence to a small stock-build reproducer, replayable with one command (a reducer core exists)

Next up:

1. Measure each engine's noise floor on GPU (Candle CUDA, llama.cpp CUDA): repeated runs, batch
   sizes, threads, GPU generations.
2. Add a vLLM adapter and run cross-engine campaigns on the same cases.
3. Reduce every divergence above the floor to a small reproducer, and report the ggml UBSan finding
   upstream.

## Quickstart

```sh
git clone --recurse-submodules https://github.com/HetanshWaghela/inferspec
cd inferspec
cargo test --workspace --all-features --locked

# generate 10 fixtures into a store outside the checkout
cargo run --locked --bin inferspec -- generate --count 10 --seed 0 --store /tmp/inferspec-store
```

You need `rustup` (the repo pins Rust 1.94.0) and Python 3.9+ for the independent validator. The
llama.cpp adapter also needs `clang`, `cmake` and `ninja`; the root workspace builds neither
llama.cpp nor Candle. Set `INFERSPEC_PYTHON` if Python isn't on your path as `python3` or `python`.

<details>
<summary>All quality gates (what CI runs)</summary>

<br>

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

The Candle and llama.cpp adapters are separate Cargo workspaces: run the same commands with
`--manifest-path adapters/candle/Cargo.toml` or `--manifest-path adapters/llama-cpp/Cargo.toml`.
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) has the exact steps, including the sanitizer
jobs. The Candle adapter needs an extra `+fp16` target feature on Apple AArch64. CI is currently
manual (`workflow_dispatch`).

Generated fixtures, run artifacts and engine outputs are never committed unless they have been
explicitly promoted into the public test corpus. Never put credentials in adapter environments or
fixture bundles.

</details>

<details>
<summary>CLI: fixture and ground-truth campaigns</summary>

<br>

**Structural fixtures.** Constructs, validates, materializes and content-addresses a bounded
campaign. The store must be a dedicated path outside the checkout, and `--count` is capped at 1,000:

```sh
cargo run --locked --bin inferspec -- generate \
  --count 1000 --seed 0 --store /absolute/path/outside/inferspec
```

Stdout is one strict-canonical JSON document (no trailing newline) with the generation counts and a
path-independent corpus identity. This is structural evidence only, not engine execution or
conformance.

**Ground truth.** Replay-binds the five planted faults for each fixture and publishes a strict
manifest plus every referenced artifact:

```sh
cargo run --locked --bin inferspec -- ground-truth \
  --count 10 --seed 0 \
  --store /absolute/path/outside/inferspec-fixtures \
  --artifacts /absolute/path/outside/inferspec-ground-truth
```

Both paths must be dedicated, non-overlapping locations outside the checkout, and the artifact path
must not exist yet. The output holds `manifest.canonical.json` and five files per entry under
`artifacts/<ordinal>/`. Publication is all-or-nothing, and the fixture store can keep a verified
prefix so a failed run resumes safely. A 1,000-entry run is heavy (up to 6,000 scalar reference
evaluations) and never starts by default. The output is mathematical ground truth only: never
candidate results, policy, localization rates or a verdict.

**Verify a published tree** without regenerating anything:

```sh
cargo run --locked --bin inferspec -- verify-ground-truth \
  --artifacts /absolute/path/to/inferspec-ground-truth
```

It accepts only the exact manifest and five-artifact inventory, rejects symlinks and non-regular
entries, bounds every read, parses strict canonical JSON and checks every artifact against the
manifest. On success it prints the verified manifest bytes exactly. It is a read-only integrity
check; it does not re-establish replay-derived fields or any candidate result.

</details>

<details>
<summary>Reproducible Rust build evidence</summary>

<br>

The source-controlled launcher is the only build-evidence path for the Rust ISA settings. It rejects
ambient compiler and target-flag overrides before Cargo starts, runs fixed locked root and Candle
requests, and leaves a JSON report in a temporary directory:

```sh
python3 tools/w1_1a_rust_isa_evidence.py
```

The accepted Candle exception is available only on the reviewed Apple AArch64 host and target, with
the accepted lockfile bytes and a positive FP16 capability probe. Generic host-support compilation
and target-only `+fp16` compilation are recorded separately. Direct Cargo commands are not build
evidence. The generic-only Candle control is a fixed negative control and must fail with the
expected `fullfp16` diagnostic:

```sh
python3 tools/w1_1a_rust_isa_evidence.py --candle-generic-control
```

</details>

## Repository layout

| Path | What it holds |
|---|---|
| `crates/schema` | Versioned domain types and content identities (fixtures, scenarios, fault ground truth, manifests) |
| `crates/gen` | Seeded, valid-by-construction fixture generator (ChaCha8) |
| `crates/fixture` | Content-addressed fixture bundles (BLAKE3) |
| `crates/reference` | The scalar float64 reference and the five planted-fault operators |
| `crates/ground-truth` | Binds generated fixtures to the planted-fault ground truth |
| `crates/protocol` | Adapter wire protocol: canonical JSON (RFC 8785) with length-prefixed frames |
| `crates/runner` | Resource-bounded subprocess host for adapters |
| `crates/normalize` | Turns adapter output into canonical observations and run identities |
| `crates/oracles` | Comparison oracles: exact equality, exact-tie handling, repeatability gate |
| `crates/campaign` | Campaign driver scaffolding |
| `crates/reduce` | Reducer core (delta-debugging style, over generator choices) |
| `crates/provenance`, `crates/closure` | Build and execution identities, including Apple dyld closure resolution |
| `crates/cli` | The `inferspec` binary: `generate`, `ground-truth`, `verify-ground-truth`, `calibration-collect`, `replay` |
| `adapters/reference` | Subprocess adapter for the scalar reference |
| `adapters/candle` | Stock Candle CPU adapter (separate workspace) |
| `adapters/llama-cpp` | llama.cpp b9986 CPU adapter and C++ bridge (separate workspace, pinned submodule) |
| `spec/` | Versioned specification boundary: adapter protocol, comparison profile, schemas, invariants |
| `decisions/` | Design and evidence records. Accepted records are immutable and only superseded by later ones |
| `validators/v0` | Independent Python validator for the reference's golden cases |
| `research/product-validation` | Draft protocols for a planned interview study and a historical-bug study. Nothing has been run |
| `tools/`, `xtask/` | Build-evidence launchers and repository maintenance tasks |
| `docs/history-rewrite.md` | Note on the 2026-12-23 history rewrite, mapping old commit IDs to new ones |

**Design documents:** [`inferspec_final_flexible_plan.md`](inferspec_final_flexible_plan.md) is the
governing plan (what success means, non-goals, acceptance criteria).
[`plan.md`](plan.md) sequences the work inside it, and
[`GATE_A_EXECUTION_PLAN.md`](GATE_A_EXECUTION_PLAN.md) breaks the first milestone into work packages.

<details>
<summary>Glossary of labels used in the design records</summary>

<br>

- **Gate A**: the first milestone, with the nine acceptance criteria under Status.
- **F-06, F-09, F-10**: numbered design records. F-06 is the independent validator, F-09 the
  observation interface, F-10 the comparison policy and the controls that must come before it.
- **W1.P calibration**: the preregistered, fixed roster of runs (same-engine repeats, constructed
  controls and the five cross-implementation cases above) that measures run-to-run differences
  before any tolerance is proposed.
- **WP-nn**: numbered work packages in `GATE_A_EXECUTION_PLAN.md`.
- **DV-01, DV-02**: draft protocols for a planned interview study and a historical-bug study, to test
  whether the tool answers a real need. Neither has been run.
- **L0 to L6**: the plan's ladder of success levels, from "mechanically sound" (L0) to a commercial
  service (L6). The only committed target is L3: one new, maintainer-confirmed engine bug reduced
  to a small reproducer.
- **Keystone**: the second engine that must be buildable and comparable before the comparison
  policy can be revisited.

</details>

## License

Apache License 2.0. See [LICENSE](LICENSE).
