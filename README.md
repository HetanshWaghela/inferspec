# InferSpec

InferSpec is a differential-testing harness for LLM inference engines. It generates small random
Llama-style models, runs the same model and prompt through a float64 scalar reference and through
real engines, and compares what comes out. It is written in Rust, with thin C++ bridges where an
engine requires one.

**Status: early proof phase. The last commit is from late August 2026 and the project has been
paused since September. It makes no conformance claim about any engine.** The results so far are
listed below, with what each one does and does not show.

## The problem

Inference engines say they support an architecture, a numeric mode or a cache behavior. Few
checks pin down whether two engines, or two releases of one engine, compute the same function.
Support claims are usually backed by per-engine test suites, end-to-end quality evals, or output
closeness under tolerances chosen to absorb legitimate float differences. None of that states what
function the engine is supposed to compute, so a real bug, such as a position offset in RoPE, a
transposed weight or a KV-cache key written at the wrong position, can sit inside the tolerance and
look like float noise.

InferSpec tries to make "supports X" a checkable statement:

- **A written-down reference.** A scalar float64 reference with fixed semantics for the supported
  model family (dense decoder-only, GQA, RMSNorm, half-split RoPE, SwiGLU, greedy decoding), plus
  an independent Python re-implementation (`validators/v0`) used to check the reference itself.
- **Generated models.** A seeded generator that produces tiny, valid-by-construction models and
  scenarios, stored by content hash.
- **Planted faults with known answers.** Five semantic faults (RoPE position, weight
  transposition, KV key position advance, omitted MLP output, self-only attention mask) can be
  injected into the reference, so the harness can be scored on whether it sees them and where.
- **Isolated engines.** Each engine runs as a resource-bounded subprocess behind a versioned,
  canonical-JSON adapter protocol. The observation interface is final logits, with optional hidden
  states.
- **No verdict without a measured noise floor.** The comparison policy is deliberately
  "unavailable". Today the strongest statement the harness can make about two runs is "identical"
  or "not identical", plus descriptive numbers. A tolerance may only appear after a preregistered
  calibration measures how much correct runs differ from each other. The project's success
  criterion also requires a demonstrably low false-alarm rate on negative controls.

## Status

The first milestone has nine acceptance criteria (the repository calls it Gate A). **Three are
met**: 1,000 generated fixtures are structurally valid; the Rust reference and the independent
Python validator agree on the golden cases; and same-engine repeatability is checked before any
cross-engine comparison is allowed. **Six are open**, among them: adapter load rates, a clean pair
of engines with no unresolved divergence, detection and localization of the planted faults, and
the reducer that turns a divergence into a small stock-build reproducer. A reducer core exists, but
reducing a real divergence and replaying the reduced reproducer with one command have not been
demonstrated.

Work stopped with the cross-engine comparison blocked on a known defect: the build and dependency
identity recorded for each engine in the calibration manifest is still a placeholder. It is
recorded as a defect in the
[Candle divergence record](decisions/f10-keystone-unbuild-recorded-divergence-v0.md), not hidden.

## Results so far

**Candle CPU (f32) against the scalar reference, 5 calibration cases.** On all five, the top-5
tokens agree in both membership and rank, the final logits differ, and each side is deterministic
across 3 runs. This is a descriptive observation, not a finding about Candle: no tolerance has
been chosen, so the harness does not label the difference as noise or as a bug. The build identity
recorded for these runs is the placeholder described above, and the collected artifact is not
checked in because it is host-build-sensitive; the per-case table is in the
[decision record](decisions/f10-keystone-unbuild-recorded-divergence-v0.md).

**llama.cpp b9986 and b10107 under UBSan.** Running the adapter with unsuppressed UBSan on b9986
stops at `applying non-zero offset 96 to null pointer` in `incr_ptr_aligned`, reached through
`ggml_graph_nbytes` while `llama_init_from_model` reserves its graph. The same helper is
byte-identical in b10107, and a direct call to `ggml_graph_overhead_custom` on an unmodified,
UBSan-built b10107 hits the same report, so the finding is still present at b10107. A second
upstream family appeared once the first was removed with a local patch: calls through
mismatched function pointer types (`ggml_vec_dot_f32` called as `ggml_vec_dot_t`, at
`ggml-cpu.c:1243`; the b9986 source has 58 such casts). The llama.cpp adapter is therefore
paused rather than suppressed. The graph-size finding has not been reported upstream yet. The
function-pointer cast family was reported upstream in 2024 (issue 6202) and closed by stale
automation without a fix. See the [b9986 review](decisions/llama-cpp-b9986-ubsan-review.md) and the
[b10107 retest](decisions/llama-cpp-b10107-ubsan-retest.md).

**1,000 generated fixtures.** All 1,000 are structurally valid and unique, with zero failures. This
is structural validity only. It says nothing about engine execution or conformance. See the
[evidence record](decisions/gate-a-item-1-evidence.md).

## Build and test

Prerequisites:

- `rustup`. The repository pins Rust 1.94.0 and the components it needs.
- Python 3.9 or newer for the independent validator and the research tooling. Set
  `INFERSPEC_PYTHON` if the interpreter is not available as `python3` or `python`.
- `cargo-deny` for the dependency-policy check.
- For the llama.cpp adapter only: `clang`, `cmake` and `ninja`. The root workspace does not build
  llama.cpp or Candle.

Clone with submodules, because the llama.cpp sources are a pinned submodule:

```sh
git clone --recurse-submodules https://github.com/HetanshWaghela/inferspec
cd inferspec
```

Quality gates. These are the checks CI runs:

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

The Candle and llama.cpp adapters are separate Cargo workspaces. Their checks use the same
commands with `--manifest-path adapters/candle/Cargo.toml` or
`--manifest-path adapters/llama-cpp/Cargo.toml`; see `.github/workflows/ci.yml` for the exact
steps, including the sanitizer jobs. The Candle adapter needs an extra `+fp16` target feature on
Apple AArch64 (see the build-evidence section below). CI is currently manual
(`workflow_dispatch`).

Generated fixtures, run artifacts, and engine outputs must not be committed unless they have been
explicitly promoted into the public test corpus. Never place credentials in adapter environments or
fixture bundles.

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
| `crates/reduce` | Reducer core (a delta-debugging style reducer over generator choices) |
| `crates/provenance`, `crates/closure` | Build and execution identities, including Apple dyld closure resolution |
| `crates/cli` | The `inferspec` binary: `generate`, `ground-truth`, `verify-ground-truth`, `calibration-collect`, `replay` |
| `adapters/reference` | Subprocess adapter for the scalar reference |
| `adapters/candle` | Stock Candle CPU adapter (separate workspace) |
| `adapters/llama-cpp` | llama.cpp b9986 CPU adapter and C++ bridge (separate workspace, pinned submodule) |
| `spec/` | Versioned specification boundary: adapter protocol, comparison profile, schemas, invariants |
| `decisions/` | Design records and evidence records. Accepted records are immutable and are only superseded by later ones |
| `validators/v0` | Independent Python validator for the reference's golden cases |
| `research/product-validation` | Draft protocols and an offline validator for a planned interview study and a historical-bug study. Nothing has been run |
| `tools/`, `xtask/` | Build-evidence launchers and repository maintenance tasks |
| `docs/history-rewrite.md` | Note on a 2026-12-23 history rewrite, with a table mapping old commit IDs to new ones |

Design documents: [`inferspec_final_flexible_plan.md`](inferspec_final_flexible_plan.md) is the
governing plan (what success means, non-goals, acceptance criteria). [`plan.md`](plan.md) sequences
the work inside it, and [`GATE_A_EXECUTION_PLAN.md`](GATE_A_EXECUTION_PLAN.md) breaks the first
milestone into work packages.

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

## Mathematical ground-truth campaigns

The ground-truth command replay-binds the fixed five semantic reference faults for each generated
fixture and publishes a strict campaign manifest plus every exact referenced artifact:

```sh
cargo run --locked --bin inferspec -- ground-truth \
  --count 10 --seed 0 \
  --store /absolute/path/outside/inferspec-fixtures \
  --artifacts /absolute/path/outside/inferspec-ground-truth
```

Both paths must be dedicated, non-overlapping locations outside this source workspace, and the
artifact path must not already exist. The published tree contains `manifest.canonical.json` and
five files per entry under `artifacts/<ordinal>/`. Publication is all-or-nothing; the
content-addressed fixture store may retain a verified prefix after a later failure so a run can be
resumed safely. A 1,000-entry run is explicitly heavy (up to 6,000 scalar reference evaluations)
and is never started by default.

The manifest binds one common choice-sequence digest, the evaluated-position count, and all five
artifact digests per fixture. Detached artifact verification does not replay the fixture; only the
integration binder establishes replay-derived fields. The path checks prevent accidental writes
into the checkout under the trusted-workflow model; they are not same-UID or adversarial-filesystem
isolation. This command produces mathematical ground truth only: never candidate results, policy,
localization rates, a verdict, or evidence for the detection and localization criteria.

An already-published tree can be checked without regenerating fixtures or opening the fixture
store:

```sh
cargo run --locked --bin inferspec -- verify-ground-truth \
  --artifacts /absolute/path/to/inferspec-ground-truth
```

The verifier accepts only the exact manifest/ordinal/five-artifact inventory, rejects symlinks and
non-regular entries, bounds every read, parses strict canonical JSON, and checks every detached
artifact against the manifest. On success it emits the verified manifest bytes exactly, without a
trailing newline. This is a read-only integrity check under the same trusted-workflow filesystem
model; it does not re-establish replay-derived `evaluated_positions` or any candidate result.

## Reproducible Rust build evidence

The source-controlled launcher below is the only build-evidence path for the Rust ISA settings. It
rejects ambient Rust compiler and target-flag overrides before Cargo starts, runs fixed locked root
and Candle requests, and leaves its JSON report in a temporary directory:

```sh
python3 tools/w1_1a_rust_isa_evidence.py
```

The accepted Candle exception is available only on the reviewed Apple AArch64 host and target,
with the accepted lockfile bytes and positive FP16 capability probe. The launcher records generic,
feature-free host-support compilation and target-only `+fp16` compilation separately. Direct Cargo
commands are not build evidence.

The retained generic-only Candle control is a fixed negative control, not positive evidence. It
must fail with the expected `fullfp16` diagnostic:

```sh
python3 tools/w1_1a_rust_isa_evidence.py --candle-generic-control
```

## Terms used in the design records

The records under `decisions/` use short internal labels. The ones a reader is most likely to meet:

- **Gate A**: the first milestone, with the nine acceptance criteria summarized under Status.
- **F-06, F-09, F-10**: numbered design records. F-06 is the independent validator, F-09 the
  observation interface, F-10 the comparison policy and the controls that must precede it.
- **W1.P calibration**: the preregistered, fixed roster of runs (same-engine repeats, constructed
  controls, and the five cross-implementation cases above) that measures run-to-run differences
  before any tolerance is proposed.
- **WP-nn**: numbered work packages in `GATE_A_EXECUTION_PLAN.md`.
- **DV-01, DV-02**: protocols for a planned interview study and a historical-bug study, used to
  test whether the tool answers a real need. Both are drafts and no part of either has been run.
- **L0 to L6**: the plan's ladder of success levels, from "mechanically sound" (L0) to a commercial
  service (L6). The only committed target is L3: one new, maintainer-confirmed engine bug reduced
  to a small reproducer.
- **Keystone**: the second engine that must be buildable and comparable before the comparison
  policy can be revisited.

## License

InferSpec is released under the Apache License, Version 2.0. See [LICENSE](LICENSE).
