# W1.1b Candle closure contract: bin-target closure subject

- **Status:** Accepted scoped successor to W1.1b auditable proofs
- **Task:** `W1.1b` successor scope
- **Companion to:** [`w1-1b-auditable-proofs.md`](w1-1b-auditable-proofs.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 10
- **Decision owner:** InferSpec architect
- **Date:** 2026-08-21

## Context

The auditable-proofs implementation flipped `reference.scalar.v0` as one set: recorded FMA and
fast-math probe expectations derived from witnessed measurements, plus its measured
four-component `AppleDyldV0` closure contract. `candle.apple-aarch64.v0` deliberately remains
fully closed: its probe measurements exist from the same 2026-08-21 evidence run (identical
FMA classification on both lanes, fast-math absent, capability vector distinct per backend),
but it has no reviewed recursive closure contract, and a profile flips every gate as one set or
not at all.

The open question is which filesystem object a Candle closure attests. The reviewed build
request compiles the fixed `cargo test --locked --manifest-path adapters/candle/Cargo.toml
--all-features --target aarch64-apple-darwin` lane, which produces several binaries: the unit
test harnesses, two integration-test executables (`stock_contract`, plus any future ones), and
the package's own bin target. A closure contract must name exactly one subject per component
slot; "whatever cargo test happened to link" is not a reviewable identity.

## Evidence basis

- `adapters/candle/tests/stock_contract.rs` locates the execution subject with
  `env!("CARGO_BIN_EXE_inferspec-candle-adapter")`: the retained three-fresh-subprocess
  repeatability evidence and every controlled run launch the package's **bin target**,
  `inferspec-candle-adapter`, not a test harness.
- The built bin target declares exactly `/usr/lib/libiconv.2.dylib` and
  `/usr/lib/libSystem.B.dylib` via `LC_LOAD_DYLIB` plus `/usr/lib/dyld` via `LC_LOAD_DYLINKER`
  — the identical declared surface to the reference adapter, so the shared-cache-honest
  `Missing` treatment and the four-slot contract shape carry over unchanged in kind.
- `src/main.rs` is a thin `serve_stdio()` entry point over the library; all protocol logic is
  in-reviewed-source, so the bin closure is the meaningful execution boundary.

## Decision

### Closure subject: the package bin target, built by a pinned dedicated request

1. **Subject.** The Candle closure attests exactly
   `adapters/candle/target/<triple>/debug/inferspec-candle-adapter` — the bin target that the
   retained repeatability evidence already executes via `CARGO_BIN_EXE_*`.
2. **Dedicated closure-build request.** The collector gains one additional fixed request:
   `cargo build --locked --manifest-path adapters/candle/Cargo.toml --target
   aarch64-apple-darwin --bin inferspec-candle-adapter` under policy `candle-bin-closure`,
   sharing the exact effective ISA flags of the positive target lane (generic + `+fp16`
   launcher-owned target rustflags). The existing test lane remains untouched; this request
   exists so the attested artifact has a single deterministic provenance rather than being an
   incidental by-product of test compilation. Its witness records are digested like every other
   lane's.
3. **Contract shape.** Four components, mirroring the measured reference traversal:
   `Executable, OrdinaryLibrary, OrdinaryLibrary, DynamicLoader` in `AppleDyldV0` format,
   resolved by `crates/closure` with system libraries recorded honestly as `Missing`. Under the
   collector's per-request target layout the subject lives at
   `<request-target>/aarch64-apple-darwin/debug/inferspec-candle-adapter`.
4. **Flip.** On acceptance, `candle.apple-aarch64.v0` flips as one set: recorded FMA/fast-math
   expectations (constants already derived from the witnessed run) plus this contract. No half
   flip.

### Shared-cache consequence, stated explicitly

On modern macOS the two declared system libraries do not exist as regular files — they are
dyld-shared-cache-resident. The reviewed resolver therefore records them as `Missing`, and
admission fail-closes on a missing component by design. Consequence: even after this flip and
the source/compiler probes land, **trusted admission remains unreachable on macOS** until a
successor defines shared-cache component identity (for example: cache-resident member identity
derived from the booted cache's own metadata plus the declared install name). This record
deliberately does not approximate that identity; naming it here puts W1.2-on-macOS's true
prerequisite list on the record rather than leaving it to be discovered later.

## Nonclaims

This claims no cross-machine binary reproducibility, no whole-binary determinism beyond the
existing probe semantics, no GPU/Metal path, and no admission eligibility by itself: the
SourceTree and RustCompiler facts remain unaudited blockers for every candidate, and W1.2's
verified-private-copy launch binding is still separate. The closure certifies the declared link
table of one locally built binary only.

## Revisit trigger

Any second executable entering the reviewed execution path, any change to the bin target's
declared dependencies beyond the recorded contract, or a toolchain bump that could change probe
or closure outcomes requires revisiting this record.

## Owner and date

Owner: InferSpec architect

Date: 2026-08-21
