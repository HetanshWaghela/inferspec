# W1.1b source-tree and compiler probe plane

- **Status:** Proposed successor to W1.1b auditable proofs
- **Task:** `W1.1b` successor scope
- **Companion to:** [`w1-1b-auditable-proofs.md`](w1-1b-auditable-proofs.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 10
- **Decision owner:** InferSpec architect
- **Date:** 2026-08-21

## Context

After the reference-profile flip, the typed admission blockers on every candidate are exactly
two remaining `unavailable(AuditNotAccepted)` facts: `SourceTree` and `RustCompiler`. The
auditable-proofs framework already defines the mechanism that converts these into recorded
expectations — a source-controlled probe protocol whose outcome is deterministic given pinned
inputs, digested over a canonical classification — and the collector already observes both
facts; they are simply not yet bound to reviewed expectations.

What each fact needs:

- **SourceTree.** The collector already archives only committed source (`git archive` of a
  clean HEAD), rejects dirty/untracked trees and changed submodules, and records the revision
  digest in its report. The observation exists and is deterministic given the commit.
- **RustCompiler.** The launcher resolves the pinned toolchain's rustc through account-local
  rustup, verifies it is a regular non-symlink file, records its SHA-256 identity, and checks
  `rustc -Vv` host identity. The observation exists and is machine-stable for a pinned channel.

## Decision

### Two new probe protocols, same framework

1. **Source-tree digest v0 (`source-tree-archive-v0`).**
   Reviewed expectation = BLAKE3 over the exact archived-source tar bytes the collector
   produces from the accepted revision. Observation path: the collector computes the digest of
   its own archive output (it already materializes it); the report carries only the opaque
   digest. Because the registry expectation is derived from committed inputs, any source change
   produces a new expectation via a normal reviewed commit — no hand-pasted constants.
2. **Rust compiler identity v0 (`rustc-file-identity-v0`).**
   Reviewed expectation = BLAKE3 over `(rustc_version_string, host_triple)` as reported by
   `rustc -Vv` under the pinned `rust-toolchain.toml`. This is deliberately the *toolchain*
   identity, not the on-disk binary hash: the binary is machine-local (rustup-managed,
   re-downloadable) while the version+host pair is what "same compiler" means across machines
   under a pinned channel. The collector already records both values.

Both follow the established flip procedure: measure once under the witnessed lane → review →
record the expected digest constant in the registry → admission code unchanged.

### Explicitly out of scope

Native ISA/native toolchain facts stay unavailable for Candle until a native-component proof
is designed; they remain `not_applicable(NoNativeComponent)` for the scalar reference. No
replay surface, launch binding, or verdict changes. W1.2 still requires its own
verified-private-copy design before anything executes.

## Nonclaims

No hermeticity, network/filesystem isolation, or cross-machine reproducibility claim. A matching
compiler identity does not certify the binary's bytes; an archive digest does not make the tree
hermetic — it binds evidence to one reviewed commit.

## Revisit trigger

Any toolchain bump (would change compiler expectations), any move away from archive-based
source binding, or any requirement to admit uncommitted work requires revisiting this record.

## Owner and date

Owner: InferSpec architect

Date: 2026-08-21
