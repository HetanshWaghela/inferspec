# W1.1b auditable proofs: closure resolution and policy probes

- **Status:** Accepted scoped successor to W1.1b verified execution provenance
- **Task:** `W1.1b` successor scope
- **Companion to:** [`w1-1b-verified-execution-provenance.md`](w1-1b-verified-execution-provenance.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 9
- **Decision owner:** InferSpec architect
- **Date:** 2026-08-21 (accepted by the architect on 2026-08-21)
- **Scope:** The auditable-proof framework that can flip required-unavailable facts to recorded
  expectations: a bounded Apple closure-resolution format v0, per-fact probe protocols, and the
  sealing-channel trust assumption. It adds no replay command, launch path, capsule transport,
  verdict, tolerance, or Gate A claim.

## Context

The accepted W1.1b contract deliberately blocks trusted admission for both real candidate
profiles through three independent fail-closed gates:

1. **Closure.** Real profiles have no source-controlled recursive closure contract, so admission
   returns `ClosureUnavailable` and capture returns `ClosureContractUnavailable`.
2. **FMA contraction and fast-math.** Both are required `Unavailable(AuditNotAccepted)` until an
   accepted auditable proof defines their exact field semantics.
3. **Local observations.** `Executable` and `RuntimeDispatch` must be freshly recorded by a
   launcher-side observer that does not yet exist.

Solving these one decision at a time would re-open the same review repeatedly, because admission
stays blocked while any one gate remains closed.

## Current default

No real profile is capturable or admissible. Retained canonical attestations cannot exist for
real candidates. This remains the default everywhere this proposal is not yet accepted and
implemented.

## Why now

The W1.1b mechanism is complete and exercised end-to-end (controlled builds, compiler-argv
witnessing, generic-only negative control, three-run repeatability). The remaining blockers are
exactly the ones the prior decision deferred to "an accepted auditable proof." Defining that
proof framework now converts an indefinite pause into a bounded engineering path to W1.2.

## Decision

### One framework: probe protocols

A required fact becomes admissible only through a **source-controlled probe protocol**: a fixed,
reviewed procedure whose outcome is deterministic given the pinned toolchain, pinned lane flags,
and pinned platform — and whose output is an opaque digest over a canonical classification, never
a raw diagnostic.

- `FmaContraction` — **contraction-classification probe v0**: compile a fixed expression set with
  the exact witnessed lane argv; disassemble; classify each expression class as contracted or
  not; digest over the classification vector.
- `FastMath` — **absence probe v0**: assert no fast-math reassociation attributes appear in the
  probe artifacts compiled under lane argv; digest over the assertion vector.
- `RuntimeDispatch` — **capability-vector probe v0**: record the stable OS capability surface
  (`sysctl hw.optional.arm.FEAT_*` on Apple, `getauxval(AT_HWCAP*)` elsewhere later) plus the
  declared backend identity; digest over the vector.

Probe outcomes are machine-stable because every input is already pinned. The flip procedure is
therefore: measure once under the witnessed lane → review → record the expected digest constant
in the registry profile → admission code never changes. New verifiable facts become new probe
protocols plus registry constants; the admission matcher is closed for modification.

### Closure resolution v0: bounded static resolution

`AppleDyldV0` is defined as: extract Mach-O load commands (`LC_LOAD_DYLIB`,
`LC_LOAD_WEAK_DYLIB`, `LC_REEXPORTED_DYLIB`, `LC_RPATH`, `LC_ID_DYLIB`); resolve each declared
dependency using `@executable_path`, `@loader_path`, and `@rpath` semantics only; record each
resolved component as ordinal / kind / BLAKE3 identity / regular-non-symlink status. Plugin
discovery, `dlopen` modeling, and loader-search environments are out of scope and make a profile
unavailable if its adapter uses them.

Each profile opts in by declaring its expected ordered component-kind sequence in the registry.
The resolver is engine-agnostic; adding Linux later means a new `ClosureManifestFormat` variant,
not new admission logic. An adapter whose dynamic surface exceeds its profile's declaration fails
closed at capture time.

### Sealing-channel assumption, stated explicitly

Sealing happens in-process during genuine capture. Where capture consumes observations produced
by the launcher's own private channel (the collector's report, resolver output in the
launcher-owned area), the anti-forgery boundary remains what the prior decision defined:
**retained bytes can never be resealed or reused as authority.** Same-process compromise of the
launcher's private directory is outside the threat model, exactly as it already is for the
collector's post-admission state. This assumption is recorded so it can be revisited explicitly
rather than silently inherited by W1.2.

### Flip sequencing

FMA/fast-math probes land first (small, mechanical, exercises the flip machinery), then closure
resolution v0 plus per-profile contracts. Both expectations flip together in one PLAN commit per
profile. A half-flipped profile is forbidden: every gate closes or opens as a set.

## Nonclaims and migration

This claims no cross-machine binary reproducibility, whole-binary determinism, hermeticity, or
portable loader closure. Probe digests certify behavior under the pinned toolchain and lane only.
Closure v0 certifies the declared link table only. Replay eligibility still requires W1.2's
verified-private-copy launch binding. A probe digest, closure manifest, or sealed attestation is
never execution authority.

Migration touches `crates/provenance` (registry constants, probe protocol definitions), a new
launcher-side resolver implementation behind the existing manifest-format seam, and collector
steps that execute probes under witnessed argv. Runner, fixture, schema planes, F-10, and all
verdict machinery remain unchanged.

## Revisit trigger

Any adapter that performs dynamic loading beyond its link table, any platform addition, any
toolchain bump that could change probe outcomes, or any desire to admit a partial-closure state
requires a successor decision. A convenient digest is never a revisit trigger by itself.

## Owner and date

Owner: InferSpec architect

Date: 2026-08-21
