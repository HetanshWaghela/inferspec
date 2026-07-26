# W1.1b verified execution provenance

- **Status:** Accepted scoped companion to F-08/W1.0
- **Task:** `W1.1b`
- **Companion to:** [`f08-trusted-replay-scope.md`](f08-trusted-replay-scope.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 8
- **Decision owner:** InferSpec architect
- **Date:** 2026-07-26
- **Scope:** Canonical execution requirements and local build-attestation contracts for reviewed
  adapters. This authorizes W1.1b only; it adds no replay command, launch path, capsule transport,
  verdict, tolerance, sandbox, or Gate A claim.

## Context

W1.1a's accepted source commit `a6b0a1c` records only request-scoped Rust ISA evidence: generic
root compilation, the fixed Apple Candle generic-plus-`+fp16` target lane, generic Candle host
support, lockfile and hardware controls, the generic-only `gemm-f16`/`fullfp16` control, and
three fresh same-engine Candle runs. Its reports are transient and are not provenance.

F-08 requires reviewed immutable source, the exact locally built executable with its native,
runtime, and dynamic-loader closure, and an InferSpec-generated verified fixture. `Runner` is
deliberately not that admission layer: its stable API supplies shell-free absolute invocation,
cleared environment, containment, and fixture-copy verification only.

`FixtureBundle` already owns the one permitted provenance slot,
`provenance.canonical.json`. Its canonical bytes are manifest-covered and identity-bearing. A future
local executable or closure cannot truthfully be appended to an immutable fixture; F-08 also
forbids fixture or capsule data from authorizing an executable, path, command, URL, environment, or
credential.

## Current default

There is no currently eligible trusted replay subject. Existing fixtures remain structurally
verified data, W1.1a remains transient ISA mechanism evidence, and the current runner remains a
contained absolute-program executor rather than a reviewed source/build/closure admission layer.
Every missing, unverifiable, or mismatched required provenance field produces no-verdict rather
than fallback, inheritance, or execution authority.

## Why now

W1.1a completed the request-scoped Rust ISA prerequisite and made its limits explicit. W1.2 cannot
honestly add a replay surface until the fixture requirement, reviewed profile, and local build
identity are separated: a fixture is immutable and portable data, while executable and loader
closure facts are fresh, local facts. Defining the contract first keeps a later launch mechanism
from silently treating a digest, pathname, or capsule as authorization.

## Decision

### Three data planes; one fixture format

W1.1b defines three non-interchangeable data planes. It creates no replay bundle or parallel
fixture format.

1. **Fixture/capsule data:** the existing `provenance.canonical.json` is strict RFC 8785
   `inferspec.execution-provenance` v0. It records immutable generator identity, a bounded
   reviewed-profile identifier, and predeclared execution requirements. It never contains a local
   executable digest or payload, path, command, URL, credential, environment requirement, or local
   closure result. A change produces a new `FixtureId`.
2. **Reviewed source data:** a source-controlled, non-deserializable `ReviewedExecutionProfile`
   registry binds that identifier to reviewed source/tree, recipe, toolchain, build policy,
   capability contract, and closure-manifest format. User data may name an identifier but cannot
   construct or override a registry entry.
3. **Local trust data:** a fresh canonical local build attestation, retained only in a
   launcher-owned build-evidence area or later replay result, binds selected profile and
   requirements digest to observed source, recipe, compiler, build, binary, closure, and dispatch
   facts. It uses opaque identities and digests, never paths, commands, URLs, credentials, or
   ambient values.

This clarifies the plan's W1.1b wording: builds emit immutable requirements into the existing
fixture provenance document and machine-local observed attestation outside it. W1.2 later selects
the reviewed profile and verifies a fresh attestation; no data plane itself grants execution
authority.

### Reviewed profiles and initial scope

Every registry entry must bind immutable checkout/tree plus reviewed vendored/submodule and
lockfile inputs; clean-source policy and recipe; fixed build request, compiler/toolchain/linker/
native-tool identity, target/profile/features, controlled build environment, and effective Rust and
native ISA policy; expected adapter/evaluator/capabilities; execution requirements; closure format;
and W1.2's later platform-specific verified-private-copy launch requirements.

The root build is supporting evidence, not a replay profile. Initial candidate profiles are the
real `adapters/reference` adapter and local Apple AArch64 Candle. Candle retains W1.1a exactly:
target compilation is generic plus `+fp16`; host support is generic and feature-free. llama.cpp
remains `PAUSE`; no stock or instrumented llama.cpp profile is selectable.

### Required, advisory, and unavailable values

`crates/schema` owns strict canonical serialization/parsing with fixed schema/version, bounded
closed strings/enums, and `deny_unknown_fields`. `crates/fixture` exposes verified provenance bytes
and typed parsed requirements. `FixtureBundle::open` remains structural verification only.

Every required pin is present in one closed state:

```text
recorded { value }
not_applicable { pin_specific_basis }
unavailable { closed_reason }
```

Omission, `null`, empty values, type changes, and open-ended `unknown` are invalid. A required
`unavailable` on either required or observed side is a typed no-verdict; unavailable never equals
unavailable. `not_applicable` is accepted only for a closed pin-specific basis and must match
exactly. Advisory fields are visibly separate and canonical but never select a profile, establish
eligibility, reconstruct a machine, or make a mismatch match.

Required groups cover:

- batch and ubatch shape/size;
- prefill/decode threads and affinity policy/enforcement;
- Rust host/target, requested/effective ISA, and compiler identity;
- native/C++ tools, source/recipe/lock inventories, build flags/backend, executable, and recursive
  sorted non-symlink native/runtime/dynamic-loader closure digests;
- runtime ISA/capability, backend, dispatch, graph, gemm/KV/quant/fallback choices;
- FMA-contraction and fast-math policy;
- configured and effective attention/flash-attention path; and
- greedy/tie policy and seed or the closed greedy/no-sampling basis.

Current profiles record affinity as `recorded { policy: not_pinned }`: the runner did not bind a
core, so this is never a fixed-core or reproducibility claim. FMA contraction, fast-math, and every unverifiable
native/runtime/loader component are required `unavailable` until an accepted auditable proof
exists. They never become advisory. This prevents successful trusted admission for the current
candidates while W1.1b implements and measures the contract.

### Controlled build, closure, and typed no-verdicts

W1.1b captures a fresh controlled build; it never promotes a W1.1a report. It rejects dirty or
untracked-influencing source; changed manifest, lock, vendor, or submodule input; compiler,
wrapper, target, Cargo configuration/home, C/C++ tool, linker, or loader override; substituted
cache/build product; and unavailable reviewed tool. It uses a fresh launcher-owned area and fixed
locked recipe, recording effective ISA, feature graph, build-script/native inputs, and identities.

The closure is recursive and platform-specific: executable, loader, ordinary/weak/re-exported
libraries, reviewed runtime components, rpath resolution, and reviewed loader behavior. A linker
listing or `otool -L` text alone is insufficient. Arbitrary plug-in discovery, unconstrained
`dlopen`, loader-search environment, or an unresolvable component makes the profile unavailable.
Apple records loader and resolved system-component identities with OS build identity; an OS version
is not a closure substitute.

W1.2, not W1.1b, must use no-follow regular-file binding, verify opened executable/closure objects
in a private launcher-owned area, and launch only those copies without reopening verified source
paths. Unsupported primitives return `LaunchBindingUnavailable`, not a path-check fallback. This
is trusted-workflow race resistance, not same-UID, network, filesystem, user, or credential-store
isolation.

Typed no-verdicts distinguish malformed/unsupported fixture provenance, required context unknown or
mismatch, unavailable/mismatched build provenance, missing/changed/symlinked/unverifiable closure,
unsupported reviewed profile, unavailable capability, and unavailable launch binding. They expose
only field identity and canonical expected/actual digests where needed, never raw secret-bearing
values. They do not enter `Comparator::prepare`, manufacture `StableRepeatability`, change
`ExecutionContextId` v0, or bypass F-10's terminal `PolicyUnavailable(NearTie)`.

### W1.1b boundary and evidence

W1.1b may add schema, fixture access/verification, reviewed-profile registry, canonical local
build-attestation types, and focused contract/build evidence. It may not add replay, capsule
transport, user-data adapter selection, Runner API changes, pre-spawn execution, a verdict, or a
tolerance.

Required tests cover canonical/reordered/duplicate/unknown/missing/null rejection; each required
pin match and one-field typed mismatch; unavailable including unavailable/unavailable; exact
not-applicable matching; advisory non-authority; source/compiler/flag/binary/closure ordering and
digest tamper; forbidden fixture/capsule fields; structural bundle opening separate from admission;
fresh controlled reference/Candle candidate builds; Candle's retained generic-only control and
three-run repeatability; and unchanged Runner, repeatability, exact-match, and F-10 behavior.

W1.2 later proves user-executable, relative-path, shell, `PATH`, URL, environment/credential,
symlink/substitution/replacement-race rejection and verified-private-copy launch.

## Nonclaims and migration

This claims no hermeticity, network/filesystem/user/credential isolation, cross-machine binary
reproducibility, whole-binary determinism, portable loader closure, FMA closure, runtime-dispatch
closure, replay eligibility, comparison result, or Gate A acceptance. A digest, fixture,
attestation, direct Cargo result, or unavailable field is never execution authority.

The W1.1b migration boundary is `crates/schema`, `crates/fixture`, and a narrow reviewed-build
provenance layer above `Runner`. Runner, adapter invocation, fixture inventory, capsule transport,
replay CLI, exact-match policy, repeatability, stock/instrumented distinction, and F-10 remain
unchanged. New platforms, adapters, artifact sources, plug-in/loader behavior, or stronger security
claims require a successor decision. W1.2 remains separately blocked on W1.1b evidence and
reviewed private-copy launch binding.

## Evidence basis

- [`f08-runner-containment.md`](f08-runner-containment.md) establishes the stable shell-free,
  cleared-environment containment boundary and its explicit non-sandbox limit.
- [`f08-trusted-replay-scope.md`](f08-trusted-replay-scope.md) requires independent reviewed
  source, executable/native/loader closure, and fixture eligibility before replay.
- [`candle-stock-spike-aarch64-fp16-amendment.md`](candle-stock-spike-aarch64-fp16-amendment.md)
  assigns source, native closure, dispatch, FMA, and provenance to W1.1b or later.
- `a6b0a1c` provides retained W1.1a source and controls, but no provenance artifact.
- Existing `FixtureBundle` verifies fixed canonical provenance bytes; existing normalizer
  environment/dispatch digests are aggregate inputs, not a provenance parser.

## Revisit trigger

Any new platform, adapter, external executable or artifact source, plug-in/dynamic-loader behavior,
or stronger security claim requires a successor decision. A required unavailable field becomes
eligible only after an architect accepts the auditable proof and exact field semantics. A convenient
digest, local binary, OS-version string, or external artifact is not a revisit trigger by itself.

## Owner and date

Owner: InferSpec architect

Date: 2026-07-26
