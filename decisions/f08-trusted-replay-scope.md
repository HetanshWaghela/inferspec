# F-08 trusted replay scope for Gate A

- **Status:** Draft scoped companion to F-08; pending architect acceptance; does not supersede or
  amend F-08
- **Task:** `W1.0`
- **Companion to:** [`f08-runner-containment.md`](f08-runner-containment.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md),
  especially §§8–9 and 17; [`plan.md`](../plan.md), Revision 5 §§2–5
- **Decision owner:** InferSpec architect
- **Date:** 2026-07-26
- **Scope:** The execution authority of future Gate A replay. This record does not define a
  sandbox, a fixture format, provenance fields, a comparison policy, or a Gate A result.

**Current default:** Future W1.1b/W1.2 replay is restricted to a reviewed source/build identity,
the exact locally built executable and required native/runtime closure bound to that identity, and
an InferSpec-generated digest-verified fixture. The current `Runner` does not yet establish all of
those trust admissions; this is an implementation obligation, not a claim about current behavior.

**Why now:** F-08 deliberately supplies process containment and resource accounting rather than a
security sandbox. W1.2 must therefore have an explicit, narrow admission rule before it can add a
replay surface; otherwise a digest-identified capsule could be mistaken for authority to run
arbitrary host code or artifacts.

## Decision

Gate A replay is a **trusted proof workflow**, not a general engine launcher. A replay is eligible
to execute only when all three members of its execution set are independently eligible:

1. a reviewed immutable source identity;
2. the exact adapter executable, required native/runtime components, and dynamic-loader closure
   bound to a local build of that reviewed source through the reviewed build recipe; and
3. an InferSpec-generated canonical [`FixtureBundle`](../crates/fixture/src/lib.rs) verified at
   the required export, import, and private-run-copy boundaries.

The future replay implementation must fail closed when it cannot establish every required member.
A digest proves the identity of bytes; it does not, by itself, prove that an executable, model, or
fixture is authorized to run.

### Reviewed execution identities

For this decision, a reviewed source identity is an immutable source revision and reviewed build
recipe named by an InferSpec decision or an approved successor. The identity must identify the
source tree and all relevant pinned inputs, including locked Rust dependencies and any reviewed
vendored or submodule source. A locally built adapter is one produced from that identity in the
checkout used for replay; a downloaded, prebuilt, or user-supplied executable is not made trusted
by an executable digest, a filename, or a capsule field.

W1.1b/W1.2 must bind the selected executable bytes and every required native library, runtime
component, and dynamic-loader closure to the reviewed build identity. Immediately before spawn,
W1.2 must verify that the selected launch target is a regular non-symlink file and that the
recorded executable/closure binding remains verifiable and matched. A changed, substituted,
symlinked, missing, or unverifiable component produces a typed no-verdict result before execution.
The implementation must safely bind the verified launch target to the launch operation; this
decision intentionally does not promise a particular operating-system primitive for that race.

W1.2 must use a reviewed identity selection rather than accepting an executable path, command
line, source URL, engine manifest, or build recipe from a fixture or capsule. It may invoke an
adapter only through the existing shell-free runner boundary and its absolute, immutable
`AdapterProgram` invocation. It must not invoke a shell, search `PATH`, or interpret a capsule as
an instruction to execute code. Hashing a user-supplied executable never admits it to the reviewed
set.

The exact reviewed identities and their build provenance remain a later W1.1b obligation. This
record neither treats the paused llama.cpp identity as eligible nor changes D8, its `PAUSE`, or
the distinct stock/instrumented identity rule. The current `Runner` verifies the supplied fixture
and invokes an absolute path, but does not itself establish this source, executable, or dynamic
closure admission; W1.1b/W1.2 must add and test that enforcement above the stable F-08 API.

### Fixture and model-artifact boundary

Eligible fixtures are generated through reviewed InferSpec code and published as the existing
canonical bundle. They contain only the fixed bundle inventory governed by `crates/fixture`:
`manifest.canonical.json`, `model.safetensors`, `config.json`, `tokenizer.json`,
`scenario.canonical.json`, `source-weights.bin`, and `provenance.canonical.json`. The manifest,
canonical control documents, file digests, and `FixtureId` are part of verification; a path outside
that inventory is not an input to replay.

This is deliberately stricter than "a bundle with a valid BLAKE3 digest." W1.1b/W1.2 must be able
to identify the reviewed generator and required provenance for a replayable fixture. Until that is
implemented, a generic `FixtureBundle` is structurally verified data, not sufficient execution
authorization. Replay must not fetch, resolve, mount, or accept arbitrary external model files,
tokenizers, weights, adapter plug-ins, or derived engine artifacts.

### Clean-checkout meaning

For the W1.2 mechanism check and W4.3 acceptance replay, a clean checkout means the reviewed
InferSpec source tree and every required in-repository, vendored, or submodule source has the
recorded immutable identity and no uncommitted or untracked source can influence the build or run.
The local build uses the reviewed toolchain and locked dependency inputs. No unrecorded target,
source, engine, model, configuration, build-product, or build override may influence that result.
A dependency cache is acceptable only when its locked resolution and identity match the recorded
reviewed inputs; otherwise the result is typed unavailable/incomplete rather than permission to
substitute a newer dependency, an ambient build product, or a downloaded engine executable.

This definition does not promise a hermetic build, offline execution, network isolation, or a new
sandbox. It says that a Gate A replay cannot depend on unrecorded machine-local source, executable,
model, cache, configuration, or build override state. W1.1a and W1.1b remain responsible for the
ISA, build, and execution-context pins that this record does not define.

### Environment and credential boundary

For an eligible Gate A replay, W1.2 must make the child environment exact. On Unix it inherits no
variables and receives `TMPDIR`, `TMP`, and `TEMP`; only when the reviewed identity selects the
runner's fixed CPU control does it also receive fixed `RAYON_NUM_THREADS` and
`CANDLE_NUM_THREADS` values. On Windows it receives the same values plus only `SYSTEMROOT`, which
the platform loader requires. Replay must not add a credential, token, secret, parent environment
variable, proxy setting, home-directory model cache, or ambient adapter environment to that
boundary. A required but unavailable value is a typed no-verdict outcome, never a reason to
inherit it.

This prevents environment-variable inheritance only. It does not prevent an eligible child from
accessing the host OS or user identity, keychains or credential stores, readable files, hard-coded
paths, or other credentials already available to that identity. It therefore is not a claim of
network, filesystem, user, credential-store, or host-credential denial.

F-08 provides bounded subprocess containment, not network, filesystem, user, or credential
isolation. Therefore this record does not authorize arbitrary third-party engines, hostile
executables, unreviewed artifact parsers, or arbitrary model artifacts. Admitting any of those
requires the stronger-sandbox decision anticipated by F-08 before implementation or execution.

### Capsule export is data export, not execution authorization

A portable capsule may export digest-identified fixture data after the separately required human
export review. Before export, the materialized `FixtureBundle` and its `FixtureId` must be
verified. On import, the replaying checkout must verify the fixed inventory and exact expected
`FixtureId` before it selects an adapter or executes anything. The runner then reopens and verifies
the private copied bundle immediately before spawn. Any mismatch is a typed no-verdict result.

The transport envelope is non-authoritative metadata around the existing bundle, not a second
bundle format. Importing it does not add an adapter to the reviewed set, approve an executable
embedded beside the data, authorize a path or command carried by the capsule, or relax the
clean-checkout/build requirements. The replaying checkout must independently select and build its
reviewed adapter and then reverify the capsule's fixture bundle.

An exported capsule must not contain credentials, executable payloads, executable paths, shell
commands, URLs used for automatic retrieval, or ambient-environment requirements. Data that is
permitted to travel is not thereby safe to execute.

## Consequences and non-authorization

This decision preserves F-08's containment semantics and narrows only the proof workflow that may
use them. It does not change the canonical fixture format, comparison profile, repeatability gate,
Gate A acceptance items, source identities, capability predicates, or stock/instrumented
classification. Replay verification cannot issue a comparison verdict: where the accepted F-10
preparation reaches its near-tie stage, the current profile remains terminal at
`PolicyUnavailable(NearTie)` until W1.P supplies and accepts its successor.

This decision implements no code and makes no product capability or Gate A acceptance claim.
Completion of accepted W1.0 is only the §5 dependency that permits W1.1a to be scheduled; W1.1b,
W1.2, every later replay/capsule implementation, external adapter, and all verdict work remain
separately gated. In particular, a successful future W1.2 mechanism run is not Gate A item 9,
which remains dependent on W4's reduced stock-build reproducer.

## Rationale

The existing runner deliberately offers process containment and deterministic failure accounting,
not a security sandbox. Treating it as authorization for arbitrary code or artifacts would
contradict F-08 and turn a replay feature into an unreviewed execution surface. A narrow set of
reviewed local identities preserves the useful Gate A question—whether an identified InferSpec
fixture replays through an identified adapter—without making an unsupported security claim.

The split between data identity and execution authorization is essential for clean-checkout replay.
Content addressing lets a maintainer verify that it received the intended fixture. It cannot
establish that a neighboring executable, remote model reference, environment variable, or local
cache is reviewed. Keeping those decisions separate makes a future stronger sandbox an explicit
security change rather than a silent property of the capsule format.

## Evidence basis

- [`f08-runner-containment.md`](f08-runner-containment.md) establishes the current absolute-path,
  shell-free invocation; cleared child environment; private temporary directory; bounded I/O;
  verified fixture copy; and explicit non-sandbox boundary.
- [`crates/runner/src/lib.rs`](../crates/runner/src/lib.rs) implements that boundary: it requires
  an absolute `AdapterProgram`, calls `env_clear`, has no `PATH` lookup, copies the supplied
  fixture into the private run directory, and reopens it through `FixtureBundle::open` before the
  child starts.
- [`crates/fixture/src/lib.rs`](../crates/fixture/src/lib.rs) defines the existing fixed-inventory
  canonical bundle and verifies canonical control documents, regular files, BLAKE3 file digests,
  and the semantic `FixtureId`; it does not establish generator provenance or executable trust.
- [`plan.md`](../plan.md), Revision 5 §3 and §5, requires this decision before replay code and
  explicitly excludes arbitrary executables, artifacts, shells, `PATH`, credentials, and ambient
  environments.

## Required enforcement evidence before W1.2 exit

W1.2 must record executable acceptance evidence rather than relying on this decision alone. At a
minimum, its focused tests and mechanism evidence must show that:

- a reviewed clean-checkout build with a matching executable and required runtime closure can run
  only through the reviewed selection;
- a user-supplied executable, even when supplied with a digest, and a relative path, shell command,
  or `PATH` substitution cannot enter the execution set;
- a substituted, symlinked, modified, missing, or unverifiable executable or required runtime/
  dynamic component is rejected before spawn with a typed no-verdict result;
- an unrecorded target, source, engine, model, configuration, build product, cache resolution, or
  build override cannot silently satisfy clean-checkout verification;
- the child receives exactly the declared environment on each supported platform, does not inherit
  a marker credential/environment variable, and a required undeclared value fails closed;
- a fixture modified before export, after import, or after private copying is rejected at the
  applicable verification boundary; an import with an unexpected file or wrong `FixtureId` is
  rejected before execution;
- capsule metadata containing an executable, path, command, URL, environment requirement, or
  credential is non-authoritative and rejected rather than interpreted; and
- a successful stable, non-tied trusted replay reaches the existing F-10 terminal
  `PolicyUnavailable(NearTie)` outcome when no W1.P successor is available.

These checks prove neither network nor filesystem denial and must not be reported as such. The
existing F-08 hostile-adapter coverage remains required in addition to these trust-admission cases.

## Revisit trigger

Revisit this decision only when Gate A requires a replay subject outside the reviewed local source,
locally built adapter, and generated verified-fixture set; a user-facing workflow needs a broader
artifact source; or a separately reviewed sandbox can enforce the missing network, filesystem,
identity, and credential protections. The revisit must be a successor decision that states the new
threat model, enforcement mechanism, failure behavior, migration, and validation evidence. A
convenient external executable, model, or capsule is not a revisit trigger by itself.

## Migration boundary

The stable F-08 boundary remains `Runner`, `RunnerLimits`, `AdapterProgram`, `RunSuccess`, and
`RunFailure`. Future trusted-replay code may add a narrow reviewed-identity selection and verified
provenance/executable-closure boundary above it, but it must not broaden those runner APIs into a
generic launcher or make capsule contents executable. Existing `FixtureBundle` identity and fixed
inventory remain the only fixture format; a replay bundle is not a second format.

## Owner and date

Owner: InferSpec architect

Date: 2026-07-26
