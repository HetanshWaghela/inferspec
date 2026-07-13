# F-08 runner containment decision

Decision: Use `processkit` 2.2.4 behind the runner's private backend, plus runner-owned protocol,
blob, and temporary-area checks.

Current default: Every adapter invocation uses an absolute executable, immutable arguments, a
cleared environment, a caller-verified `FixtureBundle`, a private run directory, a finite wall
deadline, bounded stdout/stderr, bounded frames, verified bounded blobs, and a monitored
temporary-area ceiling. The runner copies the bundle and re-verifies its exact identity before it
starts the adapter, so a successful run always carries a verified `FixtureId`. Windows inherits
only `SYSTEMROOT`, which is required by the platform loader. `TMPDIR`, `TMP`, and `TEMP` point to
the monitored private run directory on every platform. There is no shell or `PATH` lookup.

Why now: F-08 requires deterministic failure classification and whole-tree teardown on crash,
timeout, output flood, malformed output, and partial output. `processkit` supplies a safe Rust API
for kill-on-drop process groups, Windows Job Objects, Linux cgroup v2, timeouts, and bounded
concurrent output draining. InferSpec retains all scientific protocol and artifact validation.

Evidence supporting it: The hostile adapter acceptance suite covers spawn failure, crash, hang,
descendant teardown, separate stdout/stderr floods, oversized frame declarations, malformed
frames, valid nonterminal events followed by EOF, parent-environment absence, adapter errors,
temporary-file floods, symlink escape attempts, cleanup behavior, hard-memory fail-closed behavior,
verified-fixture mutation before spawn, synchronous use from inside an entered Tokio runtime, and
semantic execution through the F-07 reference adapter implementation.

Exact containment semantics:

- `JobObject` is Windows kernel job containment with kill-on-close.
- `CgroupV2` is Linux kernel cgroup containment.
- `ProcessGroup` is POSIX process-group containment. A descendant that calls `setsid` can escape.
  The mechanism is recorded in every successful run so later evidence cannot hide this weakness.
- A requested hard memory limit runs only with a Job Object or enforceable cgroup v2. Unsupported
  or unenforceable requests return `ContainmentUnavailable` before the adapter starts.
- The temporary-area cap is a runner monitor with a 10 ms sampling interval plus a mandatory final
  scan. It is not a filesystem quota. Each directory entry consumes at least 4 KiB of the same
  `temp_bytes` budget, traversal depth is capped at 64, and monitor cancellation is checked during
  traversal. Crossing any cap terminates the process tree and returns `TempLimit`; metadata or
  special-file ambiguity fails closed.
- Output capture uses `max(stdout_limit, stderr_limit)` as the bounded in-memory backend ceiling,
  then enforces the distinct lower per-stream ceilings before parsing. Raw stdout overflow and
  line-drained stderr overflow remain separately classified.

Security boundary: This is process containment and resource accounting, not a security sandbox.
It does not isolate the network, grant filesystem namespaces, change users, or defend the POSIX
process-group mechanism against `setsid`. Adapter error text is not exposed by the stable runner
failure type. Blob paths are portable relative paths and every intermediate path component is
checked against symlinks before bytes are read. The proof-phase runner is therefore restricted to
trusted adapters and trusted fixture generators; arbitrary external engines or model artifacts
require a separate stronger-sandbox decision before integration.

Dependency and license policy: `processkit` is pinned exactly to 2.2.4 with default features off
and only `limits` enabled. It is hidden behind private runner code so it is replaceable without
changing the runner API. `BSD-3-Clause` is explicitly allowed in `deny.toml` for audited
cross-platform transitive dependencies; `processkit` itself is MIT licensed. The test-only hostile
binary reuses the F-07 adapter library entry point behind the optional `f08-test` feature,
so the generic runner has no adapter-specific production dependency. Focused F-08 tests run with
all features and cannot silently skip the semantic subprocess path.

Dependency risks: `processkit` is an additional async/runtime and OS-containment dependency. Linux
hard limits depend on delegated writable cgroup v2 controllers. POSIX process groups are weaker
than cgroups and Job Objects. Its shared output policy requires InferSpec's explicit per-stream
postchecks. The temporary monitor is polling, so a process can transiently exceed the configured
cap between samples.

Revisit trigger: Replace or upgrade the backend if a supported platform cannot reliably kill and
reap descendants, if processkit changes the fail-closed resource-limit contract, if a temp quota
becomes available through a safe portable API, if the output backend loses exact raw-frame capture,
or if external-engine evidence requires stronger containment. Any upgrade must repeat the hostile
suite on Linux, macOS, and Windows and re-audit licenses and advisories.

Migration boundary: `Runner`, `RunnerLimits`, `AdapterProgram`, `RunSuccess`, and `RunFailure` are
the stable F-08 boundary. Process construction, runtime choice, monitoring, and processkit types are
private.

Owner: InferSpec architect

Date: 2026-07-13
