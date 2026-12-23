# W1.P comparison-calibration preregistration v0

- **Status:** ACCEPTED for non-verdict evidence collection
- **Date:** 2026-08-24
- **Owner:** InferSpec architect
- **Scope:** the calibration roster, identities, exclusions, and canonical descriptive artifact
  that must precede any F-10 comparison-policy successor
- **Nonclaim:** this record selects no threshold or tolerance, authorizes no comparison verdict,
  and does not make an unavailable execution identity admissible

## 1. Decision

InferSpec will collect a fixed five-arm calibration record before proposing a W1.P comparison
policy. The record describes exact run identities, constructed controls, exclusions, and
policy-inert metrics. It cannot encode a threshold, tolerance, equivalence judgment, pass/fail,
conformance result, or suspect-engine label.

The committed `inferspec.comparison-profile` v0 remains unchanged and terminal at
`PolicyUnavailable(NearTie)`. Loading or constructing calibration evidence cannot construct a
`ComparisonProfile`, `StableRepeatability`, `Comparator`, or production verdict.

## 2. Fixed roster

No seed, vector, repetition count, or inclusion rule may be changed after observing results.

### 2.1 Same-engine empirical repeatability

- generator: reviewed `seeded_choice_sequence` generation version 0;
- RNG: `rand_chacha::ChaCha8Rng` crate 0.9.0;
- clean generated fixtures only;
- seeds: zero through seven inclusive, then `42`, `123`, `999`, and
  `18446744073709551615`, in that order;
- implementation: scalar reference adapter
  `inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats`;
- repetitions: three fresh, serialized subprocess runs per fixture;
- required observation: finite normalized final logits plus the complete normalized run identity;
- resource policy: one adapter process at a time, one CPU thread where supported, four-second wall
  time, 128 KiB stdout, 32 KiB stderr, 32 KiB control frames, 4 MiB blobs, and 4 MiB temporary
  storage.

This arm is runnable as descriptive evidence with the existing runner. It is not trusted replay
and does not establish cross-build or cross-engine comparability.

### 2.2 Same-compute-path build/control

Use the same twelve empirical workloads and three repetitions per cell. The two cells must have
separately captured source tree, lockfile, compiler, flags, executable, native-library, loader,
dispatch, and floating-point identities, plus one reviewed common compute-path identity.

This arm is blocked while either build identity or recursive execution closure is unavailable.
`ExecutionContextId` must not be substituted for the common compute-path identity.

The common identity type is `ComparisonComputePathId`, derived with BLAKE3 context
`inferspec comparison compute-path identity v1` from one canonical v0 record. That record binds the
common workload identity, implementation/adapter/evaluator IDs, reviewed execution-profile ID,
target, requested ISA, backend, device, dtype, dispatch requirements, floating-point requirements,
and logical observation path. It deliberately excludes build-specific source, tool, binary, and
closure measurements so independently captured cells can share it. Each cell must still satisfy
the complete W1.1b recorded provenance and recursive-closure contract; the common identity neither
summarizes nor relaxes those admission requirements.

There is exactly one `ComparisonComputePathId` per empirical workload pair: both build/control
cells for that workload carry the same ID, giving twelve IDs for this arm. The non-workload path
fields are identical across all twelve IDs; only the bound workload identity changes. An ID is
never shared between different workloads or between unrelated cell pairs.

### 2.3 Constructed exact-tie mechanics controls

The fixed vectors are:

1. all-equal `[1.0, 1.0, 1.0]`;
2. nonadjacent maxima `[2.0, 0.0, 2.0, 1.0]`;
3. signed-zero maxima `[+0.0, -0.0, -1.0]`.

Each vector is represented by exact binary64 bits, evaluated twice, and classified with the
existing exact-top-tie implementation. The lowest tied token ID is the deterministic winner.
These are mechanics controls, not observations about an adapter workload.

### 2.4 Constructed near-tie mechanics controls

Use two three-token families with exact binary64 construction:

- top value `1.0`, runner-up values the immediately preceding representable value, four ULPs
  below, and 256 ULPs below; third value `0.0`;
- the same gaps after swapping token IDs zero and one.

Every vector is evaluated twice. The record retains exact value bits, winner and runner-up IDs,
and the computed margin. The ULP ladder samples representable separations; it is not a proposed
near-tie boundary and no point is labeled safe or unsafe. Existing private test thresholds are not
calibration values.

### 2.5 Clean cross-implementation control

Use clean generated seeds zero through four inclusive, three serialized runs each through the
scalar reference and the stock Candle CPU/f32 adapter, only after both implementations have
recorded build/execution identities and a reviewed common workload identity. The reference subject
is evaluator/adapter ID
`inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats` under reviewed profile
`reference.scalar.v0`. The Candle subject is Candle 0.11.0 from the checked-in isolated lockfile,
adapter ID `inferspec.candle-0_11_0-stock-cpu.v1`, evaluator ID
`candle.llama-0_11_0-stock-f32.v1`, and reviewed profile `candle.apple-aarch64.v0` with its fixed
locked Apple AArch64 build request. The exact future source tree, build, executable, and closure
identities must be freshly recorded; the historical `b815fe4b549cbdac2ded3cf0bdf1c24ccb22015a`
spike is scope evidence, not a substitute for those identities. Candidate IDs remain distinct.

This arm is blocked today. An unavailable Candle or reference execution identity is a typed
exclusion, not a numerical result. Identical outputs would be an exact descriptive relation, not
proof of equivalence; different outputs would not identify which implementation is wrong.

## 3. Identity boundary

`ExecutionContextId` remains a same-engine repetition identity. The calibration layer introduces a
separate domain-separated workload identity.

An empirical workload identity binds:

- reviewed generator family/version and RNG identity;
- full-range seed and exact choice-sequence digest;
- `FixtureId` and canonical scenario digest; and
- immutable comparison `ProfileId`.

A constructed-control workload identity instead binds a bounded control identifier, exact vector
artifact digest, vector length, and `ProfileId`. Constructed and empirical identities use distinct
closed source variants and cannot collide by reinterpretation.

Workload identity uses the BLAKE3 derive-key context
`inferspec comparison workload identity v1`. The complete calibration artifact uses
`inferspec comparison calibration identity v1`. Neither identity is a comparison-policy identity.

Implementation identifiers are bounded ASCII identifiers, never paths or commands. A subject also
records its execution-context digest, run IDs, and a build identity that is either recorded or
typed unavailable. Pair arms require recorded build identities. Unavailable never matches
unavailable.

## 4. Canonical artifact contract

The v0 artifact schema is `inferspec.comparison-calibration`, schema and calibration version zero.
Its canonical input is bounded to 16 MiB before parsing. It contains one to 4,096 entries in
consecutive ordinal order. Each entry has one closed arm:

- `same_engine_repetition`;
- `same_compute_path_control`;
- `exact_tie_control`;
- `constructed_near_tie_control`;
- `clean_cross_implementation_control`; or
- `excluded`, which names the intended arm and one closed reason.

Closed exclusion reasons are insufficient runs, context mismatch, workload mismatch, compute-path
mismatch, missing/empty/nonfinite final logits, vector-length mismatch, unsupported observation,
nondeterministic repetition, invalid input, timeout, resource exhaustion, adapter failure, and
unavailable provenance. Free-form exception text is not identity-bearing evidence.

All integers whose host width could vary use fixed-width Rust types; full-range `u64` values use
canonical decimal strings of at most 20 digits on the wire. Exact binary64 values use exactly
sixteen lowercase hex digits and must decode to finite values. JSON NaN and infinity are never
used. Norms use only `finite` or `overflow`; SQNR uses only `finite`, `positive_infinity`,
`negative_infinity`, or `undefined`, matching the existing metric API exactly. Top-k evidence
stores exact token lists and integer overlap/same-rank counts, never only a rounded fraction.

Metric pairing is fixed before collection. A same-engine entry uses its first retained run as the
source/left vector and its second retained run as the candidate/right vector; every retained run
still contributes to the distinct-output count. A pair arm first requires exact repeatability on
each side, then uses the first retained run from the left subject and the first retained run from
the right subject. SQNR orientation is always left/source to right/candidate. The bundle retains
both source and residual norms, SQNR, each side's independently computed margin-to-flip, and top-k
lists/counts with `k = min(5, vector length)`. No run pair, source orientation, or `k` may be chosen
after observing values.

Every empirical repetition contains two to 128 run IDs with one execution-context digest. The
distinct-output count is derived from those IDs. Pair relations are derived from exact `RunId`
equality and use only `exact_equal` or `different`; the artifact cannot say `equivalent`.

Exact-tie token IDs are strictly increasing, unique, and contain at least two entries; the winner
is the first ID. Constructed near-tie values are finite, winner/runner-up IDs are distinct and in
range, and the retained margin must equal the exact binary64 top-minus-runner-up calculation.

Every bounded ASCII identifier contains one to 128 bytes. A retained exact vector and an exact-tie
token list each contain two to 4,096 elements. Top-k uses `1 <= k <= 4,096`, with exactly `k`
unique token IDs per side. Across one artifact there are at most 131,072 retained run IDs, 524,288
exact binary64 values, and 524,288 retained token IDs. These semantic limits apply in addition to
the 16 MiB canonical-input cap and are checked before any derived-metric work.

Strict canonical parsing rejects malformed, duplicate, reordered, unknown, missing, null, or
noncanonical fields; invalid digests/bit strings; nonconsecutive ordinals; oversized collections;
and every class-specific invariant violation. The artifact identity is computed from validated
canonical bytes and is not embedded in its own digest input.

## 5. Inclusion and exclusion

Empirical records require a schema-valid fixture, successful bounded runner transport, matching
fixture identity, complete normalization, one common execution context within a repetition cell,
and finite nonempty final logits. Infrastructure and provenance failures are excluded under their
exact typed reason. They are never counted as numerical noise or silently dropped.

Metrics are descriptive only: exact relation, exact tie membership, margin-to-flip, source-oriented
SQNR with explicit boundary states, and deterministic top-k rank/overlap counts. No metric may
suppress a token difference, choose a denominator after the run, or authorize a production policy.

Raw run/observation artifacts remain outside Git and are referenced by content identity. The
canonical calibration manifest, collection code, exact command, aggregate identity, and result
record may be committed after the preregistered run.

## 6. Sequencing

1. Land the strict canonical schema and constructor/parser tests.
2. Add an oracle-side builder that derives claims from normalized runs and existing metric APIs;
   do not accept caller-authored tie, relation, or metric values where they can be computed.
3. Run the fixed same-engine arm and retain exact external artifacts.
4. Keep the two blocked pair arms as typed exclusions until their prerequisites exist.
5. Only after the complete roster is reviewed may a separate successor propose comparison policy.

This decision authorizes steps 1 through 3 only. It does not authorize W2.3 verdict types, W1.3
reports, W2.5 detection rates, or any Gate A acceptance claim.

## 7. Evidence basis

- [`f10-scientific-controls.md`](f10-scientific-controls.md) fixes repeatability and exact ties
  before unavailable near-tie/numerical policy.
- [`prior-art-numerics-tooling.md`](prior-art-numerics-tooling.md) shows that current projects bind
  tolerances to local dtype/device/kernel contexts rather than supplying a universal threshold.
- [`w1-1b-verified-execution-provenance.md`](w1-1b-verified-execution-provenance.md) records why
  unavailable execution identities remain unavailable.
- [`../plan.md`](../plan.md) W1.P requires preregistration and a separate comparability identity
  before a policy successor.

Revisit this record only before evidence collection if an exact roster entry is structurally
unexecutable, or after collection if the evidence demonstrates that a named arm cannot answer its
preregistered question. A disappointing result is not a reason to change the roster.
