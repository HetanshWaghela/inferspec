# F-10 repeatability, tie, and comparison controls

- **Status:** Accepted for the F-10 proof horizon
- **Profile:** immutable `spec/VERSION` v0
- **Comparison artifact:** `spec/profiles/v0-comparison-policy.json`
- **Decision owner:** InferSpec architect
- **Scope:** repeatability, exact top-logit ties, and fail-closed comparison preparation only

## Preparation order

Scientific comparison preparation is strictly ordered:

1. same-engine repeatability;
2. exact top-logit tie classification;
3. reviewed near-tie policy;
4. reviewed numerical comparison policy.

The first failed or unavailable stage is terminal. A nondeterministic run cannot produce stable
evidence. An exact tie is excluded before either policy is consulted. The committed profile marks
both policies unavailable, so an otherwise stable, non-exact-tie case stops at
`PolicyUnavailable(NearTie)`. It cannot reach token-level comparison or an engine accusation.

## Repeatability semantics

A repeatability probe requires at least two normalized runs. Every repetition must have the same
`ExecutionContextId`; a mismatch is invalid probe input, not noise. This identity is used only for
same-engine repetition. It is not a cross-engine workload or comparability identity.

Within one execution context, the probe compares exact `RunId` values. F-09 derives `RunId` from
the committed tokens, semantic state availability/value, canonical observation coordinates,
shapes, and each binary64 value's exact bits. Consequently, `+0.0` to `-0.0` output variation is
self-noise even though numeric equality treats them as equal at the tie gate.

A stable result returns an opaque `StableRepeatability` value with no public constructor.
Downstream preparation requires this value, so one-sample, context-mismatched, and nondeterministic
inputs cannot bypass repeatability. Nondeterministic results expose only the execution-context
identity, total run count, and permutation-stable distinct output-identity count. Raw values are
not exposed.

This design assumes the already accepted F-09 invariant that a normalized output change changes
`RunId`, subject to the repository's domain-separated BLAKE3 identity model.

## Exact tie semantics

The classifier reads only the mandatory `FinalLogits` observation at the final evaluated position.
It does not require filtered logits, hidden-state hooks, or semantic KV-state hooks.

Every final logit must be finite and the vector must be nonempty. Defensive violations fail closed.
The greatest value is selected by numeric IEEE-754 comparison. All token IDs whose values are
numerically equal to that greatest value form the exact tie set. Therefore `+0.0 == -0.0` at this
stage. Token IDs are visited in ascending order, and the deterministic v0 winner is the lowest tied
ID. All-equal and nonadjacent equal maxima follow the same rule.

Bit-exact repeatability and numeric tie equality are intentionally different relations. The former
detects output variation; the latter implements the frozen greedy semantics.

## Comparison profile and identity

The committed artifact is strict RFC 8785 canonical JSON with no trailing newline:

```json
{"comparison_policy":{"near_tie":{"status":"unavailable"},"numeric":{"status":"unavailable"}},"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}
```

The production loader accepts only those exact bytes. Whitespace, reordered or duplicate keys,
unknown keys, missing fields, changed schema/version/profile, and tolerance or threshold keys are
rejected. `ComparisonProfile` has no public field constructor. Its typed `ProfileId` is derived from
the exact canonical bytes under the existing `inferspec profile identity v1` domain. The frozen
identity is `66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c`.

Production `Comparator` construction accepts only a successfully loaded profile. There is no
production tolerance constructor, feature, or policy override. Boundary mechanics for inclusive
near-tie and numerical limits exist only under `cfg(test)` and are absent from the production
public API. Each private synthetic boundary is tested immediately below, exactly at, and one
representable binary64 value above the boundary. These tests verify ordering and inclusive
mechanics without ratifying any numerical value.

## Outcomes and accusation boundary

F-10 measures evidence and excludes unsafe comparisons. It does not produce `SUSPECT_ENGINE`, a
bug report, or any publication classification. Its production outcomes are limited to exact-tie
exclusion, unavailable policy, or a typed input failure. Any future numerical policy must be a new
architect-reviewed canonical artifact and must preserve the repeatability and tie gates.

No `ExecutionContextId` equality is required across engines in this skeleton. A separate reviewed
workload/comparability identity is deferred with the numerical policy rather than inferred here.

## Assumptions and unresolved policy

- F-09 normalization has already validated mandatory final logits, finite values, canonical
  coordinates, and exact run identity. F-10 still checks finite/nonempty final logits defensively.
- `RunId` and `ProfileId` collision resistance rely on the repository's domain-separated BLAKE3
  identity decision.
- Near-tie classification is unavailable. No margin is declared safe.
- Numerical comparison is unavailable. No absolute, relative, ULP, or mixed tolerance is implied.
- A unique exact maximum is not evidence that a result is safely separated from a near tie.
- Test-only boundary values are mechanics tests, not scientific defaults.

## Evidence basis

Repository decisions are normative. External sources support the interpretation but cannot change
v0:

- [InferSpec v0 mathematical profile](v0-mathematical-profile.md), especially R7, R9, R10, and
  deferred comparison policy
- [InferSpec F-09 observation ABI](f09-observation-abi.md)
- [IEEE Standard for Floating-Point Arithmetic](https://standards.ieee.org/ieee/754/6210/)
- [RFC 8785 JSON Canonicalization Scheme](https://www.rfc-editor.org/rfc/rfc8785)
- [BLAKE3 specification](https://github.com/BLAKE3-team/BLAKE3-specs/blob/master/blake3.pdf)
- [Rust `f64` primitive documentation](https://doc.rust-lang.org/std/primitive.f64.html)

## Acceptance evidence to record

Focused acceptance covers insufficient and permuted repetitions, context mismatch, jitter, signed
zero output variation, distinct-output counts, all-equal and nonadjacent maxima, numeric signed-zero
ties, final-logits-only evidence, non-finite fail-closed behavior, strict profile rejection, exact
profile identity, preparation ordering, and test-only inclusive boundary mechanics.

No external engine is integrated or selected by this decision.

## Decision maintenance

Revisit trigger: The architect reviews measured same-engine noise and approves a canonical
near-tie or numerical policy, or cross-engine evidence requires a frozen comparability identity.

Migration boundary: Publish a new exact canonical comparison artifact and loader path. Do not add
a production tolerance constructor, reinterpret the current unavailable policy, or change existing
profile and run identities silently.

Owner: InferSpec architect

Date: 2026-07-13
