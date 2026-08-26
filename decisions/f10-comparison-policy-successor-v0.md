# F-10 comparison-policy successor v0 — evidence review and confirmed unavailability

- **Status:** ACCEPTED — the v0 comparison policy remains unavailable; this record reviews the
  collected evidence and confirms that no threshold-bearing policy can be set from it
- **Date:** 2026-08-26
- **Decision owner:** InferSpec architect (delegated)
- **Predecessor:** [`f10-scientific-controls.md`](f10-scientific-controls.md) (Accepted for the
  F-10 proof horizon; near-tie and numerical policies unavailable)
- **Evidence reviewed:** [`wp-04-w1p-v0-collection-transcript.md`](wp-04-w1p-v0-collection-transcript.md)
  (manifest identity `c824a9b45aa0635f4a0ff36826a2b8aece0d15be270b3a66e1c18989b7281378`,
  33 included / 5 excluded, 55 582 canonical bytes)
- **Preregistration:** [`w1-p-comparison-calibration-preregistration.md`](w1-p-comparison-calibration-preregistration.md)
  (Accepted for non-verdict evidence collection)
- **Scope:** the disposition of the F-10 near-tie and numerical comparison policies after the
  W1.P v0 calibration evidence collection; the unblock condition for a threshold-bearing policy;
  and what WP-07 may build under the confirmed-unavailable policy

## 1. Decision

The v0 comparison profile
(`spec/profiles/v0-comparison-policy.json`, identity
`66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c`)
remains the production artifact. Its near-tie and numerical policies remain `unavailable`. The
production `Comparator` remains fail-closed and terminal at `PolicyUnavailable(NearTie)` for
every stable, non-exact-tie case. No production tolerance constructor, threshold field, or
numerical-comparison verdict type is introduced or authorized by this record.

This is a **reviewed confirmation of unavailability**, not a pre-evidence placeholder. The
predecessor F-10 record declared both policies unavailable *before* evidence; this record reviews
the collected W1.P v0 evidence and determines that the evidence **cannot** ground a
threshold-bearing policy. The policy is unavailable because the data required to set it does not
exist, not because it has not yet been considered.

## 2. Evidence reviewed

The W1.P v0 calibration roster (38 preregistered slots) was collected against the real scalar
reference adapter. The transcript records:

| Stage | F-10 preparation step | Evidence | Result |
|---|---|---|---|
| 1 | same-engine repeatability | 12 same-engine empirical slots, 3 serialized runs each | **Pass** — bit-identical `RunId` across all repetitions; the scalar reference is deterministic; same-engine noise floor is zero |
| 2 | exact top-logit tie classification | 3 constructed exact-tie controls (all-equal, nonadjacent maxima, signed-zero maxima) | **Pass** — deterministic lowest-ID winner; classification mechanics verified through the real canonical identity builders |
| 3 | reviewed near-tie policy | 6 constructed near-tie controls (2 families × 3 ULP gaps: 1, 4, 256) | **Mechanics only** — the ULP ladder samples representable separations; it is not a boundary and no point is labeled safe or unsafe |
| 4 | reviewed numerical comparison policy | clean cross-implementation controls (5 slots, ordinals 33–37) | **No cross-engine evidence** — all 5 excluded with `UnavailableProvenance` (Candle candidate adapter unbuildable on the aarch64 host); zero cross-engine divergence measured |

The artifact was independently re-parsed, roster-validated, and identity-pinned. The five
exclusions are typed and structural. This record **accepts the WP-04 evidence** as valid
non-verdict calibration evidence.

## 3. Why a threshold-bearing policy cannot be set

A near-tie or numerical comparison policy is a statement about how much cross-engine divergence is
too much to support a token-level accusation. Setting it requires cross-engine divergence data.
The collected evidence contains none:

- **No cross-engine divergence was measured.** The five clean-cross-implementation slots — the
  only arms that would show actual reference-vs-Candle separation — are all excluded because the
  Candle stock adapter does not build on this host (aarch64 fullfp16 assembler error). The same-
  engine and same-compute-path arms are exact self-comparisons (zero divergence by construction);
  they bound the *same-engine* noise floor, not the cross-engine one.
- **The ULP ladder is not a boundary.** The W1.P preregistration fixes this explicitly: "The ULP
  ladder samples representable separations; it is not a proposed near-tie boundary and no point is
  labeled safe or unsafe. Existing private test thresholds are not calibration values." The 1, 4,
  and 256 ULP constructed separations are descriptive mechanics, not data from which a threshold
  can be derived.
- **The dtype asymmetry is unresolved.** The scalar reference is f64 (R10 promoted from fp32
  source); the Candle stock is f32. Cross-engine divergence is expected at the f32 rounding level
  and a near-tie threshold would have to account for it. That accounting requires actual
  cross-engine measurements, which do not exist. Inferring a threshold from the same-engine noise
  floor (zero) or from a constructed ULP ladder would invent a tolerance, which the governing
  invariants forbid and which F-10 exists to prevent ("must not invent a global epsilon or infer
  tolerance from a passing fixture").
- **The comparability identity is deferred.** F-10 defers a frozen cross-engine
  workload/comparability identity with the numerical policy; it cannot be inferred here. A
  numerical policy requires both the near-tie policy and that identity.

There is no parameter in the collected evidence from which a near-tie or numerical threshold can
be *derived* (as opposed to *invented*). The same-engine noise floor is zero, the cross-engine
divergence is unmeasured, and the ULP ladder is explicitly not a boundary. The decision is
therefore forced by the evidence: the policy remains unavailable.

## 4. Unblock condition for a threshold-bearing policy

A future successor record may propose a near-tie or numerical policy only after **all** of:

1. a buildable second engine (the Candle stock adapter with a fixed aarch64 fullfp16 build, or an
   alternative admitted candidate) that produces recorded build, executable, and execution-closure
   identities;
2. actual cross-engine divergence measurements from the clean-cross-implementation arms (the five
   excluded slots promoted from `UnavailableProvenance` to collected); and
3. for a numerical policy, a separately accepted frozen cross-engine comparability identity.

Until then, only the exact-equality relation (R7 lowest-ID rule) and the exact-tie exclusion are
available production comparison outcomes. An engine result whose winning margin is within an
unresolved or near-tie region cannot support a token-level accusation.

## 5. What WP-07 may build under this policy

WP-07 (policy-bound result and campaign schemas) may now build the **policy-bound result
typestate** with `PolicyUnavailable` as the terminal production outcome:

- the closed `ComparisonResult` carrier with the exact-tie exclusion and the typed
  `PolicyUnavailable { NearTie | NumericComparison }` no-verdict as the only production
  non-exact-tie outcomes;
- a **typed hole** for the future threshold-bearing policy (e.g. an opaque/injected policy
  identity slot, mirroring the WP-10 reducer's injected `ReducePredicate`), so the carrier is
  structurally ready for a successor without encoding a threshold now;
- the campaign-manifest binding schema with the comparison `ProfileId` pinned to the frozen v0
  unavailable-profile identity.

WP-07 may **not** build: a `NearTieResolved`/`NumericalCompared` verdict constructor, any
threshold or tolerance field, or any regime encoding that distinguishes shared-compute-path
exact equality from different-implementation near-tie/numerical comparison. Those are the
threshold-bearing policy's output and remain absent until the unblock condition in §4 is met.

## 6. Invariants preserved

- No tolerance, threshold, or identity is invented. The policy is unavailable because the data
  to set it does not exist.
- `unavailable` never matches `unavailable`: two unavailable provenances remain a typed
  `UnavailableProvenance` exclusion, never equivalence.
- The comparison profile v0 identity is unchanged; no new canonical artifact is published (the
  F-10 migration boundary requires a new artifact to *change* policy; the policy is unchanged).
- `SQNR`, margin-to-flip, and top-k remain descriptive only; no metric may suppress a token
  difference or authorize a production policy.
- `ExecutionContextId` remains a same-engine repetition identity, not a cross-engine comparability
  identity.
- Canonical serialization remains strict RFC-8785.

## 7. Relationship to the blocked work-package chain

This record accepts the WP-04 evidence and confirms the F-10 policy disposition. It unblocks:

- **WP-07** — to build the `PolicyUnavailable`-terminal policy-bound result typestate and the
  campaign-manifest binding schema per §5 (with the threshold-bearing verdict types left as a
  typed hole).
- **WP-08** — to build campaign driver scaffolding against the unavailable-policy typestate.

It does **not** unblock:

- **WP-05 / W3.0 clean pair (acceptance)** — the pair is now **executable** (see
  [`f10-keystone-unbuild-recorded-divergence-v0.md`](f10-keystone-unbuild-recorded-divergence-v0.md):
  both adapters build and the 5 clean-cross slots record `relation: different`). Full
  *acceptance* of the pair still requires fixing the stubbed build/closure-identity capture
  (unblock record §4) so §4 item 1 is fully satisfied. The pair is no longer blocked on
  buildability; it is blocked on real per-adapter provenance.
- **W4.0 reduction target** — a separate decision (select a seeded-fault reduction target whose
  failure survives the stock observation path). Under the unavailable policy, "survives the stock
  observation path" can only mean "produces a different exact `RunId` from the stock" (the only
  available relation); a near-tie-resolved divergence is not available. W4.0 may proceed against
  the exact-equality relation and now has a real divergent candidate to test against, but remains
  its own decision.
- **WP-09** — requires WP-05 (a buildable second engine with real provenance) and WP-07.
- **WP-10 real predicate / WP-11 / WP-12** — transitively blocked on W4.0.

## 8. Revisit trigger

Revisit this record when a buildable second engine produces recorded cross-engine divergence from
the clean-cross-implementation arms, or when a separately reviewed sandbox authorizes a broader
artifact source. A convenient second engine is not a revisit trigger by itself; the divergence
data is.

**Revisit occurred 2026-08-27** — see [`f10-keystone-unbuild-recorded-divergence-v0.md`](f10-keystone-unbuild-recorded-divergence-v0.md).
The Candle stock CPU/f32 adapter is now buildable on aarch64 (accepted build exception) and
records `relation: different` on all five clean-cross slots (33–37, seeds 0–4), with real
per-adapter run-ids and finite descriptive metrics. The divergence data (§4 item 2) is satisfied.
The build/closure-identity capture (§4 item 1) is only **partially** satisfied: the executor
still stubs `build.digest` and `execution_context_digest` with constant placeholders (tracked
defect in the unblock record §4). A threshold-bearing successor still needs item 1 fully
satisfied (real per-adapter build/closure identities) plus item 3 (a separately accepted frozen
cross-engine comparability identity).

## 9. Evidence basis

- [`f10-scientific-controls.md`](f10-scientific-controls.md) — F-10 preparation order and the
  unavailable v0 profile.
- [`w1-p-comparison-calibration-preregistration.md`](w1-p-comparison-calibration-preregistration.md)
  — the fixed roster, the ULP-ladder-is-not-a-boundary clause, and the sequencing that authorizes
  a successor only after roster review.
- [`wp-04-w1p-v0-collection-transcript.md`](wp-04-w1p-v0-collection-transcript.md) — the collected
  evidence (33 included, 5 typed `UnavailableProvenance` exclusions).
- [`v0-mathematical-profile.md`](v0-mathematical-profile.md) — "Engine comparison tolerances are
  not defined by this record"; deferred comparison policy; R7/R10 exact-equality relation.
- [`prior-art-numerics-tooling.md`](prior-art-numerics-tooling.md) — tolerances bind to local
  dtype/device/kernel context, not a universal threshold.

Owner: InferSpec architect (delegated)

Date: 2026-08-26
