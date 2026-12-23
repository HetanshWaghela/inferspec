# Negative-control alert interpretation — DRAFT (frames the decision, does not make it)

- **Status:** DRAFT — NOT accepted. This record frames the interpretation of "very low
  unresolved negative-control alert rate" required by `plan.md` §6 stop-condition; it does not fix
  a value and does not select an interpretation. The value cannot be fixed without measured
  false-positive data, which does not exist yet (no buildable second engine → no W3.0 clean pair
  → no W3.3 negative-control campaign → no measured unresolved rate). Fixing a number now would
  invent a tolerance, which the governing F-10 successor principle forbids.
- **Date:** 2026-08-26
- **Decision owner:** InferSpec architect (delegated) — the architect must choose the
  interpretation (and, for interpretation (b), the bound) in an ACCEPTED successor record before
  results are seen.
- **Predecessor:** [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md)
  (ACCEPTED — v0 comparison policy unavailable; threshold-bearing policy cannot be set without
  measured cross-engine divergence)
- **Subordinate to:** [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md)
  (the unavailable policy under whose typestate the campaign runs)
- **Scope:** the meaning of "very low" in the Gate A stop-condition phrase "very low unresolved
  negative-control alert rate" (`plan.md` §6, lines 688–691); the candidate interpretations, the
  evidence each requires, and the prerequisites to fixing the decision. This record sets NO
  numerical value and selects NO interpretation.

## 1. Why this is a DRAFT

The Gate A stop-condition requires "reliable seeded-fault detection and a very low unresolved
negative-control alert rate" (`plan.md` §6, lines 688–691). The phrase "very low" must be
"interpreted in the accepted comparison policy/campaign record before results are seen, not
after" (`plan.md` §6, line 691).

The value cannot be fixed now because the evidence to fix it does not exist:

- The F-10 unblock condition is unmet: there is no buildable second engine with recorded
  cross-engine divergence
  ([`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) §4).
- No W3.0 clean pair has been executed (the pair is named but the Candle adapter is unbuildable;
  see F-10 successor §7).
- No W3.3 negative-control campaign has been run (`plan.md` §W3.3, lines 525–535).
- No measured unresolved (false-positive) rate exists.

Setting a number now — say "very low" = "≤ 1%" or "≤ 0 unresolved" — would be a threshold set
without evidence. Per the F-10 successor principle
([`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) §3), inferring a
tolerance from a passing fixture, a same-engine noise floor, or an unmeasured expectation is
"inventing a tolerance," the most forbidden act. This DRAFT therefore frames the decision
without making it.

## 2. What "an unresolved negative-control alert" IS

Grounded in the existing typed definitions:

- A **clean (no-fault) case** is a campaign entry with `FaultAssignment::CleanControl` and no
  seeded fault (`crates/campaign/src/case_result.rs`, `PerCaseResult.fault_assignment`).
- An **unresolved** clean control is one the observation path reports as a divergence it cannot
  resolve. The driver records this as `PerCaseResult.unresolved = true` for a clean control whose
  executor double flagged a difference (`crates/campaign/src/driver.rs`, the `CleanControl` arm of
  `per_case_result`). This is a **descriptive bool**, not a verdict.
- Under the unavailable v0 comparison policy, the comparison outcome for such a case is a typed
  `PolicyUnavailable { NearTie }` (or an `ExcludedExactTie`), **never a verdict**. The
  `ComparisonPreparation` typestate (`establish_repeatability` → `clear_exact_tie` →
  `near_tie_unavailable`) terminates at `PolicyUnavailable`; the verdict variants are sealed
  (`crates/campaign/src/driver.rs`).
- So an "unresolved negative-control alert" is: a clean case for which the preparation typestate
  yields a `PolicyUnavailable`/exclusion AND the executor reports a divergence — a typed
  no-verdict on a clean case, **not** an accusation and **not** a pass.

The driver records `unresolved` counts per clean control and aggregates them into
`PerClassAggregate.unresolved` with a fixed denominator
(`crates/campaign/src/case_result.rs`). There is no rate field; a reviewer computes any rate
from the raw count and the fixed denominator.

## 3. What "very low" must mean — the parameter space, not a value

This section lays out the candidate interpretations and the EVIDENCE each requires. **This
record does not pick one.** Selecting the interpretation is the human-gated decision (§4).

### (a) Strict zero

- **Meaning:** "very low" = zero unresolved clean cases. Any `PerClassAggregate.unresolved > 0`
  for the clean control fails the gate.
- **Evidence requirement:** none beyond the W3.3 campaign result — it is a literal, not a derived
  bound.
- **Risk:** any single environmental false positive (e.g. a transient scheduler/cache effect on
  the reference host) fails the gate; may be unachievable on noisy hardware. The W3.3 text
  already routes any nonzero result to "oracle/reference repair" rather than policy loosening
  (`plan.md` line 535), which is consistent with this interpretation.
- **Note:** this is the strongest interpretation and matches W3.3's "zero unresolved divergences
  required by item 4" (`plan.md` line 533). It sets no invented number.

### (b) A measured bound from a preregistered quiet-host campaign

- **Meaning:** "very low" = a rate bound (e.g. "unresolved clean cases ≤ f(denominator)") derived
  from a measured clean-host false-positive distribution.
- **Evidence requirement:** a measured clean-campaign false-positive distribution on the
  reference hardware, collected BEFORE the faulted-campaign results are seen. The bound must be
  set from that distribution in a reviewed preregistration, not chosen after seeing the faulted
  campaign.
- **Risk:** this interpretation (i) requires the F-10 unblock condition (a buildable second
  engine with recorded cross-engine divergence) AND (ii) requires a separate quiet-host
  measurement campaign. The bound is a threshold and inherits the "invented tolerance" hazard if
  it is not derived from a reviewed false-positive distribution — setting "very low = ≤ N%" from
  intuition would re-invent the very tolerance F-10 forbids.

### (c) A typed-exclusion-bound interpretation

- **Meaning:** "very low" = every unresolved clean case must be EXPLAINABLE as a typed exclusion
  (`UnavailableProvenance`, `FixtureChanged`, etc.); no unresolved clean case may be an
  unexplained divergence. The gate is qualitative: an unexplained unresolved clean case fails
  it, regardless of count.
- **Evidence requirement:** a closed mapping of clean-case unresolved reasons, mirroring the
  WP-03 closed mappings (`executor_to_reason` / `derivation_to_reason` in
  `crates/cli/src/calibration.rs`). Each unresolved clean case must reduce to a typed reason; an
  unmapped reason fails the gate.
- **Risk:** this is a qualitative bound, not a quantitative one; a single unexplained unresolved
  clean case fails the gate even if the count is "low." It requires the closed reason mapping to
  exist and to cover every observed clean-case failure mode.

## 4. Why the decision is human-gated

- It must be fixed in an **ACCEPTED** comparison policy/campaign record **before results are
  seen** (`plan.md` §6, line 690; `GATE_A_EXECUTION_PLAN.md` line 633: "The negative-control
  alert interpretation was fixed before observing results").
- It sets a threshold or tolerance; per the F-10 successor principle, thresholds require
  evidence ([`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) §3).
- The evidence (a measured false-positive rate) does not exist because the buildable second
  engine is not available (F-10 unblock condition unmet,
  [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) §4).
- Therefore the **architect** must choose the interpretation and, for interpretation (b), the
  bound, in an ACCEPTED successor record. This DRAFT cannot and does not do that.

## 5. Prerequisites to fixing it

Before this DRAFT may be promoted to ACCEPTED with a chosen interpretation, the following must
hold:

1. **F-10 unblock condition met** — a buildable second engine (fixed Candle aarch64 fullfp16
   build or an admitted alternative candidate) producing recorded build, executable, and
   execution-closure identities, AND recorded cross-engine divergence from the
   clean-cross-implementation arms
   ([`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) §4).
2. **W3.0 clean pair executed** — the two-clean-reference pair run and its zero-unresolved
   result recorded (`plan.md` §W3.3, line 533).
3. **W3.3 negative-control campaign run on a preregistered quiet host** — same corpus and
   comparability identity, same-engine repeatability first, no seeded faults, exact
   unresolved-divergence denominator and result (`plan.md` §W3.3, lines 527–535).
4. **The measured unresolved rate is available** — for interpretation (b) only, a measured
   false-positive distribution must exist so the bound is derived, not invented.

For interpretation (a) or (c), only prerequisites (1)–(2) are strictly required, since neither
sets a numerical bound: (a) is a literal zero and (c) is a qualitative exclusion closure.
Prerequisite (3) is still needed to exercise the gate, but no number is fixed.

## 6. Revisit trigger

Promote this DRAFT to ACCEPTED with the chosen interpretation when:

- the F-10 unblock condition is met (recorded cross-engine divergence from a buildable second
  engine), AND
- a W3.3 negative-control campaign has been run.

Until then, **WP-08's full detection/localization evidence (`plan.md` §6 rows 5 and 6) cannot
be declared Gate-A-complete**, even though the WP-08a driver scaffold exists. The scaffold
records `unresolved` counts; it does not interpret them.

## 7. Relationship to existing records

- **Subordinate to**
  [`f10-comparison-policy-successor-v0.md`](f10-comparison-policy-successor-v0.md) — the v0
  comparison policy is unavailable; the campaign runs under the `PolicyUnavailable` typestate,
  and any threshold-bearing interpretation must wait for the F-10 unblock condition.
- **Consistent with** [`prior-art-numerics-tooling.md`](prior-art-numerics-tooling.md) — "do not
  reuse [filters] as an inference threshold"; typed exclusions are preserved before differential
  claims. Interpretation (c) follows this directly; (b) must not import a filter as a threshold.
- **Builds on**
  [`w1-p-comparison-calibration-preregistration.md`](w1-p-comparison-calibration-preregistration.md)
  — typed exclusions before claims; the bound in (b) must be preregistered before faulted
  results.
- **Required by** `plan.md` §6 stop-condition (lines 688–691) and `GATE_A_EXECUTION_PLAN.md`
  line 633 ("negative-control alert interpretation fixed before observing results").
- **Governs** the deferred threshold that `crates/campaign/src/driver.rs` and
  `crates/campaign/src/case_result.rs` deliberately do not compute (§8).

## 8. What WP-08a already did (and why the deferral is correct)

The WP-08a driver scaffold (`crates/campaign/src/driver.rs`,
`crates/campaign/src/case_result.rs`) already:

- records `PerCaseResult.unresolved` for clean controls as a descriptive bool (false positive),
  with the comparison outcome typed as `PolicyUnavailable`/exclusion, never a verdict;
- aggregates `PerClassAggregate.unresolved` as a raw count with a fixed denominator, and stores
  NO rate field — a reviewer computes any rate;
- computes NO alert threshold and emits NO verdict about whether the negative control "passed"
  (`crates/campaign/src/driver.rs` module doc; `crates/campaign/src/case_result.rs` nonclaims).

This DRAFT **confirms that deferral is correct**: the "very low" interpretation and any
numerical bound belong in an ACCEPTED decision record fixed before results, **not** in code.
The carrier's job is to record; the gate's job is to interpret. Encoding a threshold in the
driver would (i) fix a number without evidence and (ii) fix it after the scaffold is seen,
both forbidden.

## 9. Nonclaims

- This record sets NO numerical value for "very low."
- This record selects NO interpretation (a/b/c). They are presented neutrally with evidence
  requirements.
- This record authorizes NO verdict, NO tolerance constructor, and NO threshold field. It does
  not amend the v0 comparison policy or the `ComparisonPreparation` typestate.
- This record does not unblock WP-09 or any campaign execution; it does not satisfy Gate A row
  5 or row 6 by itself.

Owner: InferSpec architect (delegated)

Date: 2026-08-26
