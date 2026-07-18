# DV-02 historical-corpus preregistration

- **Status:** Draft; historical-case search and Gate B execution are not authorized
- **Protocol version:** `dv02-v0-draft`
- **Owner:** InferSpec architect
- **Prepared:** 2026-07-18
- **Governing decision:** `decisions/product-validation-plan.md`, DV-02
- **Scope:** Freeze an unbiased ten-case corpus and fair baseline duel before inspecting outcomes

This protocol is a product-validation aid. Gate B acceptance in the governing plan remains
normative. Nothing here authorizes Gate B, defines a numerical tolerance, or changes an oracle.

## Human approvals required before historical-case search

The architect must ratify:

1. source repositories, search window, exact issue and pull-request queries, language policy,
   pagination, API caps, and truncation handling;
2. raw-export storage, access, privacy, secret scanning, licensing review, and retention;
3. root-cause taxonomy, inclusion and exclusion rules, duplicate handling, and reviewer roles;
4. ten selection slots, stratum quotas, fallback order, engine constraints, and a future public
   randomness event;
5. canonical case identity, selection, feasibility, and development-holdout split algorithms;
6. baseline scope, applicability and version policies, operator qualifications, practice task,
   documentation allowance, tuning allowance, hardware, limits, retry policy, and diagnosis-budget
   derivation;
7. comparable stock-reproducer requirements, event definitions, exclusions, result schema, lock
   construction, pre-beacon independent timestamp or witness method, reviewer attestations, and
   amendment policy.

The provisional 3/3/2/2 quotas below are a recommendation, not a ratified scientific policy.

## Four-stage immutable lock

Every stage is committed before the action it authorizes. A later stage references its parent and
cannot change the selected corpus, split, or earlier rules.

### 1. Protocol lock, before search

Freeze before running a historical-case query:

- sources, search window, exact queries, page ordering, partitions, and fail-closed truncation rules;
- raw-export handling and the minimized committed-universe policy;
- taxonomy, eligibility, duplicate rules, blind reviewer procedure, and adjudication;
- slot quotas, fallback families, engine constraints, selection algorithm, canonical IDs, and a
  future public randomness event fixed before its value is known;
- split constraints, public difficulty rubric, and split algorithm;
- tool-scope and per-case applicability rules that will be applied mechanically before splitting;
- baseline version-selection, configuration, documentation, development tuning, operator,
  attempts, timing-budget derivation, and result policies.

This lock intentionally contains no search results. It removes the circular requirement to possess
raw exports before search is authorized.

### 2. Eligibility lock, after frozen search and before randomness reveal

Run only the frozen queries. Preserve raw responses in an architect-approved content-addressed
archive outside Git. Raw pages can contain personal data, accidental secrets, or reuse-restricted
content and are never committed without separate privacy, secret, and licensing approval. Commit a
byte-preserving digest manifest and a minimized normalized universe instead.

The eligibility lock freezes:

- raw-export manifest, normalized universe, independent reviews, adjudication, and eligibility;
- an eligible-universe root and reviewer attestations created without access to the future
  randomness value, candidate ranks, or provisional selections.

The eligibility lock must be committed before the frozen randomness round or timestamp occurs. If
the value becomes knowable first, invalidate the trial and create a new protocol lock with a new
future event. Reviewers, adjudicators, and anyone preparing eligibility files remain blind to the
randomness commitment's eventual value and all provisional rankings.

Local Git and manifest timestamps are not proof of this ordering. Before reveal, place the exact
trial ID, protocol lock ID, eligibility lock ID, randomness source, and committed future round into
an architect-approved independent timestamp or transparency system, or give them to at least two
independent reviewers who retain signed, dated attestations outside the author's control. The
action and any external disclosure require separate human permission. The corpus lock preserves the
verifiable proof. Without evidence that predates reveal, invalidate the trial.

### 3. Corpus lock, after randomness reveal and before selected-case execution

Using only the eligibility lock and the now-public frozen randomness response, the corpus lock
freezes:

- public-randomness response, proof or signature, selected ten cases, and the 5/5 split;
- affected and fixed revisions in the sealed case record, plus masked operator dossiers that omit
  the fixed revision, fix diff, root cause, and postmortem;
- mechanically derived baseline-applicability labels under the protocol-lock rules;
- exact baseline versions selected under the frozen version policy, initial documented
  configurations, development operators, practice results, environment, and case ordering;
- the frozen rule that derives diagnosis budget `T` after development.

The corpus and split are immutable after this lock. An unsupported selected case remains selected.

### 4. Holdout-execution lock, after development and before holdout

The five development cases may guide exactly one focused implementation, oracle, configuration, or
documentation repair cycle allowed by the governing plan. Before any holdout run, commit a child
holdout-execution lock that freezes:

- complete Gate A revalidation on the final repaired commit, including every existing acceptance
  condition and quality gate;
- the final InferSpec implementation commit and all comparison, exclusion, and verdict policies;
- every final tool version, command, configuration, documentation snapshot, and binary digest;
- the realized `T` calculated by the frozen development rule and the raw development evidence used;
- the single repair-cycle diff and rationale;
- independent holdout operators, practice results, tool-case assignment, order, attempts, hardware,
  environment, limits, and assistance policy.

No holdout evidence may be collected before this lock. A holdout finding may inform later work but
cannot be repaired and rescored in the same trial.

## Package layout

```text
preregistrations/dv02/<trial-id>/
  README.md
  protocol-lock/
    protocol.json
    taxonomy.json
    sources.json
    queries.json
    quotas.json
    selection-slots.json
    randomness-commitment.json
    applicability-rules.json
    baseline-policy.json
    operator-policy.json
    timing-policy.json
    exclusions.json
    result.schema.json
    lock.json
  eligibility-lock/
    raw-search-manifest.json
    universe.jsonl
    review/reviewer-a.jsonl
    review/reviewer-b.jsonl
    review/adjudication.jsonl
    eligibility.jsonl
    lock.json
  corpus-lock/
    eligibility-prebeacon-proof.json
    randomness-response.json
    selected-corpus.jsonl
    split.json
    cases/<case-id>/sealed-dossier.json
    cases/<case-id>/operator-dossier.json
    baselines/tools.json
    baselines/applicability.jsonl
    operators.json
    practice-task.json
    lock.json
  holdout-lock/
    implementation.json
    repair-cycle.json
    tools.json
    operators.json
    assignments.json
    timing-contract.json
    lock.json
```

Results live under `results/dv02/<trial-id>/` and are append-only and hash-chained. Large or
sensitive execution evidence follows the existing artifact policy and is referenced by digest.

## Lock identity without self-reference

Locked control JSON uses UTF-8/LF and RFC 8785 canonicalization. JSONL contains one RFC 8785 value
per LF-terminated line. Relative paths use UTF-8 POSIX form, contain no empty, `.` or `..` component,
and cannot be symlinks.

For each stage:

1. exclude that stage's `lock.json` from its artifact inventory;
2. compute SHA-256 for every other file;
3. sort bytewise by relative path;
4. form LF-terminated `<lowercase-sha256><space><space><relative-path>` lines;
5. compute `artifacts_root_sha256` over those exact bytes;
6. place the artifact root, stage, parent lock ID, pre-lock governing commit, and reviewer
   attestations in canonical `lock.json`;
7. compute the stage lock ID as SHA-256 of canonical `lock.json` bytes;
8. commit the complete stage and record the resulting Git commit externally as its immutable
   envelope. Do not embed that final envelope commit inside the lock it contains.

The protocol lock has no parent. The eligibility lock must name the protocol lock ID. The corpus
lock must name the protocol and eligibility lock IDs. The holdout lock must name the protocol,
eligibility, and corpus lock IDs. Stage-specific templates make these invariants explicit; a schema
validator is required before a real lock is ratified.

## Candidate universe and privacy-minimized record

For every frozen query, the external raw archive records repository, endpoint, exact query,
inclusive date range, order, pagination, fetch time, result count, and page digest. The committed
normalized universe contains only fields needed for selection:

- canonical case ID, public issue or pull-request reference, duplicate cluster, target engine, and
  principal family;
- affected and fixed revision identifiers, public-artifact availability and license category;
- both reviewer decisions, adjudication, and controlled reason code.

Controlled ineligibility reasons include `OUTSIDE_WINDOW`, `NOT_CORRECTNESS`, `PERFORMANCE_ONLY`,
`DUPLICATE`, `NOT_FIXED_OR_CONFIRMED`, `UNAVAILABLE_PUBLIC_ARTIFACT`, and `SECURITY_PRIVATE`.
Reviewers may not see an InferSpec run, expected InferSpec support, or the eventual selected subset.

Every committed derived record, including reviewer files, adjudication, sealed dossiers, and
operator dossiers, must pass an allowlisted schema, privacy and secret scan, and licensing review.
Do not copy issue bodies, comments, names, email addresses, tokens, logs, or other raw text into Git.
Operator symptoms are minimal paraphrases reviewed for secrets and identifying details. Material
that cannot pass remains in the approved external archive and is represented only by digest and a
controlled category.

## Canonical IDs, randomness, and selection

The protocol lock assigns every source an ASCII `source_id`. A canonical case ID is the RFC 8785
encoding of `["case-v1", source_id, item_kind, decimal_item_number]`, where `item_kind` is `issue` or
`pull_request` and the number has no leading zero.

Define the length-framed hash `H(domain, parts...)` as SHA-256 over:

```text
"inferspec-dv02-v1\0"
|| u32be(len(utf8(domain))) || utf8(domain)
|| for each part: u32be(len(utf8(part))) || utf8(part)
```

The first line denotes the ASCII bytes for `inferspec-dv02-v1` followed by one NUL byte `0x00`, not
the two printable characters backslash and zero. Lengths are unsigned 32-bit big-endian byte
lengths.

The protocol lock names a verifiable public-randomness source and a future round or timestamp. The
corpus lock preserves the complete response, value, proof or signature, and verification result.
Trying alternate rounds or seeds invalidates the trial.

Recommended provisional slots:

| Principal stratum | Slots |
|---|---:|
| Mathematical and operator semantics | 3 |
| State and sequence semantics | 3 |
| Artifact and representation semantics | 2 |
| Dispatch and backend semantics | 2 |

Slots are ordered `S01` through `S10` and each has one principal plus ordered fallback strata. For
each slot, order matching unassigned candidates by raw digest bytes from
`H("select", randomness_value, slot_id, canonical_case_id)`, breaking an exact digest tie by
canonical-case-ID bytes. Select the first candidate that leaves at least one feasible completion of
the remaining slots. Feasibility requires all frozen engine constraints, at least three retained
families, and at least two selected cases in every retained family. Use the frozen implementation
and record its digest. If no completion exists, return `INSUFFICIENT_UNIVERSE`; never shop a seed or
rewrite quotas after seeing candidates.

## Development and holdout split

Enumerate all 252 five-case development subsets. Reject a split unless every retained family occurs
on both sides and each side contains at least two engine targets. Rank the remaining splits by this
frozen tuple using only public metadata:

1. family-count imbalance;
2. engine-count imbalance;
3. mechanically derived baseline-applicability imbalance;
4. public-difficulty imbalance.

The difficulty rubric may use provisioning burden, artifact accessibility, and public-reproducer
completeness. It may not use expected InferSpec behavior. Break an exact score tie by the raw digest
from `H("split", randomness_value, sorted_development_case_ids...)`, then by the bytewise ordered
development IDs. If no admissible split exists, return `INSUFFICIENT_SPLIT`; never change families
or move a case after seeing outcomes.

## Baseline scope and fairness

Applicable cases compare:

1. the engine's native documented workflow;
2. a small final-output or final-logit comparator;
3. InferSpec;
4. Polygraphy, Optimum, the PyTorch minifier, or infer-check only within published scope.

The protocol lock freezes applicability rules before search. The corpus lock applies them
mechanically, independently of split and expected results. `NOT_APPLICABLE_PREDECLARED` is not an
InferSpec win. `UNSUPPORTED_PREDECLARED` remains a capability and recall failure but is excluded
from paired timing. A case cannot become unsupported after its outcome is observed.

For each tool, select the newest stable release compatible with the frozen historical environment
as of the protocol-lock date, breaking a same-date tie by semantic version and then artifact digest.
The corpus lock records the exact resolution. Use documented default or recommended configuration.
Each tool receives the same frozen active-time allowance for one development-only configuration
pass. No tolerance, verdict rule, or holdout configuration may be tuned on holdout.

Timed holdout evidence used for go or stop decisions must be produced by qualified independent
operators for every tool, including InferSpec. Author-operated timing is exploratory. No operator
may time the same case with more than one tool. Derive tool-case assignments and case order from the
committed randomness under a frozen balancing algorithm. Prior knowledge of the case, fix, root
cause, or postmortem disqualifies an operator from decision-bearing timing for that tool-case. Detect
and reassign conflicts before the holdout lock; never retain the operator and merely annotate the
bias.

Operators receive only a masked dossier containing the symptom, artifacts, affected revision, and
public reproduction inputs. It omits the fixed revision, fix diff, root cause, and postmortem.
During timing, general issue browsing and repository history inspection are prohibited; only the
frozen documentation snapshot is available. Access violations are `CONTAMINATED` and remain visible.

## Attempts and timing

One timed attempt per case and tool is the default. The protocol lock may allow retries only for
predeclared infrastructure failures. A retry after `D0_DIAGNOSIS_START` does not reset time: the
case-level clock runs from the first `D0` through capsule success or `T`, and every attempt remains
in the event log. Never select the fastest attempt.

Freeze these events:

| Event | Definition |
|---|---|
| `P0_PROVISION_START` | Pristine frozen environment starts |
| `P1_ENV_READY` | Versions, hashes, hardware, artifacts, and smoke test are verified |
| `D0_DIAGNOSIS_START` | Operator receives the masked dossier |
| `F1_DETERMINISTIC_FAILURE` | Failure satisfies the frozen repeatability rule |
| `L1_USEFUL_DIVERGENCE` | Stable canonical operation or state divergence meets the frozen usefulness rubric |
| `C1_STOCK_CAPSULE_READY` | One-command stock capsule replays with immutable manifests |
| `END` | Capsule is ready or budget `T` expires |

Record wall time, active human time, machine runtime, provisioning, diagnosis, and permitted
infrastructure pauses separately. The protocol lock freezes the formula for deriving `T` from
development evidence. The holdout lock records the realized value before any holdout run.

## Orthogonal outcomes and result evidence

Applicability, detection, capsule completion, and independent replay are separate fields. Controlled
attempt outcomes are `DETECTED`, `MISSED`, `UNRESOLVED_ALERT`, `UNSUPPORTED_PREDECLARED`,
`UNSUPPORTED_OBSERVED_AFTER_LOCK`, `NOT_APPLICABLE_PREDECLARED`, `TIMEOUT`, `SETUP_FAILURE`,
`EXECUTION_FAILURE`, `INVALID_RESULT`, `REPLAY_FAILURE`, and `CONTAMINATED`.

Supported timeout, crash, setup, unresolved-alert, unexpected-support-loss, capsule, and replay
failures receive paired time `T` and count as failures. Each case, tool, operator, and attempt also
records:

- protocol, eligibility, and corpus lock IDs for development records, plus the holdout-execution
  lock ID for every holdout record; development or holdout designation, family, engine, selection
  slot, difficulty, and applicability;
- tool, command, configuration, documentation, environment, hardware, artifact, and revision
  identities;
- operator qualification, conflict, randomized order, assistance count and duration;
- event timestamps plus wall, active, machine, provisioning, and diagnosis durations;
- detection evidence, earliest-divergence coordinate, false leads, and triage time;
- original and reduced sizes, reducer time, dispatch signature, and path-preservation verdict;
- stock replay command, capsule digest, independent clean-replay result, and raw-evidence digests;
- case-level paired time, exclusion or deviation reason, and whether it was preregistered.

Every canonical JSONL result record includes the previous record's SHA-256 and its own SHA-256 over
the record without the self-digest field. The final result inventory lists all files using the same
sorted manifest construction as a stage lock. Reviewers independently attest to the final root.

The aggregate publishes complete denominators, honest misses, unsupported and completion rates,
unique detections, raw paired values, median time to capsule, assistance, reduction, path, replay,
and exact decision-predicate evaluation. Its deterministic generator identity is recorded.

## Hard invalidation rules

Never exclude after execution because of timeout, crash, setup difficulty, unresolved alert, false
lead, failure to reduce or replay, or unexpected loss of support. Version drift, artifact mismatch,
operator conflict, holdout contamination, prohibited history access, or protocol deviation remains
visible. Changing an exclusion, applicability, tolerance, or verdict rule after seeing holdout
results invalidates the product duel.

## Execution boundary

This draft prepares a future trial only. Historical-case search begins only after every human-owned
protocol input is ratified and the protocol lock is committed. Eligibility must be committed before
the randomness value is knowable, and the corpus lock follows only after reveal. No selected
development or holdout case executes until the corpus lock is committed, Gate A is accepted, and an
explicit decision authorizes Phase B. After the development repair cycle, the final repaired commit
must pass complete Gate A revalidation before the holdout-execution lock can be committed. Holdout
execution then requires that committed child lock.
