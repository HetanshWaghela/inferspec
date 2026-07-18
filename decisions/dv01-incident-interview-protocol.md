# DV-01 incident-interview protocol

- **Status:** Draft; outreach is not authorized
- **Protocol version:** `dv01-v0-draft`
- **Owner:** InferSpec architect
- **Prepared:** 2026-07-18
- **Governing decision:** `decisions/product-validation-plan.md`, DV-01
- **Scope:** Validate recurring initial-wedge pain without pitching or manufacturing demand

This protocol is nonnormative product research. It does not change InferSpec mathematics,
comparison policy, scientific gates, security policy, or product capability claims.

## Human approvals required before outreach

The architect must ratify all of the following in one frozen amendment:

1. the four-segment recruitment slots, sourcing channels, ordered candidates, alternates, and
   nonresponse cadence;
2. consent language, recording default, exact withdrawal and retention deadline dates, deletion
   policy, anonymization, and encrypted storage location;
3. the named recruiters, interviewers, role assessors, early-stop approver, privacy or safety
   verifiers, deletion verifiers, and people allowed to access identities or recordings;
4. the two incident classifiers and the blind disagreement resolver;
5. recruitment messages and every external contact channel;
6. any organizational privacy or legal review required by participant jurisdiction, recording,
   or employer-confidential subject matter;
7. a separate transfer mechanism before accepting any private pilot artifact;
8. the operational interpretation that only `concrete_case_authorized` satisfies the governing
   plan's historical-case or concrete-private-pilot threshold;
9. the provisional organization and project clustering limits below;
10. controlled category and reason-code vocabularies plus a schema validator for every structured
    private record;
11. any public incident linkage, later direct quotation, or external publication;
12. the incident-blind role-qualification rubric and assessor identity;
13. the append-only candidate event policy, exact early-stop numeric triggers, and deletion-receipt
    policy;
14. an independently held signed witness or separately authorized public timestamp for the frozen
    recruitment lock.

No agent may infer these approvals from this draft or contact a candidate.

## Recruitment frame

Recruit exactly 15 completed, role-qualified interviews:

| Segment | Completion slots |
|---|---:|
| Runtime or backend maintainer | 5 |
| Self-hosted inference or platform engineer | 5 |
| Conversion, publishing, or quantization engineer | 3 |
| Serving-isolation or security engineer | 2 |

Select candidates by current role and responsibility, not because they reported a relevant public
bug. No more than three completed participants may be known authors of a relevant public issue.
Freeze the sourcing-channel allocation and the ordered primary plus alternate candidates before
learning their incident history.

A threshold primary may use selector knowledge `none` or `role_only`. A known public-issue author
may be included only through the separately capped `known_public_incident` category, with the
author flag and knowledge declaration agreeing. `known_private_incident` and `unknown` are not
eligible for a threshold primary. This prevents undisclosed incident-first recruitment while
preserving the plan's explicit three-person public-author cap.

Before question 2, classify role eligibility and segment assignment using question 1 alone and the
frozen segment-specific rubric. Record the result in
`research/product-validation/templates/dv01-role-decision.json`. Its decision timestamp must
precede the start of incident questions. The assessor cannot move a participant between segments or
exclude a completed interview after seeing incident or pilot evidence. A role-excluded participant
must not be asked the incident questions.

The provisional clustering limits are no more than two completed participants from one
organization and no more than four whose responsibilities center on one engine or project. These
limits require human ratification before recruitment. Report organization and project clustering
only as privacy-safe counts. If a limit makes recruitment infeasible, record a deviation and return
for review rather than silently changing the sample.

Each intended completion has a stable slot. Replace a decline, exclusion, or nonresponse only with
the next frozen alternate for the same segment and sourcing channel. For this draft,
`nonresponsive` requires at least two recorded contact attempts and at least seven elapsed days
from the first attempt. Ratify that cadence before outreach. Report every contacted, declined,
nonresponsive, excluded, withdrawn, and completed count by segment. Role qualification is final
before incident questions. It cannot be revisited after observing the interview outcome.

## Recruitment and event locks

The static pseudonymous roster uses
`research/product-validation/templates/dv01-candidate-ledger.csv`. Despite the retained filename,
it is an immutable pre-outreach roster, not a mutable status table. It contains candidate order,
slot, segment, pseudonymous sourcing channel, clustering, issue-author status, and a selector
prior-knowledge declaration. The candidate lifecycle is recorded separately as a globally ordered,
SHA-256-linked append-only event stream using
`research/product-validation/templates/dv01-candidate-events.jsonl`.

Before first contact:

1. freeze the ratified policy, consent identity, script, role rubric, validator, schema bundle,
   aggregation implementation, recruitment message, cluster-normalization rules, and cadence in
   `dv01-trial-lock.json`;
2. freeze the complete static roster and channel-slot quotas in `dv01-recruitment-lock.json`;
3. bind the recruitment lock to the trial-lock and roster digests;
4. obtain an independently held signed witness, or separately authorize and obtain a public
   timestamp, after the recruitment lock exists and before any contact event.

The witness attestation digest is SHA-256 over the canonical witness payload containing the trial,
trial-lock digest, roster digest, channel quotas, cluster-normalization digest, lock time, witness
identity, method, and witness time. This binds the statement but does not prove an external
signature or timestamp receipt. The human reviewer must verify that receipt before outreach.

The event validator rejects contact before the witness time, rank gaps, changed slot channels,
replacement before a predecessor reaches a frozen terminal state, invalid lifecycle transitions,
and a completion without a prior role decision. Every retained `role_qualified` or `role_excluded`
event is joined to exactly one frozen role-decision artifact, including its candidate, interview,
slot, segment, assessor, reason, decision, digest, and timestamp. A withdrawn participant's role
artifact must instead be covered by the withdrawal deletion receipt. Cluster-cap skips occur before
contact and never after incident evidence is learned.

Each `consent_excluded` event uses a deterministic privacy-minimal digest bound to the trial,
candidate, interview, protocol, and frozen consent identity. The same digest cannot be reused for
another candidate. A role-qualified participant excluded for missing required consent has no
incident-question start timestamp and contributes no incident evidence.

The controlled segment values are `runtime_backend`, `self_hosted_platform`,
`conversion_publishing_quantization`, and `serving_isolation_security`.

Names, contact details, source URLs, recordings, and the ID-to-person map stay outside Git in the
approved encrypted system. Do not use a raw or hashed email address as the pseudonymous ID because
an email hash is guessable.

## Consent and minimization

Before any incident question:

1. explain the research purpose, voluntary participation, privacy boundary, withdrawal deadline,
   and planned aggregate use;
2. allow participation without recording; recording defaults to off;
3. request separate choices for notes, pseudonymous private storage, recording, anonymized
   aggregation, follow-up, private-pilot discussion, and direct quotation;
4. instruct the participant not to share credentials, customer data, raw prompts, proprietary
   weights, private source, or unredacted logs;
5. stop and redact if unnecessary secrets or identifying material are volunteered.

Collect only role categories and incident evidence needed for DV-01. Use date and effort bands
instead of exact dates or free-form hour estimates. Delete a recording within seven days after
transcript verification unless the participant accepted an explicit earlier calendar deletion date
that the architect approved before outreach. A pilot invitation requires fresh consent and must not
be inferred from interview participation.

Threshold inclusion requires affirmative consent to notes, pseudonymous private storage,
anonymized aggregation, and acknowledgment of the withdrawal right. Recording, quotation,
follow-up, and pilot discussion remain optional. If any required consent is absent or withdrawn,
classify the interview `excluded_consent`, delete its research evidence under the approved policy,
and replace the participant under the frozen slot.

Record the consent-collection and interview-completion UTC timestamps. The complete-trial validator
requires consent collection before the frozen incident-question start and requires the completion
event to follow the recorded interview completion. The same chronology is required for any
completed record retained in an early-stop trial. Every included interview's withdrawal and
retention deadline must exactly match the dates frozen in the ratified profile. The consent Boolean
is not accepted as the only timing evidence.

A recording requires a `dv01-recording-deletion-receipt.json` that proves deletion no later than
the approved due time and no later than seven days after transcript verification. The receipt is
joined to exactly one recording-created event, transcript verification cannot precede creation,
and deletion cannot precede transcript verification. Withdrawal requires
`dv01-withdrawal-deletion-receipt.json`, removal of every internal aggregate input, and regeneration
of any prior aggregate. The validator can verify receipt consistency and internal file absence. It
cannot prove deletion from external backups, so the approved storage owner must attest that
separately.

## Frozen interview script

Do not demonstrate or pitch InferSpec before completing the incident section.

1. What inference runtime, deployment, conversion, or release-qualification work are you personally
   responsible for?
2. In the last 12 months, what was the most recent unintended correctness, state-isolation, or
   conversion problem after a runtime, artifact, compiler, driver, hardware, or configuration
   change?
3. What changed immediately before it?
4. What did users or operators observe, and how was it discovered?
5. Walk through reproduction from discovery to the first deterministic failure.
6. Walk through localization from that failure to evidence someone could act on.
7. How much hands-on engineer time went into reproduction and localization? What waiting or compute
   time was separate?
8. Which tools, tests, evaluations, or scripts were used? Which paths were false leads?
9. What was disabled, pinned, rebuilt, or rolled back?
10. What evidence did the maintainer or release owner accept?
11. Did that evidence change a merge, release, upgrade, or rollback decision?
12. What existing check should have caught the problem?
13. Which artifacts or details could not leave the organization?
14. Without describing InferSpec, ask which outcome would have reduced the incident work:
    correctness qualification, earliest-divergence localization, a replayable reproducer,
    performance measurement, or another outcome.
15. Only now ask whether the participant controls, or can obtain permission for, a historical case
    suitable for a separate private comparison pilot.
16. Separately ask whether a performance-only regression occurred. Never substitute it for the
    initial-wedge incident.
17. Confirm follow-up, pilot, quotation, and recording permissions independently.

If no qualifying incident exists, record that outcome. The closest real incident may be retained as
exploratory context but cannot be recoded as qualifying.

## Structured interview evidence

Use `research/product-validation/templates/dv01-interview-record.json`. Allowed effort bands are:

- `unknown`;
- `0_to_1h`;
- `over_1_to_4h`;
- `over_4_to_8h`;
- `over_8_to_16h`;
- `over_16_to_40h`;
- `over_40h`.

The more-than-four-hours signal is derived only from
`incident.hands_on_diagnosis_effort_band` when its lower bound exceeds four hours. It is never an
independently editable boolean. Record hands-on diagnosis, elapsed waiting, and machine execution
separately.

Pilot evidence uses exactly one of:

- `none`;
- `interest_only`;
- `concrete_case_no_authority`;
- `concrete_case_authorized`.

Only `concrete_case_authorized` counts toward the DV-01 pilot threshold. Do not accept an artifact
during the interview. This is a deliberately stricter operational interpretation of the governing
plan and remains `PENDING` until the architect ratifies it explicitly.

`requested_value_categories` must contain at least one of `correctness_qualification`,
`earliest_divergence_localization`, `replayable_reproducer`, `performance_measurement`, or `other`.
The performance-only stop predicate applies only when all 15 included records contain exactly
`performance_measurement`. Missing or mixed requested-value evidence cannot trigger that predicate.

## Incident qualification

One participant contributes at most one threshold-counting incident: the most recent qualifying
incident. An incident qualifies only when all are true:

- it occurred within the previous 12 months;
- it involved unintended correctness, state isolation, or conversion behavior;
- it followed a runtime, artifact, compiler, driver, hardware, or configuration change.

Performance-only regressions, expected numerical variation, general model-quality dissatisfaction,
price, cost, and hosted-API dissatisfaction do not qualify for the initial wedge.

Before exposing pilot fields, create
`research/product-validation/templates/dv01-classification-packet.json` from the incident evidence.
It contains no pilot, follow-up, quotation, or recording choices. Two reviewers classify only that
packet using one immutable `dv01-classification-decision.json` record each. Each decision names the
packet's SHA-256 digest. Freeze both decision digests before pilot data is joined for aggregation.
An unresolved disagreement is `ambiguous` and does not count. Any architect adjudication uses a
separate `dv01-classification-resolution.json` record naming the packet and both decision digests,
and remains blind to pilot interest.

Classification is exactly `qualifying`, `nonqualifying`, or `ambiguous`. A qualifying decision must
select exactly one of the three frozen families. A nonqualifying or ambiguous decision must use no
family. Controlled reason codes and the category vocabularies in the structured record must be
frozen with the consent version before outreach. The checked-in JSON files are draft shapes backed
by strict machine validation, not independently published JSON Schema documents. Outreach remains
blocked until the live profile is ratified.

Every nonqualifying reason must match a failed packet predicate. A packet satisfying the complete
mechanical qualification predicate cannot be unanimously marked nonqualifying or ambiguous.
Reviewer judgment is limited to the frozen indeterminate cases, and disagreement resolution cannot
override the mechanical qualification boundary.

Exactly two distinct reviewers decide each packet. Exact agreement on both classification and
family becomes final automatically and cannot be overridden. Any classification disagreement,
same-classification family disagreement, or `ambiguous` versus non-ambiguous disagreement requires
one resolution by the frozen independent resolver. A qualifying resolution must still satisfy the
packet predicates. Missing, malformed, or unresolved disagreement fails validation and produces no
product decision. It is never silently dropped or manually recoded.

## Aggregation and decision rules

- Freeze this protocol, candidate slots, channel allocation, script, consent version, and thresholds
  before outreach.
- Do not impute missing answers.
- Aggregate once after 15 role-qualified completions or a documented human-approved early stop.
- Early stopping is allowed only when one frozen numeric trigger is met: at least one unfillable
  slot under the exhausted frozen roster, at least three required-consent exclusions indicating a
  consent-process failure, or at least one verified privacy or safety event. The structured
  `dv01-early-stop.json` record must bind the recruitment-event root, contain an outcome-blind
  approver attestation, follow all trigger events and any separately verified privacy or safety
  evidence in time, and yield only `INSUFFICIENT_EVIDENCE`. A partial sample never yields
  `CONTINUE`, `NARROW`, or `STOP_BROAD_PRODUCT`.
- An outcome-blind early stop reports the observed completed denominator, but all outcome-derived
  counts and family distributions are explicitly unavailable. They are never serialized as
  observed zero and are not classified after the stop.
- A recording-created lifecycle event remains after withdrawal so deletion requirements are
  derived from frozen operational history, never from the deletion receipt's own artifact list.
- Do not repeatedly inspect thresholds and alter recruitment.
- Report exact counts and denominators, not population estimates.
- Report performance-only incidents separately.
- Suppress incident-detail breakdowns for groups smaller than three. The two-person security segment
  may report recruitment and total incident counts, but not detailed attributes.
- Public or committed evidence contains no names, companies, direct quotes, private model names, or
  combinations of project, cluster, location, and exact date that could identify someone.

All three `CONTINUE` numerators use only participants whose frozen classification resolution is
`qualifying`. Pilot evidence from a nonqualifying participant cannot satisfy the third numerator.

Each qualifying incident has exactly one frozen family: `runtime_math_or_backend_correctness`,
`state_or_sequence_isolation`, or `conversion_or_representation`. Apply predicates in this order:

1. `INSUFFICIENT_EVIDENCE` when protocol failure makes the denominator unreliable;
2. `STOP_BROAD_PRODUCT` when fewer than 4 incidents qualify, no qualifying participant has an
   authorized concrete case, or every recorded requested-value category is only
   `performance_measurement`;
3. `CONTINUE` when at least 8 incidents qualify, at least 5 of those have a derived hands-on
   diagnosis band over four hours, and at least 3 of those have authorized concrete cases;
4. `NARROW` when at least 4 incidents qualify, one frozen family contains at least 75 percent of
   them and at least 3 cases, and that family contains at least one authorized concrete case;
5. `INSUFFICIENT_EVIDENCE` otherwise.

Report purposive-sample, recall, nonresponse, channel-selection, and small-sample limitations.
DV-01 does not establish population prevalence or willingness to pay.

## Committed evidence record

Use `research/product-validation/templates/dv01-evidence-report.md`. It contains only the frozen
protocol identity, exact denominators, aggregate counts, exclusions, decision-predicate result,
limitations, and a digest of the final private pseudonymous export. Canonicalize each JSON record
with RFC 8785, compute SHA-256 per record, sort a manifest bytewise by relative UTF-8 path, and
compute SHA-256 over its LF-ended `<digest><space><space><path>` lines. The manifest must bind the
trial lock, recruitment lock, static roster, append-only candidate events, role decisions,
interview records, packets, reviewer decisions, resolutions, deletion receipts, protocol
deviations, classification lock, aggregation implementation, and private aggregate. `prelisted_at`
alone is not evidence that the roster preceded outreach. Record the algorithm and manifest root. A
privacy review must pass before the evidence record is committed.

The decision-bearing command is `dv01_validator.py validate-trial`. It accepts an exact private
trial directory, rejects unknown files and symlinks, recomputes frozen artifact and classification
roots, joins lifecycle evidence to the corresponding records, derives classifications through both
reviewer decisions and any resolution, verifies required deletion receipts and internal artifact
absence, then derives the aggregate. Caller-supplied final classifications, denominator flags,
early-stop counts, and manifest roots are not accepted at this boundary.

For an approved early stop, the same command accepts the exact early-stop inventory without
classification artifacts. It derives the trigger from the hash-linked events, requires separately
verified privacy or safety evidence when applicable, validates retained role and completed-record
joins, validates recording and withdrawal deletion receipts from lifecycle facts, manifests any
protocol deviations, and returns only `INSUFFICIENT_EVIDENCE`. Outcome-derived fields are `null`
with `outcome_counts_available: false`; the completed denominator remains an exact observed count.
