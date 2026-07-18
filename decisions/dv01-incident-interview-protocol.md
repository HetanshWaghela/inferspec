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
2. consent language, recording default, withdrawal deadline, retention periods, deletion policy,
   anonymization, and encrypted storage location;
3. the people allowed to access identities or recordings;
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
11. any public incident linkage, later direct quotation, or external publication.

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

The provisional clustering limits are no more than two completed participants from one
organization and no more than four whose responsibilities center on one engine or project. These
limits require human ratification before recruitment. Report organization and project clustering
only as privacy-safe counts. If a limit makes recruitment infeasible, record a deviation and return
for review rather than silently changing the sample.

Each intended completion has a stable slot. Replace a decline, exclusion, or nonresponse only with
the next frozen alternate for the same segment and sourcing channel. Freeze the contact cadence
that defines `nonresponsive`. Report every contacted, declined, nonresponsive, excluded, withdrawn,
and completed count by segment. A completed interview later found not role-qualified is classified
`excluded_role`, does not enter the 15-person denominator, and is replaced under the frozen slot.

## Candidate ledger

The pseudonymous ledger uses
`research/product-validation/templates/dv01-candidate-ledger.csv` with these controlled values:

- segment: `runtime_backend`, `self_hosted_platform`,
  `conversion_publishing_quantization`, or `serving_isolation_security`;
- contact status: `not_contacted`, `contacted`, `scheduled`, `completed`, `declined`,
  `nonresponsive`, `excluded_role`, `excluded_consent`, or `withdrawn`.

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
frozen with the consent version before outreach. The checked-in JSON files are draft shapes, not
schemas. Outreach remains blocked until a validator rejects unknown fields, unknown controlled
values, missing consent identity, and inconsistent qualification or pilot states.

## Aggregation and decision rules

- Freeze this protocol, candidate slots, channel allocation, script, consent version, and thresholds
  before outreach.
- Do not impute missing answers.
- Aggregate once after 15 role-qualified completions or a documented human-approved early stop.
- Early stopping is allowed only for a predeclared operational cause such as recruitment
  infeasibility, consent failure, or a safety or privacy concern. It may not depend on observed
  threshold direction, and the reviewer approving it may not inspect aggregate outcomes.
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
compute SHA-256 over its LF-ended `<digest><space><space><path>` lines. Record the algorithm and
manifest root. A privacy review must pass before the evidence record is committed.
