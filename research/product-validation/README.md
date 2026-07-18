# Product-validation research workspace

This directory contains nonnormative research templates for the approved InferSpec
product-discovery program. The governing scientific plan and accepted decisions remain under the
repository root and `decisions/`.

## Current boundary

- DV-01 and DV-02 protocols are drafts until their human-owned inputs are ratified.
- No DV-01 interview-candidate identification or outreach, recording, DV-02 historical-case search,
  case selection, Gate B execution, or external publication is authorized by these templates.
- Product value remains `UNVALIDATED`.
- Broader Gate A work and the llama.cpp `PAUSE` remain separate architect-owned queues.

## Files

- [`../../decisions/dv01-incident-interview-protocol.md`](../../decisions/dv01-incident-interview-protocol.md)
  defines recruitment, consent, evidence, aggregation, and privacy controls.
- [`dv01-sourcing-channel-options.md`](dv01-sourcing-channel-options.md) records audited,
  channel-level sourcing options. It contains no candidate roster and authorizes no candidate
  identification, moderator contact, or outreach.
- [`../../decisions/dv02-historical-corpus-preregistration.md`](../../decisions/dv02-historical-corpus-preregistration.md)
  defines the four-stage historical-corpus lock and fair baseline duel.
- [`templates/dv01-candidate-ledger.csv`](templates/dv01-candidate-ledger.csv) is the private
  pseudonymous, immutable candidate-roster shape. Mutable lifecycle state belongs in the
  hash-linked event stream, not this file.
- [`policy/dv01-v0-draft.json`](policy/dv01-v0-draft.json) is the machine-readable draft policy.
  It deliberately fails live validation until every human ratification field is supplied.
- [`tools/dv01_validator.py`](tools/dv01_validator.py) is the dependency-free offline validator.
  Its decision-bearing entry point is `validate-trial`; individual record checks cannot produce a
  product decision.
- [`templates/dv01-trial-lock.json`](templates/dv01-trial-lock.json),
  [`templates/dv01-recruitment-lock.json`](templates/dv01-recruitment-lock.json), and
  [`templates/dv01-candidate-events.jsonl`](templates/dv01-candidate-events.jsonl) bind the approved
  protocol, roster order, independent witness, and append-only recruitment lifecycle.
- [`templates/dv01-role-decision.json`](templates/dv01-role-decision.json) freezes role eligibility
  before incident questions.
- [`templates/dv01-classification-lock.json`](templates/dv01-classification-lock.json) binds every
  packet, reviewer decision, and resolution before pilot evidence is joined.
- [`templates/dv01-interview-record.json`](templates/dv01-interview-record.json) is the private
  pseudonymous structured interview shape.
- [`templates/dv01-classification-packet.json`](templates/dv01-classification-packet.json) is the
  pilot-blind incident-classification shape.
- [`templates/dv01-classification-decision.json`](templates/dv01-classification-decision.json) and
  [`templates/dv01-classification-resolution.json`](templates/dv01-classification-resolution.json)
  keep each review and adjudication separately digestible.
- [`templates/dv01-evidence-report.md`](templates/dv01-evidence-report.md) is the committed aggregate
  result shape.
- [`templates/dv01-recording-deletion-receipt.json`](templates/dv01-recording-deletion-receipt.json)
  and [`templates/dv01-withdrawal-deletion-receipt.json`](templates/dv01-withdrawal-deletion-receipt.json)
  make internal deletion handling auditable without claiming proof about external backups.
- [`templates/dv01-privacy-safety-evidence.json`](templates/dv01-privacy-safety-evidence.json)
  binds the separately verified evidence required for a privacy or safety early stop.
- [`templates/dv01-protocol-deviation.json`](templates/dv01-protocol-deviation.json) records a
  privacy-safe, outcome-blind deviation that makes the denominator unreliable.
- [`templates/dv02-protocol-lock-manifest.json`](templates/dv02-protocol-lock-manifest.json),
  [`templates/dv02-eligibility-lock-manifest.json`](templates/dv02-eligibility-lock-manifest.json),
  [`templates/dv02-corpus-lock-manifest.json`](templates/dv02-corpus-lock-manifest.json), and
  [`templates/dv02-holdout-lock-manifest.json`](templates/dv02-holdout-lock-manifest.json) are
  non-locking examples of stage identity and artifact inventory.

## Data handling

Names, email addresses, recordings, direct identifiers, employer-confidential material,
credentials, customer data, prompts, private weights, source, and logs must not enter Git. Store
them only in an architect-approved encrypted system with named human access and a retention policy.

Ignored paths are convenience, not confidentiality. If pseudonymous structured records are kept
under `research/product-validation/private/`, they must contain no direct identifiers and must
still follow the approved storage policy. Public or committed DV-01 aggregate reports suppress
identifiable details and never include direct quotes. A later publication requires a separate
record and fresh quotation approval.

## Freeze workflow

1. Human owners ratify the draft protocol and every item marked `PENDING`.
2. Replace template placeholders in a new trial-specific location. Do not overwrite the templates.
3. Commit the complete frozen protocol before DV-01 outreach or DV-02 historical-case search.
4. Record the Git commit and raw file digests in the applicable evidence report.
5. Amend a frozen protocol only through a new version or trial identifier. Never mutate a locked
   trial after seeing evidence.

The ratified profile freezes named recruiters, interviewers, role assessors, classifiers, resolver,
early-stop approver, privacy or safety verifiers, deletion verifiers, storage accessors, and exact
withdrawal and retention deadline dates. The draft operational profile also freezes nonresponse at
two recorded contact attempts across at least seven elapsed days. A real trial must either ratify
those values unchanged or create a new reviewed protocol version.

## Complete-trial layout

`validate-trial` accepts one private directory with an exact inventory. Unknown files, nested
directories, and symlinks fail closed.

```text
trial-lock.json
recruitment-lock.json
classification-lock.json
candidate-ledger.csv
candidate-events.jsonl
trial-artifacts/
role-decisions/
interviews/
packets/
decisions/
resolutions/
recording-deletion-receipts/
withdrawal-deletion-receipts/
protocol-deviations/
```

`trial-artifacts/` contains the exact frozen protocol, consent, script, validator, schema bundle,
role rubric, aggregation, recruitment-message, and cluster-normalization snapshots named by the
validator. The complete check recomputes their digests; joins every trial, candidate, slot, segment,
role decision, interview, event, packet, review, resolution, and deletion receipt; derives the
denominator and classifications; verifies the classification manifest roots; and only then
computes the aggregate. It also returns a deterministic private-manifest root that includes the
derived aggregate.

Retained qualified and excluded role events must each match one frozen role decision by identity,
scope, assessor, reason, decision, digest, and time. Recording deletion receipts must follow their
recording-created event and transcript verification. These joins are derived from the append-only
event history rather than accepted from receipt claims.

Required-consent exclusions use candidate-bound, nonreusable evidence digests. Included interview
deadlines must exactly match the ratified dates. A role-qualified consent exclusion cannot claim
that incident questions started.

An outcome-blind early-stop trial uses `early-stop.json` instead of the classification lock,
packet, decision, and resolution surfaces. A privacy or safety stop additionally requires
`privacy-safety-evidence.json` from a separately frozen verifier. The same `validate-trial` command
derives the event root and numeric trigger, validates any completed-record lifecycle evidence and
deletion receipts, requires the stop proposal to follow its trigger evidence, manifests the exact
inventory, and can return only `INSUFFICIENT_EVIDENCE`. It reports the exact completed denominator
while marking every outcome-derived count and family distribution unavailable rather than zero.

The witness digest binds the precise recruitment statement, but this local tool cannot prove that
an external person signed it or that a public timestamp service issued it. Those receipts remain
human-reviewed inputs. The same boundary applies to encrypted-storage configuration and deletion
from external backups.

## Focused validation

Run the offline acceptance suite with Python 3.9 or newer:

```sh
python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'
python3 research/product-validation/tools/dv01_validator.py check-policy \
  research/product-validation/policy/dv01-v0-draft.json
python3 research/product-validation/tools/dv01_validator.py ratification-status \
  research/product-validation/policy/dv01-v0-draft.json
# Only after a separate profile has been fully ratified:
python3 research/product-validation/tools/dv01_validator.py validate-trial \
  path/to/ratified-dv01-profile.json path/to/private-trial
```

`ratification-status` is expected to exit with status 2 while the profile is a draft. Passing unit
tests or structural policy validation does not authorize candidate identification, outreach,
recording, artifact transfer, or publication.
