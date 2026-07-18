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
- [`../../decisions/dv02-historical-corpus-preregistration.md`](../../decisions/dv02-historical-corpus-preregistration.md)
  defines the four-stage historical-corpus lock and fair baseline duel.
- [`templates/dv01-candidate-ledger.csv`](templates/dv01-candidate-ledger.csv) is the private
  pseudonymous recruitment-ledger shape.
- [`templates/dv01-interview-record.json`](templates/dv01-interview-record.json) is the private
  pseudonymous structured interview shape.
- [`templates/dv01-classification-packet.json`](templates/dv01-classification-packet.json) is the
  pilot-blind incident-classification shape.
- [`templates/dv01-classification-decision.json`](templates/dv01-classification-decision.json) and
  [`templates/dv01-classification-resolution.json`](templates/dv01-classification-resolution.json)
  keep each review and adjudication separately digestible.
- [`templates/dv01-evidence-report.md`](templates/dv01-evidence-report.md) is the committed aggregate
  result shape.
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
