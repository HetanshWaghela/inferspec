# Gate A scope-premise audit addendum

- **Status:** Non-normative evidence addendum; the `PAUSE` before W1 remains in force
- **Date:** 2026-07-26
- **Decision owner:** InferSpec architect
- **Primary record:** [`gate-a-scope-premise-audit.md`](gate-a-scope-premise-audit.md), unchanged
- **Scope:** Record additional execution-plan conflicts and final-validation evidence discovered
  during independent review. This addendum changes no normative semantics, accepted F-10 policy,
  Gate A criterion, or prior audit conclusion.

## Disposition

The primary audit's hard stop remains correct. Do not start W1 or any dependent workstream. Before
the owner authorizes a corrected plan, it must resolve the additional controls below alongside the
primary audit's item-8/item-9 and W1.3 conflicts.

## W2.2 and W2.3 are also blocked by F-10 policy succession

F-10 freezes the current canonical comparison profile with both the near-tie and numerical policies
set to `unavailable`. Its preparation order is terminal at the first unavailable stage; production
has no tolerance constructor or policy override. Any future numerical policy must be a new
architect-reviewed canonical artifact that preserves the repeatability and exact-tie gates.

Accordingly, the following `plan.md` work cannot produce or enforce a production verdict under the
current policy:

1. **W2.2:** deriving a threshold from repeatability data cannot ratify a numerical threshold or
   use one for a verdict. The plan itself recognizes that extending `SelfNoise` with an
   error-magnitude summary needs its own decision record; that record cannot substitute for the
   F-10 comparison-policy successor.
2. **W2.3:** selecting exact-token or tolerance verdicts, adding margin-to-flip or top-k as a
   verdict/localization decision, and encoding the selection in types all alter the scientific
   comparison boundary. The exact-match rule may constrain the successor's design, but it does not
   override F-10's current terminal policy-unavailable behavior.

Metric computation or report-shape exploration may be technically separable only when it cannot
issue a production differential verdict, imply a threshold, or bypass the existing repeatability
and tie gates. The revised plan must make that distinction explicit.

## W4 is deferred rather than merely ambiguous

W4 proposes reproducing fixed llama.cpp defects. The governing plan assigns historical-bug
reproduction to Phase B, which follows Phase A/Gate A. Therefore W4 must be deferred until Gate A
is complete. The only alternatives are an explicit governing-plan amendment or an architect-approved
narrow redefinition as a non-historical mechanism test that makes no Phase-B, historical-relevance,
or demonstration claim.

## Execution-plan revision inconsistency

`plan.md`'s front matter says "Revision: 3 — latest execution plan," while its revision history
contains a Revision 4 correction and the task identifies it as revision 4. This does not alter the
governing plan, but it is a document-control defect. Correct it only as part of the owner-approved
plan revision that resolves the substantive conflicts; do not make a standalone metadata edit that
could imply the plan is otherwise authorized.

The task's required order places W1.0 before W1.1a. `plan.md` §5 instead places W1.1a before W1.0.
The corrected plan must reconcile this sequencing contradiction explicitly and retain the W1 hard
stop until it does.

## Final validation evidence

The following completed against the stable repository at `c98f469` plus this uncommitted addendum.
The W0 record is therefore included in the validated tree. Every final command below exited zero.

```sh
cargo fmt --all --check
# exit 0; no output

cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
# exit 0
# Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.29s

cargo test --workspace --all-features --locked
# exit 0 with host Git metadata access; 119 unit/integration tests and 5 compile-fail doc tests
# passed (124 total)
# The sandbox-only first attempt failed 2 xtask temporary-worktree tests because Git could not
# create candidate worktrees under the sandbox's read-only .git restriction. The identical
# command passed when given the minimal host Git access required by those tests.

RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked
# exit 0
# Generated target/doc/inferspec/index.html and 13 other files

cargo deny --locked check
# exit 0 with host advisory-cache lock access
# advisories ok, bans ok, licenses ok, sources ok

python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py'
# exit 0
# Ran 34 tests in 27.325s
# OK

python3 research/product-validation/tools/dv01_validator.py check-templates \
  research/product-validation/templates
# exit 0; DV01_TEMPLATES_VALID

python3 research/product-validation/tools/dv01_validator.py check-policy \
  research/product-validation/policy/dv01-v0-draft.json
# exit 0; DV01_POLICY_VALID
```

The sandbox-only `cargo deny` attempt likewise could not acquire the advisory database lock on its
read-only Cargo-cache path. The identical command passed with the minimum host cache access needed
to take that lock. These are validation-environment limitations, not repository failures.
