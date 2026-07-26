# Gate A scope-premise audit

- **Status:** Blocking evidence record; `PAUSE` before W1
- **Date:** 2026-07-26
- **Decision owner:** InferSpec architect
- **Scope:** Audit Gate A acceptance items 1, 2, 3, 4, and 7 against the repository before
  executing the Gate A completion plan.
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
- **Execution-plan source:** [`plan.md`](../plan.md), revision history 4

## Decision

The scope premise is wrong. Gate A items 1, 2, and 4 do not currently have the acceptance
evidence required by the governing plan. Item 3 is evidenced, and item 7 is enforced and has
same-engine measurement evidence, but those facts do not repair the premise.

The audit also found two substantive conflicts between `plan.md` and accepted governing decisions:

1. Gate A item 9 requires replay of the smaller, still-failing, path-preserving stock-build
   reproducer required by item 8. `plan.md` claims W1 alone delivers item 9 while explicitly
   deferring item 8.
2. W1.3 calls for a primary first-divergent-token verdict and a numeric-margin localization, but
   F-10 requires repeatability, exact-tie classification, a reviewed near-tie policy, and a
   reviewed numerical policy in that order. The committed v0 policy marks both later policies
   unavailable, making the first unavailable stage terminal. Production cannot currently reach a
   token comparison or numerical verdict.

Do not start W1. This record changes no normative semantics, comparison policy, or Gate A
acceptance criterion.

## Repository state audited

The code and evidence were audited at `0dc42b3` on
`feat/llama-cpp-proof-spike`. That commit adds only the requested execution plan and README link;
the implementation under audit is otherwise the preceding `0ef1402` tree.

The root workspace includes the reference adapter but excludes the Candle and llama.cpp nested
workspaces. `cargo metadata --no-deps --format-version=1 --locked` lists
`inferspec-reference-adapter` but neither `inferspec-candle-adapter` nor
`inferspec-llama-cpp-adapter`.

## Acceptance-item results

| Item | Result | Evidence |
|---|---|---|
| 1. 1,000 generated in-profile fixtures are structurally valid | **Open** | `crates/gen/src/lib.rs` is a 54-byte documentation stub. The checked-in `fixtures/` inventory contains only `golden/v0/exact-zero.json` and `golden/v0/projected-nontrivial.json`. There is no generator, corpus of 1,000 cases, or structural-validation run to establish the required denominator and result. |
| 2. At least 99% load on all initial adapters, or every failure has a typed explained cause | **Open** | No Gate-A-scale fixture corpus exists, so there is no adapter-by-adapter load-rate numerator or denominator. A repository search found no recorded 99% load result or load-campaign report. The reference adapter has one constructed-fixture subprocess contract test; Candle has a bounded stock-contract test; llama.cpp remains paused at the unresolved upstream UBSan checkpoint. Those proofs do not constitute an all-initial-adapter load campaign or typed explanation for every campaign failure. |
| 3. Reference and independent validator agree on the golden suite | **Satisfied by current focused evidence** | `cargo test -p inferspec-reference --test f06_validator --locked` passed all 3 tests: generated goldens match the Rust reference, Python validator unit tests pass, and the independent validator agrees on both golden cases while rejecting all five deliberate fault variants. |
| 4. Two clean reference adapters produce zero unresolved divergences | **Open** | No two-adapter differential campaign or zero-unresolved-divergence result is recorded. The Candle evidence record expressly says no Candle-versus-reference comparison was run or authorized. The llama.cpp stock path is `PAUSE` pending an upstream/repin review. Separately, the only committed production comparison profile returns `PolicyUnavailable(NearTie)` before token or numeric comparison, so it cannot produce the required differential verdict. |
| 7. Same-engine repeatability is measured before differential judgment | **Satisfied by current control evidence** | F-10 makes `StableRepeatability` opaque and requires it in `Comparator::prepare`; its focused tests passed (`cargo test -p inferspec-oracles --locked`: 8 unit, 3 integration, 1 compile-fail doc test). The current isolated Candle contract also passed all 12 tests, including three fresh stock subprocesses measured through `RepeatabilityProbe` before comparison. |

The first sandboxed Candle test attempt could not read the host CPU model through `sysctl` and
therefore failed six host-identity tests. Re-running the identical isolated test with host CPU
identity available passed all 12 tests. This is recorded as an audit-environment limitation, not
an adapter finding.

## Evidence commands

The following commands were run on the audited tree:

```sh
cargo test -p inferspec-reference --test f06_validator --locked
# 3 passed; 0 failed

cargo test -p inferspec-oracles --locked
# 8 unit tests, 3 integration tests, and 1 compile-fail doc test passed

cargo test -p inferspec-reference-adapter --test subprocess_contract --locked
# 4 passed; 0 failed

cargo test --manifest-path adapters/candle/Cargo.toml --test stock_contract --locked
# 12 passed; 0 failed, when run with host CPU identity available

cargo metadata --no-deps --format-version=1 --locked
```

The evidence records consulted were
[`candle-stock-spike-evidence.md`](candle-stock-spike-evidence.md) and
[`llama-cpp-b9986-ubsan-review.md`](llama-cpp-b9986-ubsan-review.md). The former limits its proof
to the Candle integration seam and same-engine repeatability; it expressly disclaims a
Candle-versus-reference observation comparison. The latter records the llama.cpp stock path as
`PAUSE` until the listed source, identity, repeatability, parity, ASan, UBSan, clean-checkout, and
portability conditions are rerun for a reviewed replacement identity.

## Governing-plan conflicts

### Item 8 is a prerequisite of item 9

The governing plan's Gate A list requires, in order:

8. "The reducer produces a smaller still-failing, path-preserving stock-build reproducer."
9. "A clean checkout can replay that reproducer with one command."

`plan.md` instead scopes items 5, 6, and 9 while deferring item 8, and its W1.3 exit criterion
labels replay of a known divergence as Gate A item 9. A known divergence may be useful W1 evidence,
but it is not the item-8 reproducer required by the normative text. The plan must not claim Gate A
item 9 until item 8 is complete, unless the architect changes the governing criterion through an
explicit successor process.

### W1.3 conflicts with the accepted F-10 comparison boundary

F-10's preparation order is strict: repeatability, exact tie, reviewed near tie, reviewed
numerical comparison. Its committed canonical profile defines both near-tie and numerical policies
as `unavailable`; the first unavailable stage is terminal. The production API has no tolerance
constructor or policy override, and F-10 requires any future numerical policy to be a new
architect-reviewed canonical artifact.

The W1.3 report sequence omits the exact-tie and reviewed-policy gates, then demands the first
divergent token as the primary verdict and a numeric threshold crossing. This would bypass the
current F-10 boundary. The exact-match distinction proposed in `plan.md` may inform a future
policy, but it does not authorize production token comparison under the immutable current profile.

### Historical-demonstration sequencing needs an explicit boundary

W4 names fixed historical llama.cpp defects and is described as depending on W0 and W1. The
governing plan places historical-bug reproduction in Phase B, after Phase A/Gate A. The execution
diagram is ambiguous about whether W4 is a post-W2.4 Gate-A control or an early Phase-B activity.
This ambiguity is not needed for the `PAUSE` decision above, but the revised plan must state that
W4 cannot make a Phase-B claim or start as Phase-B work before Gate A is complete, unless a
separately authorized Gate-A control scope is defined.

## Required human decision

Revise `plan.md` before W1 is authorized. The revision must:

1. include Gate A items 1, 2, and 4 as open acceptance work, with executable evidence plans;
2. remove the claim that W1 alone satisfies Gate A item 9 while item 8 is deferred, or obtain a
   governing-plan amendment from the architect;
3. obtain the required architect-reviewed canonical comparison-policy successor before any W1.3
   token or numeric verdict, while preserving the F-10 repeatability and tie gates; and
4. clarify whether W4 is a bounded Gate-A control or deferred Phase-B historical work.

Until then, the correct disposition is `PAUSE`; W0 may remain an independent evidence probe, but
W1 and later dependent workstreams must not begin.
