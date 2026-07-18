# InferSpec product validation and expansion plan

- **Status:** Approved for product-discovery preparation; product value remains `UNVALIDATED`
- **Research snapshot:** 2026-07-16
- **Approval date:** 2026-07-18
- **Decision owner:** InferSpec architect
- **Governing plan:** `inferspec_final_flexible_plan.md`
- **Repository evidence snapshot:** `feat/llama-cpp-proof-spike` at
  `dc70d8e543d7998ea74359951d449551647c4afd`, before the draft companion below
- **Approved direction companion:** [`thin-layer-adoption-plan.md`](thin-layer-adoption-plan.md),
  which preserves future options but authorizes no implementation or product claim
- **Scope:** Validate whether InferSpec creates repeated external value before broad product
  expansion

This record does not change the immutable v0 profile, D1-D16, Gate A acceptance, comparison
semantics, disclosure policy, security policy, or the ordering of Phases A-E. Product-validation
thresholds below are decision aids. They are not numerical comparison tolerances or conformance
policy.

## Research recommendation

**Recommend continuing product discovery while completing Gate A. Do not claim broad product
validation yet.**

This recommendation is not an architect gate decision. The llama.cpp external-engine disposition
remains `PAUSE` at its unsuppressed-UBSan checkpoint, and no Gate B execution begins until Gate A
passes.

Published studies and public incidents establish that silent correctness, state, backend, and
performance regressions occur in major LLM and deep-learning stacks. Valid-case generation and
differential testing have produced maintainer-confirmed bugs in related deep-learning systems.
Neither fact proves InferSpec's profile, product, or market.

What remains unproven is the product thesis:

> Will inference-runtime and deployment teams keep InferSpec in a real upgrade or release workflow
> because it finds or explains failures better than their existing tests and scripts?

InferSpec is not for every AI user. The strongest initial wedge is narrower:

> Before merging or deploying an inference-runtime change, produce independently checkable
> correctness evidence, the earliest observable divergence, and a path-preserving stock-build
> replay capsule.

The project should compete on verdict trustworthiness and maintainer actionability, not on prompt
benchmark count, engine count, tokens per second, or dashboard polish.

## Current evidence and confidence

| Question | Current evidence | Confidence | Planning implication |
|---|---|---:|---|
| Does the target defect class exist? | Studies and current issues document silent and state-dependent failures in several major stacks | High for the defect class, not every stack | Continue technical proof |
| Can validity-aware differential testing find accepted DL-system bugs? | NNSmith and NeuRI report many confirmed or fixed defects outside InferSpec's exact LLM profile | Moderate for transfer to InferSpec | Test the method through Gate A/B |
| Does InferSpec currently outperform a simple comparison script? | Not tested | None | Require a baseline duel |
| Will maintainers replay InferSpec capsules? | Not tested | None | Require blind replay trials |
| Will external teams keep it in CI or release qualification? | Not tested | None | Require recurring use |
| Will an organization pay? | Public issue activity proves pain, not budget | Low | No commercial claim |
| Is it useful to ordinary application developers? | Their main jobs are model quality, latency, cost, and API reliability | Low | Do not target initially |

The evidence supports a recommendation to continue the technical proof. Product value remains
**UNVALIDATED**. This does not override any current `PAUSE`, authorize Gate B, or support a universal
platform or commercial-service claim.

## Live repository truth

The product plan must start from what exists, not from the long-term architecture:

- The README correctly says that no engine conformance claims are available.
- The CLI currently prints a proof-phase message rather than offering a user workflow.
- `crates/gen` and `crates/reduce` are placeholders.
- Numerical and near-tie comparison policies are intentionally unavailable.
- There is no InferSpec benchmark implementation.
- F-08 is process and resource containment, not network, filesystem, identity, or hostile-artifact
  isolation.
- Candle provides a validated stock execution seam and repeatability evidence, not cross-engine
  conformance.
- The llama.cpp UBSan failure is useful upstream and portability evidence, but a generic sanitizer
  found it. It is not proof that InferSpec's mathematical oracle discovered an inference-semantic
  defect.
- Gate A still requires generated fixtures, seeded faults, negative controls, scientific
  comparison controls, reduction, and one-command replay.

InferSpec is therefore around partial L0 of the governing plan. L3 remains the committed thesis
proof. L4 is the first level that establishes repeated external usefulness.

## Evidence that the problem is real

### Empirical research

[The Foundation Cracks](https://arxiv.org/abs/2506.12320) studied 313 bug-fixing commits and 7,748
tests from Transformers and vLLM. It reports that bugs escaped because of inadequate test cases
(41.73%), missing test drivers (32.37%), and weak test oracles (25.90%). Incorrect functionality
was especially important in vLLM, and the authors recommend stronger semantic oracles and more
varied cases. The study is limited to two libraries and a 2024 commit window, so it validates the
problem class rather than InferSpec's market.

[NNSmith](https://arxiv.org/abs/2207.13066) reports 72 new compiler/runtime bugs, 58 confirmed and
51 fixed. [NeuRI](https://arxiv.org/abs/2302.02261) reports 100 bugs, 81 fixed or confirmed. These
results support validity-aware generation and differential testing. They do not prove that users
need InferSpec's interface or will maintain its adapters.

### Current operational incidents

Representative public cases show the exact forms of work InferSpec may reduce:

- [vLLM #28839](https://github.com/vllm-project/vllm/issues/28839) describes severe evaluation loss
  and apparent cross-request output contamination under pipeline parallelism. Triage required
  environment capture, batching experiments, backend changes, and reduced request sequences.
- [llama.cpp #23612](https://github.com/ggml-org/llama.cpp/issues/23612) describes intermittent
  garbled SYCL output. The investigation involved rebuilds, flags, restarts, memory observations,
  and performance comparisons before
  [fix PR #24476](https://github.com/ggml-org/llama.cpp/pull/24476) merged.
- [llama.cpp #23758](https://github.com/ggml-org/llama.cpp/issues/23758) describes a checkpoint that
  converts successfully to GGUF but produces garbled output while an official checkpoint works.
- [ONNX Runtime #26407](https://github.com/microsoft/onnxruntime/issues/26407) describes incorrect
  LayerNormalization output and later evidence of in-place input overwrite in oneDNN execution.
- [PyTorch #120462](https://github.com/pytorch/pytorch/issues/120462) reports a compiled transformer
  becoming unusable and shows the maintainer need for a better reproducer.

These incidents validate recurring pain. They do not show that an additional tool will be adopted.

## Target users

### Primary initial users

| Segment | Job to be done | Current workaround | Hypothesized relevance |
|---|---|---|---|
| Runtime and backend maintainers | Turn wrong or garbled output into the first divergent operation and a minimal stock reproducer | Manual scripts, bisection, disabling backends, custom debug builds | Primary hypothesis |
| Self-hosted inference platform teams | Qualify engine, compiler, driver, and configuration upgrades before deployment | Pin, rollback, canary, task evaluation, native benchmarks | Primary hypothesis |
| Model conversion and quantization teams | Prove that a derived artifact preserves declared semantics | Prompts, perplexity, Optimum, Polygraphy, manual tensor checks | Adjacent hypothesis |
| Hardware and compiler teams | Establish correctness before comparing optimized execution | Operator tests, vendor tools, internal qualification suites | Adjacent hypothesis |

DV-01 and DV-03 must test these hypotheses. Runtime maintainers may become credibility and
distribution partners. Platform, conversion, and hardware teams may become buyers because they own
deployment risk and private artifacts. Neither role is currently validated.

### Later users, only if evidence selects the branch

- Serving-isolation engineers testing KV reuse, cancellation, request-slot reuse, and tenant
  boundaries.
- Regulated teams needing signed, reproducible evidence for a frozen profile.
- Engine vendors requesting continuous release checks.

### Users not targeted initially

- Ordinary API users who do not control the runtime.
- Application developers choosing which model is more capable.
- Prompt-evaluation and model-quality teams.
- Teams wanting only latency or throughput numbers.
- General AI red-team teams focused on prompt injection or harmful model behavior.
- Users requiring arbitrary architectures, quantization formats, GPUs, MoE, or distributed serving
  before the core proof succeeds.
- Organizations asking for an absolute "no leakage" guarantee.

## Competitive boundary

InferSpec has substantial overlap with mature tools. It should integrate with them or compete in a
head-to-head trial, not duplicate them.

| Existing tool | What it already does well | InferSpec must not duplicate | Potential InferSpec contribution |
|---|---|---|---|
| [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) | Multi-backend comparison, ONNX inspection, subgraph extraction, failure reduction, TensorRT tactic isolation | Generic ONNX/TensorRT comparison and model surgery | Native LLM profiles, independent reference adjudication, canonical observations, dispatch-preserving stock capsules |
| [ONNX backend tests](https://onnx.ai/onnx/repo-docs/ImplementingAnOnnxBackend.html) | Operator and model conformance for ONNX backends | Generic ONNX conformance | Native non-ONNX decoder state and engine-path evidence |
| [PyTorch accuracy minifier](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor_minifier.html) | Reduced compiler reproducers | PyTorch compiler minimization | Cross-engine evidence and profile-governed reduction |
| [Hugging Face Optimum](https://huggingface.co/docs/optimum-onnx/en/onnx/package_reference/export) | Export and output validation for ONNX-family workflows | General conversion pipeline | Independent semantics, N-way triage, path evidence, and replay identity |
| [MLPerf Inference](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | Audited quality and performance methodology | Certification, public rankings, standard benchmark governance | Correctness and bug localization before performance admission |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Model capability evaluation over many tasks and backends | Prompt suites, answer scoring, leaderboards | Engine implementation correctness before task evaluation |
| [vLLM benchmarks](https://docs.vllm.ai/en/latest/benchmarking/cli/) and [GuideLLM](https://github.com/vllm-project/guidellm) | Serving load, TTFT, TPOT, inter-token latency, throughput, SLO sweeps, reports | Endpoint load generation and performance dashboards | Bind imported measurements to a build that already passed conformance |
| [Optimum-Benchmark](https://github.com/huggingface/optimum-benchmark) and [llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark) | Multi-backend and distributed performance orchestration | Broad hardware matrices and experiment infrastructure | Correctness qualification and reduced failure evidence |
| [NNSmith](https://github.com/ise-uiuc/nnsmith) and [NeuRI](https://arxiv.org/abs/2302.02261) | Valid graph generation and differential compiler testing | Generic operator generation | Versioned LLM semantics, stateful scenarios, and maintainer replay |
| [NsJail](https://github.com/google/nsjail), [gVisor](https://github.com/google/gvisor), and [Firecracker](https://github.com/firecracker-microvm/firecracker) | Mature Linux and microVM isolation | A custom sandbox runtime | Compose and verify an inference-specific containment profile |
| [ModelScan](https://github.com/protectai/modelscan) and [safetensors](https://github.com/huggingface/safetensors) | Artifact scanning and safer tensor serialization | Generic model-file scanning | Runtime containment, leakage canaries, and evidence redaction |

### Closest direct competitor

[infer-check](https://github.com/NullPointerDepressiveDisorder/infer-check) currently presents the
closest direct headline: finding correctness bugs that performance benchmarks miss. The code
claims below were inspected at commit
[`bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb`](https://github.com/NullPointerDepressiveDisorder/infer-check/commit/bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb).
Its size is not a reason to ignore it.

Its inspected implementation provides backend comparison, quantization sweeps, determinism and
concurrency checks, reports, token-string comparison, text similarity, and log-probability
heuristics. Its
[`Prompt`](https://github.com/NullPointerDepressiveDisorder/infer-check/blob/bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb/src/infer_check/types.py#L39-L52)
defaults to a random identifier, while
[`InferenceResult`](https://github.com/NullPointerDepressiveDisorder/infer-check/blob/bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb/src/infer_check/types.py#L55-L68)
defaults to a wall-clock timestamp. Its divergence code uses
[`SequenceMatcher`](https://github.com/NullPointerDepressiveDisorder/infer-check/blob/bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb/src/infer_check/analysis/divergence.py#L101-L125)
for text similarity and calls a selected-token probability calculation
[`kl_divergence`](https://github.com/NullPointerDepressiveDisorder/infer-check/blob/bf8cd7d49e80a1e8155c80ff279f5740d36a9bdb/src/infer_check/analysis/divergence.py#L26-L64),
although it does not compare complete normalized categorical distributions.

InferSpec should not compete on more prompt suites, semantic-answer heuristics, HTML reports, or
quantization breadth. It must demonstrate that immutable mathematical profiles, independently
implemented validation, exact identities, stock-path evidence, and path-preserving reduction lead
to more trustworthy and actionable results.

## Defensible product properties

InferSpec is differentiated only if all of these survive implementation and external testing:

1. Exact versioned mathematical profiles rather than implicit baseline behavior.
2. A scalar normative reference plus a separately implemented validator.
3. The ability to suspect the reference rather than treating one engine as unquestionable truth.
4. Canonical pre-sampling numerical observations instead of text-only output similarity.
5. Exact tokenizer, model, scenario, artifact, adapter, binary, and build identities.
6. Same-engine repeatability and negative controls before differential judgment.
7. Reviewed equivalence relations with no universal invented tolerance.
8. Earliest-divergence localization.
9. Stock versus instrumented identity and explicit dispatch evidence.
10. Structure-aware, path-preserving reduction.
11. One-command stock-build replay with raw evidence and hashes.
12. Typed unsupported, containment, protocol, resource, and incomplete-observation outcomes.
13. Performance or leakage results bound to the same qualified execution identity.

If InferSpec becomes only a cross-backend output comparator, stop the broad product direction. That
problem is already served.

## Product hypotheses

| ID | Hypothesis | Current state | Cheapest credible test |
|---|---|---|---|
| H1 | Target teams experience expensive inference correctness or upgrade incidents repeatedly | Supported by secondary evidence | Incident-based interviews |
| H2 | Existing native tools leave a localization or replay gap | Plausible, not proven | Historical baseline duel |
| H3 | InferSpec reduces diagnosis or produces findings a simple baseline misses | Unproven | Three comparative pilots |
| H4 | A non-author can replay and understand the capsule | Unproven | Blind replay trial |
| H5 | Adapter maintenance is sustainable across upstream releases | Unproven | Independent adapter/update exercise |
| H6 | A team will retain InferSpec in CI or release qualification | Unproven | Recurring pilot |
| H7 | There is a commercial buyer for private or hardware qualification | Unproven | Budget-owner pilot discussion after H3-H6 |

## Validation program

The scientific gates and demand gates are independent. A technically valid system can remain a
research project if nobody retains it. Strong interview demand cannot waive scientific evidence.

### DV-01 - Incident-based interviews

Interview 15 qualified people:

- 5 runtime or backend maintainers;
- 5 self-hosted inference or platform engineers;
- 3 model-conversion, model-publishing, or quantization engineers;
- 2 serving-isolation or security engineers.

Freeze the recruitment frame before outreach. Select candidates by role and responsibility, not by
whether they have already reported a public bug. No more than three completed participants may be
known authors of a relevant public issue. Within each segment, record the ordered candidate list
and sourcing channel before learning incident history. Replace a decline or nonresponse only with
the next candidate from the same segment and channel. Report contacted, declined, nonresponsive,
excluded, and completed counts by segment.

A qualifying incident for the initial wedge must involve an unintended correctness,
state-isolation, or conversion outcome after a runtime, artifact, compiler, driver, hardware, or
configuration change. Record performance-only regressions in a separate exploratory category.
They do not satisfy the initial-wedge continuation threshold. General dissatisfaction with model
quality, price, or API behavior does not qualify.

Ask about the most recent real incident rather than whether the product sounds useful:

- What changed immediately before the problem?
- How was the failure discovered?
- How long did reproduction and localization take?
- Which versions, backends, caches, or features were disabled or rolled back?
- Which evidence did the maintainer or release owner accept?
- Which artifacts could not leave the organization?
- What existing check should have blocked the change?
- Which command or report would they trust enough to make a release decision?

**Continue signal:** at least 8 describe a qualifying correctness, state-isolation, or conversion
incident in the previous year, at least 5 describe more than four engineer-hours of diagnosis for
one of those incidents, and at least 3 can provide a historical case or concrete private pilot.
Report performance-only incidents separately as evidence for a possible later branch, never as a
substitute for demand for the initial wedge.

**Narrow signal:** pain is concentrated in one family such as conversion or cache state.

**Stop broad product signal:** fewer than 4 report a qualifying incident in the previous year,
nobody provides a real case, or the only requested outcome is performance data already available
elsewhere.

These are product-discovery thresholds, not scientific comparison policy. Record raw anonymized
counts and reasons instead of rounding qualitative feedback into a score.

### DV-02 - Pre-registered historical corpus and baseline duel

Before inspecting likely InferSpec compatibility or implementing case-specific support, freeze the
candidate-universe protocol: source repositories, search window, issue and pull-request queries,
language policy, root-cause taxonomy, inclusion and exclusion rules, and stratum quotas summing to
10. Also freeze a deterministic fallback order for any stratum that lacks enough eligible cases.
The search window must end before the protocol is frozen. Export the full candidate list returned
by that protocol and retain its digest. Two reviewers must apply the frozen eligibility rules
without using an InferSpec run or expected InferSpec outcome. Resolve disagreements under a
predeclared rule. Within each eligible root-cause and engine stratum, use deterministic digest
ordering and the frozen quotas to select exactly 10 historical bugs across at least three
root-cause families, within Gate B's allowed range. Record inclusion, exclusion, expected path,
affected and fixed revisions, and which results are expected to be unsupported. Later discovery
that a selected case is unsupported remains coverage evidence and does not permit replacement.
Report recall as both an absolute count and a denominator-aware proportion.

Split the corpus before running InferSpec:

- five development cases that may guide one focused implementation or oracle-repair cycle;
- five untouched holdout cases used only after the implementation, policies, exclusions, baseline
  procedures, and measurement rules are frozen.

Freeze a stratified allocation rule before assigning cases. Stratify by root-cause family, engine
or runtime target, baseline applicability, and difficulty estimated only from the pre-existing
public reproducer and build requirements. Use a deterministic digest ordering within strata rather
than manual placement. Require every principal root-cause family to appear in both development and
holdout, and require at least two engine or runtime targets in each subset. Publish the frozen
allocation inputs and resulting split before execution.

Gate B acceptance is evaluated over the full pre-registered corpus under the governing plan. The
product comparison is evaluated separately on the holdout cases. A failure discovered on holdout
may inform later work, but it may not be repaired and rescored as part of the same product trial.

For every applicable case compare:

1. the engine's native tests and documented workflow;
2. a small final-output or final-logit comparison baseline;
3. InferSpec;
4. Polygraphy, Optimum, the PyTorch minifier, or infer-check when the case fits their scope.

Measure:

- setup time;
- completion and unsupported rate;
- detection and unresolved-alert outcome;
- time to first reproducible failure;
- time to earliest useful divergence;
- false leads and human triage minutes;
- reduction ratio and whether the decisive dispatch path survived;
- stock-build replay success;
- amount of author assistance required.

Before timing, freeze exact start and stop events for environment provisioning, first deterministic
failure, earliest useful divergence, and maintainer-ready stock capsule. Report provisioning and
diagnosis separately. Run each baseline on the same hardware, artifact, engine revisions, and
predeclared documentation allowance.

Predeclare operator assignment and training allowance for each tool. An operator must either have
documented prior use of that tool or pass the same frozen practice task before the timed cases. The
InferSpec author may not be the sole operator for competing tools. Report training separately from
diagnosis. If no suitably prepared independent operator is available for an applicable competitor,
label that comparison exploratory and do not use its timing for a product go or stop decision.

Freeze one per-case diagnosis budget `T` from development evidence before holdout. A supported run
that times out or fails to produce a comparable stock reproducer is assigned `T` in the paired time
summary and is also counted as a failure. A case declared unsupported before holdout is excluded
from the paired time statistic but remains in capability coverage and recall denominators. A case
may not be reclassified as unsupported after its result is observed. If no baseline can represent a
case, report it as not applicable rather than crediting InferSpec with a baseline win. The architect
must ratify `T`, comparable-reproducer requirements, and all exclusions before holdout execution.

Gate B's existing acceptance remains normative: at least five historical bugs across three
families, with stock replay and honest misses.

**Product continue signal:** on the holdout set, InferSpec either catches at least one qualifying
failure missed by every applicable baseline or reduces median time to a maintainer-ready stock
capsule by at least 50%, without increasing unresolved alerts. The architect must ratify this
product threshold before any holdout result is observed.

**Pivot-to-reducer signal:** detection is identical to the simple baseline, but InferSpec reduces
median time to a maintainer-ready stock capsule by at least 50% in the frozen holdout procedure.

**Stop broad conformance signal:** after the development-only repair cycle, InferSpec finds no
additional holdout failure **and** does not meet the frozen time-to-capsule threshold. Independently,
stop or pivot if InferSpec requires more author assistance than the applicable baseline. A
time-to-capsule win therefore cannot simultaneously satisfy both the continue and stop predicates.

### DV-03 - Comparative concierge pilots

Recruit three design partners from the interview pool. Each partner supplies a real historical
upgrade, conversion, backend, or state failure. Run their normal workflow and InferSpec against the
same case without hiding exclusions or unsupported capability.

Success requires:

- at least two cases meet DV-02's frozen unique-detection or time-to-capsule criterion;
- at least two participants can replay the final result without direct author intervention;
- at least one partner independently executes a second run on a different revision or adds the
  pilot check to a real CI or release checklist.

Compliments, stars, downloads, waitlists, and demo attendance are not adoption evidence.
Pilot participants and their cases may contribute to development evidence. They may not count as
the independent users or untouched cases required by DV-04.

### DV-04 - Blind actionability trial

Recruit three engineers who did not build InferSpec, did not participate in DV-01 or DV-03, and did
not see the selected cases. Require five eligible stock-build capsules that already pass their own
clean-checkout replay check and were never used to tune InferSpec's reports, CLI, replay
documentation, or usability. Draw them from the frozen DV-02 holdout or from a separately
pre-registered and sequestered capsule set, never from development cases. If fewer than five exist,
return `INSUFFICIENT_EVIDENCE` and do not claim DV-04 success. Assign each capsule to exactly one
engineer using deterministic digest order, with a 2/2/1 distribution and at least one capsule per
engineer. Freeze the assignment before any attempt. Allow only the repository documentation and a
written prerequisite sheet. The InferSpec author may not help during an attempt. Record:

- clean-checkout replay success;
- time to reach the recorded divergence;
- whether the report identifies the right subsystem;
- missing prerequisites and ambiguous terms;
- whether the stock/instrumented distinction is understood;
- whether the user can independently verify hashes and environment identity.

**Continue signal:** at least four of five capsule attempts replay from a clean checkout without
author assistance, and at least two of three engineers identify the predeclared responsible
subsystem from the report. Record provisioning time, replay time, and interpretation time
separately rather than hiding setup costs.

**Pivot signal:** replay works but author explanation is required. Prioritize CLI, reporting, and
reduction rather than adding engines.

**Stop productization signal:** fewer than four of five attempts replay, or fewer than two of three
engineers identify the responsible subsystem, after one usability repair cycle performed only on
development capsules. Any post-repair retest requires five new eligible untouched capsules and
three fresh engineers under the same frozen assignment rule. The failed capsule set may not be
rescored. If a fresh set is unavailable, return `INSUFFICIENT_EVIDENCE` rather than success.

### DV-05 - Adapter and maintenance economics

Have a contributor who did not create the current adapters:

- add one minimal final-logit CPU adapter or equivalent compatibility target;
- update Candle and llama.cpp across three revisions each: the current InferSpec pin, the current
  upstream revision at selection time, and one known-breaking or compatibility-changing transition;
- record implementation time, engine-specific exceptions, protocol changes, and failed upgrades.

Freeze all six revisions and the known-breaking selection rationale before the contributor starts.
Define an invasive patch as any required modification to upstream engine source outside an
InferSpec-owned bridge. Record elapsed engineering time and changed lines without turning either
number into a universal development-cost target.

Any external-blocker classification must be predeclared or made by the architect without seeing
the contributor's elapsed-time result.

Do not optimize for the fastest possible adapter. The question is whether the stable seams actually
remain stable under independent maintenance.

Use a study-specific effort budget, ratified before work begins: two engineering days for the new
minimal adapter and one engineering day for each compatible version update. Record unattended
build time separately from contributor time. These budgets are product-maintenance criteria, not a
claim about how long engine integrations should universally take.

**Continue signal:** all non-blocked revisions use the documented seams without normative protocol
or profile changes, without an invasive engine patch, and within the frozen effort budget. External
blockers such as the current llama.cpp UBSan defect remain typed `PAUSE` evidence rather than being
counted as adapter success.

**Pivot signal:** seams remain stable and non-invasive, but one or more compatible exercises exceed
the frozen effort budget. Keep adapters curated and in-tree rather than claiming a low-maintenance
plugin platform.

**Stop public plugin claim:** any ordinary compatible revision requires schema drift or an invasive
engine fork, or the contributor cannot complete the frozen exercise from the documented seams after
one documentation repair cycle and twice the frozen effort budget.

### DV-06 - Retention and commercial pull

Retention signals, from weakest to strongest:

1. a team provides a real artifact and engine revision;
2. someone reruns a capsule independently;
3. the evidence changes an upgrade, merge, rollback, or disclosure decision;
4. the team adds a recurring check;
5. the team requests another profile because the first one helped;
6. a maintainer accepts an InferSpec-generated reproducer;
7. a budget owner sponsors a private qualification pilot;
8. a pilot renews or expands.

Do not claim commercial validation from open-source activity. Commercial exploration begins only
after H3-H6 have supporting evidence.

## Integrated execution horizons

### Now - one 1-2 week product-discovery horizon

Keep the governing 70/20/10 allocation. Product discovery belongs in the exploratory portion and
must not block Gate A.

1. Freeze the initial wedge and target segments in this draft after architect review.
2. Create an interview evidence template with privacy and anonymization fields.
3. After separate DV-01 privacy and recruitment ratification, the human owner may freeze the
   interview-candidate list, schedule, and begin the 15 incident-based interviews. Recruitment
   delay leaves the demand gate pending but does not block an independently approved Gate A queue.
4. Prepare the DV-02 Gate B historical-bug selection, baseline, development/holdout, and measurement
   protocol, then return its human-owned inputs for separate ratification.
5. Only after a separately approved protocol lock, execute the frozen historical-case search and
   select exactly 10 cases without using InferSpec compatibility or outcomes to cherry-pick them.
6. Keep broader Gate A A4/A5 work and the reviewed llama.cpp upstream path in their separate
   architect-owned queues. Product-discovery approval does not activate either queue.

**Do not:** add CUDA, vLLM, quantization breadth, serving, a dashboard, badges, a hosted service, or
performance certification during this horizon.

### Next - Gate B as product falsification, only after Gate A

1. Complete Gate A without weakening its quality floor.
2. Record an explicit Gate A decision that authorizes Phase B.
3. Run the pre-registered historical corpus.
4. Run the baseline duel and record honest misses.
5. Conduct three comparative concierge pilots.
6. Conduct blind replay trials with independent people and holdout capsules.
7. Hold a combined scientific and demand review.

The combined decision is one of:

- **CONTINUE:** the system is scientifically discriminating and creates external workflow value;
- **NARROW:** retain the valuable reducer, conversion, state, or engine-specific profile;
- **PIVOT:** change the target user or strongest bug family without weakening scientific standards;
- **KEEP AS RESEARCH:** technically valuable, but no durable external workflow exists;
- **STOP BROAD PRODUCT:** simpler tools are equally actionable and users do not retain InferSpec.

### Later - expansion earned by observed pull

Select one branch only after Gate C and demand evidence:

| Observed pull | Expansion branch |
|---|---|
| Runtime maintainers repeatedly request release checks | Continuous conformance and regression qualification |
| Conversion defects dominate | Phase D2 conversion and one deliberately selected quantization family |
| Cache, cancellation, or cross-request failures dominate | Phase D3 serving isolation with vLLM or SGLang |
| Hardware/backend defects dominate | Phase D4 Linux/CUDA and dispatch-aware kernel qualification |
| Regulated teams require durable evidence | Signed local or on-premise reports after the underlying profiles are proven |
| External adoption stays weak | High-value open-source research infrastructure, not a forced business |

Performance should be imported from or cross-checked against established harnesses. InferSpec owns
the rule that the exact measured build must first pass the matching conformance profile. It should
not own another endpoint load generator or public leaderboard.

Leakage work should claim only that no leakage was observed under an explicit threat model and
profile. It should compose mature isolation primitives rather than building a custom sandbox.
[The Early Bird Catches the Leak](https://arxiv.org/abs/2409.20002) and
[PROMPTPEEK](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/)
motivate distinct cross-tenant KV-cache and timing experiments.
[LeftoverLocals](https://arxiv.org/abs/2401.16603) motivates a separate GPU local-memory-residue
threat. Evidence for one mechanism may not be used to claim coverage of another.

## Go, pivot, and stop rules

### GO toward a product

Require all of:

- Gate A complete, including real generation, scientific controls, reduction, and replay;
- Gate B acceptance on the pre-registered corpus;
- a demonstrated advantage over the simple/native baseline on real cases;
- independent replay by external users;
- at least one recurring CI or release-qualification use;
- one maintainer-confirmed novel finding before claiming the core thesis;
- repeated findings or durable external use before claiming infrastructure status.

### PIVOT to the narrowest useful product

Pivot when:

- users value reduction and replay more than conformance profiles;
- findings cluster in conversion, state transitions, tokenizer behavior, or one engine;
- adapter maintenance supports curated integrations but not a public plugin ecosystem;
- performance or security teams want InferSpec identity and qualification around their existing
  tools rather than new measurement engines.

The strongest fallback product is maintainer triage and reproducer automation.

### STOP the broad platform thesis

Stop or keep only the useful research components when, after one focused repair cycle:

- the historical corpus does not meet Gate B;
- Gate A's unresolved negative-control or reference-agreement requirements are not met;
- any case presented as successfully reduced does not preserve the predeclared decisive dispatch
  path;
- the holdout duel meets none of DV-02's frozen detection, time-to-capsule, or assistance criteria;
- DV-04 misses its replay or subsystem-interpretation thresholds after the allowed development-only
  usability repair;
- no qualified interviewee provides a real pilot;
- no partner retains the check after the supervised pilot;
- findings are expected quantization quality changes rather than implementation defects.

Stopping the product thesis does not erase the value of the reference, fixture identities, runner,
or evidence formats. It prevents those components from being misrepresented as a universal
platform.

## Human-owned work

The architect or another human must:

- approve this product-validation gate and any product-discovery thresholds;
- identify or introduce interview candidates;
- approve interview privacy, recording, and anonymization policy;
- personally conduct or participate in problem interviews where trust or confidential workflows
  matter;
- approve any external disclosure or maintainer communication;
- approve new numerical, safety, performance, or scientific policy;
- make the post-Gate C expansion choice.

Agents may prepare private research materials, run local comparisons, analyze anonymized evidence,
and implement approved tasks. They may not manufacture user validation, contact people, publish
findings, or treat compliments as adoption.

## Approval record

On 2026-07-18, after reviewing the research conclusion, validation thresholds, competitor evidence,
and independent audit result, the architect responded `Continue`. This approves the initial wedge,
target segments, and preparation of DV-01 and DV-02 materials.

This approval does not authorize DV-01 interview-candidate identification or outreach until the
privacy, consent, recruitment, and storage protocol is separately ratified. It does not authorize a
DV-02 historical-case search until the sources, queries, taxonomy, quotas, fallback rules, and
locking procedure are ratified. It also does not authorize Gate B execution, broader Gate A work,
external-engine promotion, an upstream issue or pull request, publication, numerical comparison
policy, or a change to the llama.cpp `PAUSE`.

On 2026-07-18, after receiving the recommendation to run DV-01 before broader validation work, the
architect responded `works, lets continue with that`. This approves implementation and audit of the
offline DV-01 policy, lock, record-validation, and deterministic aggregation tooling. It does not
ratify a real trial, name an encrypted storage system, supply a candidate roster, or authorize
candidate identification, outreach, recording, private-artifact transfer, or publication.

## Review record

At the combined scientific and demand review, record:

```text
Date:
Scientific gate reached:
Demand gate reached:

Interview sample and segments:
Qualifying incidents:
Pilot commitments:
Historical cases attempted:
Historical cases reproduced:
Baseline comparison results:
Independent replay results:
Maintainer outcomes:
Recurring workflow adoption:
Commercial pull, if any:

What existing tools did better:
What InferSpec uniquely improved:
Unsupported regions:
Confidentiality constraints:
Highest human-triage cost:

Decision: CONTINUE | NARROW | PIVOT | KEEP AS RESEARCH | STOP BROAD PRODUCT
Scope entering Now:
Scope remaining Next:
Options returned to Later:
Owner:
```

## Research sources

- [The Foundation Cracks](https://arxiv.org/abs/2506.12320)
- [NNSmith](https://arxiv.org/abs/2207.13066)
- [NeuRI](https://arxiv.org/abs/2302.02261)
- [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [ONNX backend implementation and conformance](https://onnx.ai/onnx/repo-docs/ImplementingAnOnnxBackend.html)
- [PyTorch accuracy minifier](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor_minifier.html)
- [Hugging Face Optimum ONNX export validation](https://huggingface.co/docs/optimum-onnx/en/onnx/package_reference/export)
- [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)
- [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)
- [GuideLLM](https://github.com/vllm-project/guidellm)
- [Optimum-Benchmark](https://github.com/huggingface/optimum-benchmark)
- [llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark)
- [infer-check](https://github.com/NullPointerDepressiveDisorder/infer-check)
- [The Early Bird Catches the Leak](https://arxiv.org/abs/2409.20002)
- [PROMPTPEEK](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/)
- [LeftoverLocals](https://arxiv.org/abs/2401.16603)

## Recommendation

Approve the validation program, not broad expansion.

The next proof of usefulness is not more engines or more features. It is a real historical incident
where InferSpec produces an independently replayable, path-preserving result that the team's
existing workflow either missed or took materially longer to explain. Repeat that with external
users, and expansion is earned. Fail that comparison, and narrow or stop before building a product
for nobody.
