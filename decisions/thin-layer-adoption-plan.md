# InferSpec thin-layer adoption plan

- **Status:** CLI and CI first direction approved; product value remains `UNVALIDATED`
- **Research snapshot:** 2026-07-18
- **Approval date:** 2026-07-18
- **Owner:** InferSpec architect
- **Governing sources:** `inferspec_final_flexible_plan.md` and
  `decisions/product-validation-plan.md`
- **Scope:** Make InferSpec easy to adopt without placing it in the production request path

This document is a nonnormative companion to the governing plan. It does not change the immutable
v0 mathematical profile, D1-D16, Gate A acceptance, comparison policy, security policy, or the
ordering of Phases A-E. It does not authorize Gate B, a new engine, production instrumentation,
candidate outreach, or a public product claim.

## Decision in plain language

InferSpec should begin as an optional local command and CI release check, not as a server that sits
between an application and its inference engine.

The candidate workflow should answer one question:

> Before we accept an inference-engine, model-conversion, compiler, driver, or hardware change, did
> the declared inference behavior change, and can a maintainer replay the smallest useful failure?

This shape has no production latency overhead because production requests never pass through
InferSpec. It also minimizes privacy risk, deployment coupling, and the chance that the checker
becomes an availability dependency.

An always-on proxy, sidecar, collector, hosted service, or native SDK is a later option. None is
earned until real users show that local and CI checks are insufficient.

## Candidate users

InferSpec is not intended for every AI user.

### Candidate segments, ranked hypotheses

1. **Self-hosted inference platform and release teams** deciding whether an engine, driver,
   compiler, model image, or configuration upgrade is safe.
2. **Runtime and backend maintainers** who need an exact, small, stock-engine reproducer instead of
   a vague report that output became wrong or garbled.
3. **Model conversion, quantization, and publishing teams** checking whether a derived artifact
   preserves declared semantics.
4. **Hardware and compiler teams** qualifying an optimized execution path before measuring its
   speed.

The runner and the evidence consumer may be different people. A platform engineer may run
InferSpec, while an upstream maintainer consumes the resulting capsule.

### Not initial users

- application developers who only call a hosted API;
- prompt and model-quality teams;
- people seeking a chatbot leaderboard;
- performance-only benchmarking teams;
- teams that do not control or identify their model, runtime, build, or execution path.

DV-01 may reorder or eliminate every segment in this list. The project should narrow or stop if
qualified users do not retain it. It should not broaden its marketing to compensate for weak
evidence.

## Why a separate layer may be useful

Existing products already do important jobs:

- OpenTelemetry, MLflow, LangSmith, Phoenix, Weave, and Deepchecks record or evaluate application
  traces.
- vLLM, TGI, GuideLLM, and `llama-bench` report serving and performance metrics.
- `lm-evaluation-harness` evaluates model capability.
- Polygraphy, ONNX backend tests, Optimum, and PyTorch's minifier compare or reduce cases in their
  supported ecosystems.

InferSpec should integrate with those tools rather than recreate them. Its hypothesized gap is
exact native inference semantics, execution identity, first-divergence localization, and a
stock-build reproducer. DV-01 through DV-05 must test whether this gap is useful and defensible. If
InferSpec becomes only a final-text comparator, generic tracing tool, or dashboard, the broad
product direction should stop.

Public research and incidents show that the defect class is real. They do not prove that teams
will adopt InferSpec:

- [The Foundation Cracks](https://arxiv.org/abs/2506.12320) found inadequate cases, missing test
  drivers, and weak oracles across bug-fixing work in Transformers and vLLM.
- [NNSmith](https://arxiv.org/abs/2207.13066) and
  [NeuRI](https://arxiv.org/abs/2302.02261) found confirmed defects through validity-aware
  differential testing.
- [The Silent Hyperparameter](https://arxiv.org/abs/2605.19537) reports that inference-backend
  choice can materially affect reproducibility even when model weights and hardware are held
  constant. This is a recent preprint, not independent proof of InferSpec.
- Public incidents in [vLLM](https://github.com/vllm-project/vllm/issues/28839),
  [llama.cpp](https://github.com/ggml-org/llama.cpp/issues/23612),
  [ONNX Runtime](https://github.com/microsoft/onnxruntime/issues/26407), and
  [PyTorch](https://github.com/pytorch/pytorch/issues/120462) show the investigation burden and
  importance of exact reproduction.

Some of those incidents were found with simple prompts, existing evaluation tools, or manual A/B
tests. InferSpec creates product value only if it catches a qualifying failure that those methods
miss, or produces maintainer-ready evidence materially faster and with no extra unresolved alerts.

## Proposed minimum interface

The smallest candidate interface is deliberately small:

```text
InferSpec CLI
  + versioned profile
  + one or more isolated adapter executables
  + deterministic fixture or replay capsule
  + concise machine-readable result
```

It requires no:

- production proxy;
- long-running daemon;
- user account;
- hosted dashboard;
- model or prompt upload;
- inference-engine fork;
- permanent application instrumentation;
- production database.

The conceptual workflow is:

```text
Engine, model, or configuration change
                 |
                 v
       local or CI InferSpec check
                 |
          +------+------+
          |             |
        PASS           DIFFERENCE
          |             |
 concise verdict    repeatability and triage
 identity manifest         |
                            v
                  small stock replay capsule
```

Exact command names remain an implementation detail until the CLI task is approved. The target
experience is one explicit command with one profile or capsule, followed by a stable exit status.

### Pass path

On a clean pass, emit only:

- the profile and scenario identity;
- engine, adapter, model, tokenizer, binary, build, environment, and dispatch identities available
  under the profile;
- repeatability status;
- verdict and unsupported reasons;
- report and artifact digests.

Do not produce a large dashboard or require a person to inspect raw tensors.

### Failure path

On a supported difference:

1. confirm same-engine repeatability;
2. apply the profile's existing comparison and triage rules;
3. locate the earliest available divergence;
4. reduce only while preserving validity, failure, stock execution, and dispatch class;
5. produce a small capsule with exact identities and one stock-engine replay command;
6. keep engine-native logs private by default. Include only allowlisted, redaction-scanned material
   in a maintainer capsule after separate human export approval.

A maintainer should be able to investigate the capsule without installing a production agent or
receiving the original organization's private deployment.

## Progressive integration ladder

Each level must prove value before the next level begins.

| Level | Mode | Production request overhead | Evidence strength | Status |
|---|---|---:|---|---|
| L0 | Local CLI and deterministic capsule replay | None | Potentially high if the matching scientific gates pass | First candidate |
| L1 | CI, nightly, or release-qualification job | None | Potentially high if the matching scientific gates pass | First candidate |
| L2 | Import existing metadata or traces for offline workload shaping | None | Operational unless exact private content is authorized | Later, after demand |
| L3 | Asynchronous local metadata collector | Must be measured | Operational, incomplete if records drop | Later, separately approved |
| L4 | Optional inline proxy or sidecar | Measurable and privacy-sensitive | Behavioral, not full numerical conformance | Only if users require it |
| L5 | Engine-native diagnostic hooks | Potentially high and engine-specific | High local visibility but instrumented | Diagnosis only |

### L0 and L1: recommended default

- Run before an engine or serving-image upgrade is accepted.
- Run against small synthetic fixtures and promoted historical capsules.
- Execute stock engines behind the existing subprocess boundary.
- Keep all evidence local unless a human explicitly exports a reviewed capsule.
- Keep production application traffic completely independent of InferSpec.

This is the first integration direction recommended for architect review. The draft itself does
not authorize implementation.

### L2: offline import

Existing OpenTelemetry, MLflow, Phoenix, Weave, vLLM, or TGI data may later describe workload
shape. A metadata-only record may include provider class, length buckets, sampling-configuration
identity, concurrency shape, response status, and latency measurements.

Metadata cannot reproduce exact model behavior. Exact replay requires synthetic inputs or an
explicitly authorized private content capsule. InferSpec must label the distinction rather than
present approximate replay as exact replay.

### L3: asynchronous metadata collector

Build only if interviews and pilots show that offline CI cases miss important operational shapes.
The collector must be local, bounded, nonblocking, fail-open for production inference, and
fail-closed for scientific conclusions. A dropped or incomplete record cannot produce a passing
conformance result.

### L4: inline proxy or sidecar

An OpenAI-compatible proxy is attractive because many servers expose that API. It is not the
default because it:

- adds network and serialization work;
- can see prompts, outputs, headers, and credentials;
- becomes part of availability and cancellation behavior;
- provides inconsistent access to logits, caches, build identity, and execution paths;
- can make a behavioral result look stronger than its evidence supports.

If later built, it is a behavioral connector for response schemas, streaming, cancellation,
latency, and sampled shadow checks. It is not a substitute for the existing numerical adapter and
observation boundary.

### L5: native diagnostic hooks

Native hooks may help localize a failure but must use a separate instrumented identity. They are
never required for ordinary production traffic, never described as stock execution, and never the
sole evidence for an engine defect.

## Adapter and ecosystem direction

Keep the existing executable protocol as the stable adapter boundary.

| Stack | Recommended seam | Direction |
|---|---|---|
| Candle | Existing isolated Rust adapter with stock final logits | Preserve as the clean proof adapter |
| llama.cpp | Pinned public C API for conformance; stock CLI or server for replay | Keep paused until the current upstream safety blocker has a reviewed resolution |
| Transformers | Possible Python subprocess using direct `forward` | Candidate diagnostic seam only if demand and a later gate select it |
| vLLM | Possible public offline API or OpenAI-compatible server connector | Candidate serving seam only if serving evidence selects it |
| TGI | Possible generic HTTP, metrics, or trace connector | Prefer a generic seam unless retained demand justifies deeper work |
| Generic OpenAI-compatible server | HTTP and streaming behavioral contract | Broad connector, never a mathematical conformance claim |

Do not bind the Rust core to Python, HTTP, OpenTelemetry, or any one engine. Those are replaceable
connectors around the existing schemas, protocol, identities, and observation ABI.

InferSpec may later export a small result summary into existing CI and observability products. It
should not require those products and should not copy their tracing or dashboard features.

These are non-binding seam hypotheses. A later scientific and demand review must select or reject
them based on path visibility, maintenance cost, user pull, and the governing plan's branch rules.

## Proposed low-overhead contract

### Requirements proposed for separate approval

The current proof runner does not establish network isolation, filesystem isolation, credential
stripping, private-evidence retention, or hostile-artifact safety. The following properties are
requirements for a future user-facing task and security review, not current capabilities or a
change to the repository's security policy.

1. **Disabled means absent:** no production call, allocation, socket, thread, or credential belongs
   to InferSpec when it is not explicitly running.
2. **The proposed L0 and L1 workflow is out of band:** local and CI checks have no production
   request latency.
3. **No network by default:** profiles, fixtures, model artifacts, and evidence remain local.
4. **No automatic private-content capture or export:** production prompts, outputs, headers,
   credentials, weights, and private paths are not telemetry. Generated fixtures and explicitly
   approved local inputs and observations remain available for scientific replay.
5. **No engine fork:** ordinary stock execution stays separately identifiable from instrumented
   diagnosis.
6. **Small pass result, rich failure result:** storage and human attention grow only when evidence
   requires them.
7. **Typed incompleteness:** missing identity, dropped evidence, unsupported capability, timeout,
   and containment failure cannot silently become a pass.

### Do not invent a universal time budget

Teams have different release cadences and hardware. After the solution-blind DV-01 incident
questions are complete, the separate paper-test exercise may ask each participant for acceptable
local, pull-request, nightly, and release-check budgets. Those answers belong to the separate
solution dataset and do not affect DV-01 thresholds. Each DV-03 pilot must freeze its own
acceptable wall time, peak memory, artifact size, and setup time before the run.

A mode is admitted only when its paired baseline measurement fits the partner's frozen budget. The
project must record the observed distribution and uncertainty in the private evidence report, not
only the fastest run. Any public release remains separately human-reviewed and authorized. A later
common default may be proposed only after several independent pilots support it.

### Measure the whole cost

For every pilot, measure:

- installation and setup time;
- number of production source changes, configuration files, and new secrets;
- cold and warm engine startup time;
- total check wall time;
- peak CPU, memory, and accelerator use;
- artifact bytes created and retained;
- network bytes and destination, expected to be zero in the default mode;
- evidence drop or incomplete rate;
- false and unresolved alert burden;
- human triage time;
- time to a maintainer-ready stock capsule;
- adapter maintenance time across upstream revisions.

Compare the team's existing workflow and InferSpec on the same pinned case and environment. Keep
provisioning time separate from diagnosis time. Do not use an author-only best run as the product
number.

## Proposed privacy and failure isolation

Before a user-facing local or CI workflow may claim these properties, separately approved tasks
must implement and test them. The current runner's process and resource containment does not prove
the requirements below.

The proposed user-facing mode should:

- run with network access denied where the environment permits it;
- inherit no cloud, model-hub, inference, or telemetry credentials;
- use only explicitly mounted local artifacts;
- reject unknown, mutable, or identity-mismatched inputs according to the approved profile;
- keep private evidence outside Git;
- redact public summaries and require human review before export;
- use explicit retention and auditable deletion for private content;
- clean temporary artifacts on both success and failure;
- preserve raw evidence without presenting it as more complete than it is.

Use two explicit inventories:

1. **Private retained evidence:** approved scientific inputs, observations, identities, and logs
   belong in the architect-approved encrypted evidence store with named accessors and the ratified
   retention and deletion policy. After deletion, retain only the digest and deletion receipt that
   the approved policy permits. A digest records identity; it does not prove deletion.
2. **Disposable run material:** temporary directories, scratch tensors, unapproved logs, and
   intermediate files have a separate inventory and cleanup policy. A file moves into retained
   evidence only through an explicit promotion step before cleanup.

The exact storage, access, retention date, deletion behavior, and allowed post-deletion record are
human-owned DV-01 inputs. The current proof runner does not establish this lifecycle.

OpenTelemetry warns that GenAI input and output attributes may contain sensitive information. Its
[GenAI attribute registry](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/)
supports the decision to keep content capture off rather than treating telemetry as harmless.

If a later collector or proxy is studied, test it with canary secrets in prompts, outputs, headers,
environment variables, file paths, and model aliases. Scan logs, traces, metrics, crash reports,
temporary files, and exported artifacts. Kill or stall the evidence sink and verify that primary
inference continues while the evidence is explicitly marked incomplete.

Passing one leakage experiment does not justify a general "no leakage" claim. KV-cache isolation,
timing side channels, filesystem exposure, credential capture, and accelerator-memory residue are
separate threat models and separate future profiles.

## Product validation sequence

### Step 1: finish DV-01 demand validation

The protocol predeclares 15 segment slots, not people. The repository currently has no ratified
candidate roster, qualified participants, or outreach authorization. Only after the architect
ratifies every item in
[`Human approvals required before outreach`](dv01-incident-interview-protocol.md#human-approvals-required-before-outreach),
freezes the complete trial and recruitment locks, and verifies the independent witness may humans
contact the ordered candidates. Ask about the last real incident, not whether InferSpec sounds
useful.

Keep this stage solution-blind. Reconstruct the real incident, existing workaround, hands-on cost,
provisioning cost, accepted maintainer evidence, artifact constraints, and the check that should
have caught it. Do not ask whether the proposed CLI, CI job, proxy, capsule, or architecture sounds
useful.

Keep the existing DV-01 decision thresholds. Do not redefine them to favor this architecture.

### Step 2: paper-test the workflow

Use a static command-and-report example during a separate usability exercise only after the
incident questions are complete. Do not show it first, because that would lead participants toward
the proposed solution.

Record this exercise in a separate dataset that is excluded from DV-01 demand thresholds. Ask
participants to identify:

- where the command would run;
- who owns the pass or block decision;
- whether the runner and evidence consumer are different people;
- which inputs they can provide;
- which report fields are essential or unsafe;
- whether a local or CI-only tool fits the workflow;
- whether production code or a proxy would be rejected;
- whether artifacts must remain offline;
- the exact acceptable setup and pass-path resource budget;
- whether a final-output comparison was already sufficient;
- which step would prevent adoption.

This exercise improves the interface. It does not count as demand or adoption evidence.

### Step 3: complete the governing scientific gate in parallel

Complete Gate A under its existing acceptance conditions before claiming a usable conformance
product. Product research does not waive generation, seeded-fault, negative-control, reduction,
or clean-replay requirements.

Steps 1 and 2 are the demand-discovery track. Step 3 is the independently approved scientific
track. Neither track blocks work already authorized in the other. They join only before DV-02,
Gate B, or a user-facing product claim.

### Step 4: run the frozen historical baseline duel

Under DV-02, compare InferSpec with the engine's native workflow, a simple final-output or
final-logit script, and the applicable existing specialist tool. Continue only under the existing
unique-detection or time-to-capsule rule, with no increase in unresolved alerts.

### Step 5: run three concierge integrations

For each DV-03 partner:

1. freeze the existing workflow and acceptable overhead budget;
2. integrate InferSpec as a local or CI-only check without changing production request routing;
3. run one real historical or upgrade case;
4. record all setup, compute, storage, and human costs;
5. hand the capsule to the evidence consumer without author help;
6. observe whether the partner independently runs a second revision or keeps the check.

The existing DV-03 outcome thresholds remain controlling. A compliment, demo request, or GitHub
star does not count.

### Step 6: prove independent replay and maintenance

Use DV-04 for untouched clean-checkout replay and DV-05 for a non-author adapter or update
exercise. Do not advertise a plugin ecosystem until both succeed.

### Step 7: decide whether any production connector is needed

Only after retained use ask whether CI and offline replay miss a valuable class of incidents. The
decision is one of:

- **STAY CLI/CI:** the default and preferred outcome;
- **ADD OFFLINE IMPORT:** existing traces improve fixture selection without production capture;
- **ADD LOCAL COLLECTOR:** asynchronous metadata is required and fits measured budgets;
- **STUDY OPTIONAL PROXY:** real incidents require behavioral observation that other tools cannot
  provide;
- **STOP EXPANSION:** added integration would duplicate existing tools or exceed user budgets.

## Implementation tasks, gated by evidence

These tasks are planning units only. They do not authorize any TL task or phase. Each task must be
reissued with a complete, separately approved contract under the governing task rules.

### TL-01: freeze the adoption contract

**Depends on:** completed DV-01 and architect review.

- freeze the target user, runner, evidence consumer, and release decision;
- freeze the minimum pass and failure outputs;
- freeze privacy and default-off behavior;
- record partner-stated cost budgets without turning them into scientific tolerances.

**Acceptance:** no unresolved product or privacy decision is hidden in code.

### TL-02: one-command local workflow

**Depends on:** separately approved Gate A A5 replay work and a complete matching profile.

- expose the existing runner, adapter, identity, oracle, and replay boundaries through one CLI
  workflow;
- use local artifacts and no network by default;
- emit stable machine-readable status and a concise human summary;
- make unsupported and incomplete results explicit.

**Technical acceptance:** on development fixtures, a clean checkout completes a supported check or
reproduces its typed failure with one documented command and no production source changes. This
maps to the governing A5 and Gate A replay requirements rather than creating a second scientific
gate.

### TL-03: CI release-check wrapper

**Depends on:** TL-02.

- add a generic CI example before provider-specific conveniences;
- preserve the same CLI and result schema locally and remotely;
- upload only explicitly selected, reviewed artifacts;
- provide cancellation and resource-limit behavior.

**Technical acceptance:** the generic CI example runs the same development fixture and result
schema as the local command, is removable without production request-routing changes, and reports
its measured resource use. DV-03 separately tests independent adoption and partner-owned budgets.

### TL-04: maintainer-ready capsule

**Depends on:** the governing reducer and replay work, DV-02 cases.

- keep the pass path small;
- on failure, package exact identity, earliest divergence, preserved dispatch class, and one stock
  command;
- keep native logs private unless an allowlist-based redaction scan and separate human export
  approval permit specific material;
- require clean-checkout replay before marking the capsule ready.

**Technical acceptance:** development capsules replay deterministically from a clean checkout and
preserve the declared stock identity and dispatch class. DV-04 separately scores untouched
capsules and independent users; its holdout artifacts may not be used to tune this task.

### TL-05: result export, not another dashboard

**Depends on:** retained CLI or CI use.

- keep canonical JSON as the source;
- add small adapters for existing CI or observability systems only when a partner uses them;
- never include prompt, output, weight, credential, or private path content by default.

**Acceptance:** export is optional, lossless for the declared summary, and cannot change the
InferSpec verdict.

### TL-06: optional operational connector

**Depends on:** explicit post-pilot evidence that offline modes miss a valuable case, plus a new
security and performance approval.

- prefer metadata-only offline import;
- then consider a bounded local collector;
- consider an inline proxy last;
- keep behavioral and mathematical capability claims separate.

**Acceptance:** paired tests fit the partner-owned overhead budget, canary tests find no observed
disclosure under the declared threat model, failure injection preserves primary availability, and
incomplete evidence cannot produce a pass.

## Decision rules

The mutually exclusive thresholds and permitted repair cycles in
`decisions/product-validation-plan.md` are the sole product decision oracle. If wording here could
produce a different result, the governing product-validation plan controls. The observations below
describe the proposed interface and do not create additional go or stop thresholds.

### Continue with the thin layer

Under DV-03 through DV-05, record whether:

- partners integrate it without production request-path changes;
- runs fit the partner-frozen setup and resource budgets;
- evidence consumers replay without author assistance;
- a partner independently runs a second revision or retains the check;
- unresolved alerts do not increase over the applicable baseline;
- no unapproved content or network egress occurs in the studied workflow.

Continuation still requires the exact DV-01 through DV-05 and governing GO conditions. These
observations may explain the result but may not override it.

### Narrow

- If detection matches a simple script but DV-02 shows at least 50% lower median time to a
  maintainer-ready capsule under the frozen holdout procedure, follow its reducer pivot.
- If incidents cluster around conversion, focus on conversion correctness.
- If adapters require ongoing curation, keep a small in-tree set instead of promising plugins.
- If users only need a local command, do not build a service.

### Stop broad productization

Use only the governing DV and gate stop predicates, with their denominators and allowed repair
cycles. Interface evidence such as rejection of offline CI, required author help, invasive adapter
maintenance, or demand only for existing tracing and benchmark features is recorded under the
matching DV-01 through DV-05 rule. It cannot create a second, overlapping stop decision here.

## Main trade-offs

| Choice | Benefit | Cost or risk | Decision |
|---|---|---|---|
| CLI and CI first | No production latency, low privacy risk, removable | Does not observe every live state failure | Recommended |
| Local subprocess adapters | Stable isolation and honest identity | Engine startup cost in explicit checks | Keep |
| Existing model and runtime artifacts | Real workflow relevance | Private-artifact handling | Use only under approved local policy |
| Synthetic micro-fixtures | Fast, safe, deterministic | May miss realistic dispatch paths | Use first; promote real cases through evidence gates |
| Metadata import | Reuses existing observability | Cannot exactly replay content | Later, label as operational evidence |
| Inline proxy | Broad API compatibility | Latency, privacy, availability, weak internal visibility | Do not build by default |
| Native hooks | Strong localization | Tight coupling and changed execution identity | Diagnosis only |
| Dashboard | Easy presentation | Duplicates mature tools and distracts from truth | Defer |
| Public standard | Ecosystem leverage | Governance and compatibility burden | Call it a versioned profile until independently adopted |

## Immediate next actions

1. Keep the current product claim `UNVALIDATED`.
2. Ratify every item in the DV-01 protocol's `Human approvals required before outreach` list and
   every `PENDING` field in the trial-specific policy. Freeze and witness the complete trial and
   recruitment locks. Until then, there is no candidate roster, qualification, or outreach
   authorization.
3. Run DV-01 without showing the proposed layer until incident questions are complete.
4. Add the low-overhead and adoption questions only to a separately frozen solution-test annex and
   dataset through the approved protocol-versioning process. Keep them after the incident interview
   and exclude them from DV-01 thresholds.
5. Use the answers to ratify or reject TL-01.
6. Continue the separately approved Gate A queue without treating product discovery as engine or
   phase authorization.
7. Keep llama.cpp at `PAUSE` until its upstream safety issue has a reviewed resolution.
8. Do not implement a proxy, collector, dashboard, hosted service, new engine, or broader profile
   during this decision horizon.

## Research sources

The following current sources shaped the integration recommendation:

- [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai)
  show the value and governance cost of a shared telemetry vocabulary.
- [OpenTelemetry GenAI attributes](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/)
  explicitly flag sensitive content risks.
- [MLflow tracing](https://mlflow.org/docs/latest/genai/tracing) shows that open, OpenTelemetry-based
  application tracing and evaluation are already mature product categories.
- [vLLM metrics design](https://docs.vllm.ai/en/stable/design/metrics/) notes that detailed metrics
  and tracing can have meaningful performance and maintenance costs.
- [vLLM's OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
  demonstrates a useful broad behavioral seam, not a universal numerical observation contract.
- [TGI metrics](https://huggingface.co/docs/text-generation-inference/en/reference/metrics) show that
  serving systems already expose performance and capacity telemetry.
- [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy),
  [ONNX backend tests](https://onnx.ai/onnx/repo-docs/ImplementingAnOnnxBackend.html), and
  [PyTorch compiler troubleshooting](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)
  define the closest comparison and reproducer workflows.
- [Candle's Llama implementation](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-transformers/src/models/llama.rs)
  and [llama.cpp's public C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h)
  support preserving the current stock adapter seams.

## Approval record

On 2026-07-18, the architect approved the CLI and CI first direction and requested that the future
sections remain stored for later use. This approves the direction and preservation of this plan. It
does not authorize implementation of any TL task, Gate B, a new engine, production
instrumentation, candidate outreach, or a public product claim.

L2-L5 and TL-01 through TL-06 remain in this versioned repository document as future options. They
may not enter the active queue until their stated evidence, governing gate, complete task contract,
and separate architect approval exist.
