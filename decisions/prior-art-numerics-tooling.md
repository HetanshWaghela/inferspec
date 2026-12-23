# R1 prior art: inference numerics, differential testing, and reproducibility

- **Status:** COMPLETE as a design-input record; nonnormative and noncompetitive.
- **Date checked:** 2026-08-24
- **Workstream:** `plan.md` R1 / `decisions/gate-a-course-correction.md` WI-3
- **Scope:** primary-source review of numerical testing, inference reproducibility, generated test
  cases, benchmark audit, and build provenance.
- **Nonclaim:** this record does not establish product value, market uniqueness, conformance
  authority, or the absence of other work.

Every factual entry below was checked against the linked primary paper, official documentation,
or upstream repository on the date above. Moving repository sources are pinned to the observed
HEAD in §4. A source describes its own system; it is not evidence that InferSpec has implemented
or satisfied the same property.

## 1. Numerical and inference-testing systems

| Work | What it covers | What it does not cover | InferSpec decision |
|---|---|---|---|
| [llama.cpp `test-backend-ops`](https://github.com/ggml-org/llama.cpp/blob/c060ca974c773c7c3d17fd1b66dc9d312bc292c0/tests/test-backend-ops.cpp) and [operation matrix](https://github.com/ggml-org/llama.cpp/blob/c060ca974c773c7c3d17fd1b66dc9d312bc292c0/docs/ops.md) | In-tree GGML operator support and cross-backend correctness/performance testing over parameterized operations. | Not a portable whole-model cross-engine contract, execution-provenance system, or path-preserving reducer. | Preserve operator-level observation/localization as a distinct layer. Do not pitch an external framework where an upstream operator regression test is the appropriate contribution. |
| [vLLM reproducibility](https://docs.vllm.ai/en/latest/usage/reproducibility/) and [batch-invariance tests](https://github.com/vllm-project/vllm/blob/185cada36bb25aa55f762d004d54c5ca1e3fc753/tests/v1/determinism/test_batch_invariance.py) | Makes scheduling and batch invariance explicit; tests a request alone versus randomly positioned mixed batches under fixed seeds. Official reproducibility scope is the same hardware and vLLM version. | Does not promise cross-version/hardware equivalence or expose a universal intermediate-tensor conformance ABI. | Add singleton-versus-mixed-batch probes when serving engines enter scope. Record scheduler mode, batch composition, exact engine version, hardware, and seed as execution identity, not advisory labels. |
| [SGLang contribution guide](https://github.com/sgl-project/sglang/blob/d1af3c89233c475fc1bf11939d86787e6cddd58c/docs/developer_guide/contribution_guide.md) | Asks contributors changing model output to run accuracy checks and labels its small GSM8K run a sanity check with material variance from batching and engine nondeterminism. | Not a numerical oracle, reproducibility protocol, or divergence localizer. | Treat aggregate benchmark accuracy as descriptive until repeatability and execution context are recorded. Never convert one sanity score into a conformance result. |
| [TensorRT-LLM test guide](https://github.com/NVIDIA/TensorRT-LLM/blob/88592cda9dfa7acdb71863776e8bf2d7a6ab0b29/tests/README.md) | Separates unit tests from integration workflows spanning checkpoint conversion, engine building, evaluation, functionality, and accuracy. | Does not define a portable cross-engine result schema or first-divergence contract. | Keep conversion, load/build, execution, normalization, and comparison as separately typed stages so an infrastructure failure cannot become an accuracy failure. |
| [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3/inference_rules.adoc) and [audit guidance](https://github.com/mlcommons/inference_policies/blob/d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3/MLPerf_Audit_Guidelines.adoc) | Restricts nondeterminism, fixes seeds and a deterministic RNG, requires replicability, shared implementations, separate accuracy validation, system descriptions, and audits. | A prescribed benchmark/submission process, not a general LLM intermediate-state differential debugger. | Retain immutable manifests, dataset/artifact digests, exact denominators, separate performance/accuracy evidence, and auditable commands. Defer any submission-style compliance surface. |
| [NNSmith](https://arxiv.org/abs/2207.13066) | Generates diverse valid DNN graphs, searches for inputs that avoid floating-point exceptional values, and differentially tests compiler/runtime implementations. | Targets compiler graph transformations rather than autoregressive serving state, tokenizer behavior, scheduling, or replay provenance. | Reuse validity-by-construction and explicit exceptional-case filtering; combine it with equivalent/non-triggered classifications required by this project's fault campaigns. Defer general graph fuzzing, swarm testing, and coverage saturation until the capped LLM profile has evidence. |
| [ONNX backend tests](https://github.com/onnx/onnx/blob/07f3a68f7dcfe23b0704a442bff4baeac5610417/docs/OnnxBackendTest.md) and [backend interface](https://github.com/onnx/onnx/blob/07f3a68f7dcfe23b0704a442bff4baeac5610417/docs/ImplementingAnOnnxBackend.md) | Separates node- and model-level expected-output cases, and separates one-off execution from a prepared reusable backend representation. | Expected ONNX outputs and backend coverage do not bind an LLM serving schedule, execution closure, tokenizer, or cross-engine numerical policy. | Preserve prepare/load separately from execution and retain both operation-level and whole-model evidence. Do not let successful preparation count as a successful run. |
| [PyTorch OpInfo test matrix](https://github.com/pytorch/pytorch/blob/b9d5675c1a34837fd3bc508561b07652b82327bb/test/test_ops.py) | Uses structured operator metadata and sample/reference inputs to instantiate tests across supported devices, dtypes, layouts, views, and reference implementations. | Its support metadata and test-specific closeness rules are local to PyTorch operators; they are not a portable whole-model comparison profile. | Keep workload shape, dtype, device, implementation, and exclusions as structured identity. Generate scoped cases from metadata, but never import an operator test's tolerance into W1.P. |
| [FreeFuzz](https://arxiv.org/abs/2201.06589) | Mines API inputs from documentation, developer tests, and models, then applies typed/value mutations with differential and metamorphic testing across backends. | Mined examples can carry historical bias and do not independently establish whole-model truth, provenance, or a stable inference observation ABI. | Treat mined inputs as corpus seeds only. Revalidate them against the closed schema, bind exact source identity, and keep an independently reviewable oracle. |
| [∇Fuzz](https://arxiv.org/abs/2302.04351) | Differentially tests first- and higher-order automatic differentiation scenarios and filters likely false positives caused by numerical instability. | Its gradient scenarios target training-library AD behavior, not autoregressive inference state or a universal stability boundary. | Preserve the general pattern of typed exceptional/unstable exclusions before differential claims; do not reuse its filters as an inference threshold. |
| [EvalPlus](https://arxiv.org/abs/2305.01210) and [source](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) | Expands code-evaluation suites using LLM- and mutation-generated inputs and maintains reference solutions/tests across inference backends. | Tests synthesized-program functionality, not tensor/operator/runtime conformance; its own history shows reference tests can require correction. | Generated cases expand coverage but never create truth by themselves. Bind every failure to the exact input, reference identity, backend configuration, and independently reviewable oracle. |
| [TorchAO contributor guide](https://docs.pytorch.org/ao/stable/contributing/contributor_guide.html) | Connects model-relevant operator shapes, kernel microbenchmarks, model benchmarks, and evaluation for quantization/optimization work. | A microbenchmark or model score alone does not establish end-to-end numerical equivalence or replayability. | Keep shape, dtype, kernel choice, checkpoint transform, and numerical result together. Preserve the existing exact-within-one-compute-path versus reviewed-policy-across-implementations boundary. |
| [TorchAO `quant_logger`](https://docs.pytorch.org/ao/stable/_modules/torchao/prototype/quant_logger/quant_logger.html) | Prototype logging for parameter and activation tensor metadata and summary statistics, with overridable logging and optional tensor dumps. | Not a stable cross-runtime observation ABI, provenance format, oracle, or reducer. | Borrow stable logical names, operation tags, shapes, dtypes, and optional observations. Defer a direct dependency while the API remains prototype-scoped. |
| [TorchAO `compute_error` / `kernel_preference` tests](https://github.com/pytorch/ao/blob/36027d82d1ad9949597ea16002ff4940374b1b94/test/quantization/quantize_/workflows/float8/test_float8_tensor.py) | Computes an SQNR-style error and compares selected float8 implementations across parameterized shapes and available kernel preferences. | Local workflow thresholds do not define a portable conformance policy, and tested shapes/kernels are not exhaustive. | Keep error metrics descriptive, and bind shape, dtype, kernel, and policy identity to any future comparison. Do not import a local test tolerance as a universal threshold. |
| [TorchAO safetensors round-trip test](https://github.com/pytorch/ao/blob/36027d82d1ad9949597ea16002ff4940374b1b94/test/prototype/safetensors/test_safetensors_support.py) | Reconstructs a flattened tensor-subclass state dict after a same-checkout safetensors round trip and checks exact output equality. | No maintained cross-release checkpoint corpus or harness was found in the current test tree. Exact same-version round trip is not a release-to-release compatibility guarantee. | Correct the earlier plan premise: borrow exact round-trip and metadata-reconstruction tests, but make no cross-release claim without an explicit multi-release corpus. |
| [PyTorch Numeric Suite tutorial](https://pytorch.org/tutorials/prototype/numeric_suite_tutorial.html) and [implementation tree](https://github.com/pytorch/pytorch/tree/b9d5675c1a34837fd3bc508561b07652b82327bb/torch/ao/ns) | Compares float and quantized weights or corresponding activations for model-level numerical debugging. | Primarily assumes paired PyTorch float/quantized models; its prototype/private surfaces do not cover serving schedulers, cross-engine replay, or portable provenance. | Adopt layer-aligned observation comparison and localization as a pattern. Defer a direct dependency until its moving API and paired-model assumptions match a concrete adapter. |
| [PyTorch FX/Inductor minifier tutorial](https://github.com/pytorch/tutorials/blob/4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531/intermediate_source/inductor_debug_cpu.py) | Reduces traced compiler reproducers through graph transformations and emits a smaller failure case. | Depends on PyTorch compiler graph internals and is not a reducer for portable content-addressed inference fixtures. | Borrow staged reduction and emitted-reproducer discipline. Defer reuse until InferSpec has a stable graph/observation boundary and replay oracle. |
| [vLLM `check_logprobs_close`](https://github.com/vllm-project/vllm/blob/185cada36bb25aa55f762d004d54c5ca1e3fc753/tests/models/utils.py) and [logprob tests](https://github.com/vllm-project/vllm/blob/185cada36bb25aa55f762d004d54c5ca1e3fc753/tests/v1/sample/test_logprobs.py) | Test helpers compare token, text, sampled/cumulative logprob, and top-logprob behavior against another execution, including explicit skipped-token handling. | Not a stable public ABI and does not establish tokenizer, scheduler, hardware, provenance, or universal tolerance equivalence. | Add teacher-forced token/logprob checks before generation-level verdicts, with explicit offsets and top-k disagreements. Keep comparison mode and thresholds in evidence identity. |
| [Ekka](https://arxiv.org/abs/2606.04594) | A 2026 paper on automated diagnosis of silent errors in LLM inference. | No stable public implementation or independently reproduced artifact was verified in this audit; detailed tooling claims therefore remain unconfirmed. | Track as emerging diagnosis research only. Defer algorithm or performance claims until the methods and artifacts are inspectable and reproduced. |
| [NeurIPS 2025 numerical nondeterminism study](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) | Controlled experiments show batch size, GPU count/version, and precision can change greedy outputs and benchmark results; attributes a mechanism to finite-precision operation ordering and evaluates an FP32-compute mitigation. | Does not prove that all nondeterminism is numerical or define a universal runtime standard. Its findings remain workload/hardware dependent. | Make batch/topology/precision first-class pins and localize the first changed token/observation. A mitigation is a tested configuration, not a substitute for measuring the candidate path. |
| [The Silent Hyperparameter](https://arxiv.org/abs/2605.19537) | Holds weights, decoding settings, and hardware constant across five engines and reports backend-dependent output/score changes linked to caches, CUDA graphs, custom kernels, and logit-processing defaults. | A recent empirical paper, not a conformance specification; its reported magnitudes are not InferSpec evidence without reproduction. | “Same model and decoding” is not “same execution semantics.” Record engine/backend version and feature flags, and prioritize execution-stack identity plus cross-engine observation evidence. |
| [PrecisionDiff](https://arxiv.org/abs/2604.19790) and [artifact](https://zenodo.org/records/19250144) | Generates precision-sensitive inputs and differentially searches for behavioral disagreement across floating-point and integer precision choices. | Its focus is cross-precision behavioral disagreement, including alignment outcomes, rather than general cross-engine numerical conformance or path-preserving replay. The artifact was located but not installed or audited here. | Treat precision as an explicit controlled factor and preserve the first divergence. Defer GPU/quantized campaigns and any integration claim until the artifact and workloads are independently reproduced. |
| [A First Look at Bugs in LLM Inference Engines](https://arxiv.org/abs/2506.09713) | Mines 929 bugs from five engine repositories and reports six symptom classes and 28 root-cause categories. | An empirical taxonomy, not an executable oracle or proof that each category applies to InferSpec's selected engines. It is a 2025 preprint, not a 2026 result. | Use the taxonomy to inform fixture/fault/triage coverage only after a category has a concrete reproducible target. Never turn a taxonomy label into seeded-fault ground truth. |

## 2. Reduction and search systems

| Work | What it covers | What it does not cover | InferSpec decision |
|---|---|---|---|
| [ddmin and Hierarchical Delta Debugging](https://www.cs.purdue.edu/homes/xyzhang/spring07/Papers/hdd.pdf) | ddmin minimizes failure-inducing subsets; HDD applies delta debugging over a hierarchy to preserve more syntax and reduce inconclusive candidates. | A flat reducer ignores structure, while HDD requires a trustworthy hierarchy. Neither supplies an inference oracle or handles nondeterministic executions by itself. | Use bounded ddmin only for independent fixture components and prefer hierarchy-aware, validity-preserving passes once a stable replay oracle exists. Memoize by content identity. |
| [C-Reduce](https://github.com/csmith-project/creduce/tree/31e855e290970cba0286e5032971509c0e7c0a80) | Reduces C/C++ programs while preserving an arbitrary interestingness property and can use parallel workers. | Its language/file/test-script model does not preserve tensor, scenario, or execution-path semantics; parallel reduction can multiply resource and temporary-file use. | Borrow the explicit interestingness-test contract. Default InferSpec reduction to one worker and enforce CPU, time, and artifact budgets. |
| [Perses](https://github.com/uw-pluverse/perses/tree/58e3912e198850302fd77b7ad06696bd9bf621cb) and [paper](https://arxiv.org/abs/2104.03637) | Grammar-guided, syntax-valid program reduction with transformations beyond deletion. | Program grammars do not cover tensor payloads, runtime scheduling, or probabilistic generation semantics. | Borrow grammar-valid reduction for scenario/config/trace artifacts only after a concrete tree and interestingness oracle are frozen. |
| [ShrinkRay](https://github.com/DRMacIver/shrinkray/tree/eee7dec77de65547d1c1d34639a91eedb9c8dbd8) | A generic reducer with format-specific passes, an interestingness test, parallel execution, and optional LLM-assisted reductions. | Fast-moving generic and LLM-assisted modes do not guarantee semantic validity or deterministic replay and can add nondeterminism or cost. | Compare reducer UX and pass scheduling, but defer a dependency and LLM mode. Any adopted pass must be deterministic and resource bounded. |
| [halfempty](https://github.com/googleprojectzero/halfempty/tree/ad15964d0fcaba12e5aca65c8935ebe3f37d7ea3) | Uses pessimistic speculative execution over a bisection tree for parallel testcase minimization, with resource/time controls. | Speculation spends extra oracle executions and is file-oriented rather than inference-structure-aware. | Defer speculation until replay cost is measured. If adopted, require explicit worker, memory, CPU, and time ceilings and report discarded work. |
| [NNReduce](https://www.ideals.illinois.edu/items/131625) | Reduces ONNX compiler bug inputs with validity-preserving graph partitioning, targets subgraph minimality, and deduplicates minimized graphs. | Its graph-level ONNX relation does not preserve InferSpec's generator choices, token history, execution path, dispatch identity, or stock/instrumented confirmation by itself. | Borrow explicit structural validity and minimality checks for later graph-aware passes. Keep the current reducer keyed to fixture identity and a path-preserving interestingness oracle. |
| [OSS-Fuzz resource contract](https://github.com/google/oss-fuzz/blob/a4df12d70b5420567d893b3f53e5818a74df5db7/docs/faq.md) | Runs fuzz targets on single-core machines, expects bounded memory, and reports per-input timeout/OOM conditions explicitly. | A general fuzzing service does not supply an inference oracle, semantic fixture schema, or reducer correctness condition. | Keep generation/reduction single-worker by default, cap memory/time/artifacts explicitly, and record resource exhaustion as typed evidence rather than retrying it into a numerical result. |
| [Swarm testing](https://users.cs.utah.edu/~regehr/papers/swarm12.pdf) | Randomly selects diverse feature/configuration subsets to expose interactions missed by uniform compiler testing. | Does not provide a correctness oracle, preserve inference semantics, or minimize a failure. | Defer as a seeded campaign strategy over bounded runtime/precision/scheduler combinations after the capped profile has reliable truth and exclusions. |
| [Tzer](https://github.com/ise-uiuc/tzer/tree/01d446ab86495c84e6e7853c8aaf78ebd1ca7011) and [paper](https://arxiv.org/abs/2202.09947) | Coverage-guided tensor-compiler fuzzing with joint IR and optimization-pass mutation for TVM. | Requires compiler coverage and a mutable IR; it does not address LLM serving state, artifact provenance, or cross-engine replay. | Defer coverage-guided IR mutation. Revisit the joint-mutation idea only if InferSpec later exposes a stable graph IR and measured coverage gap. |

NNSmith is recorded in §1 because it contributes both valid-input generation and differential
testing. No uniquely identifiable project named “cross-release checkpoint harness” was found; the
TorchAO row records the closest verified test rather than guessing a tool identity.

## 3. Build, artifact, and environment provenance

| Work | What it covers | What it does not cover | InferSpec decision |
|---|---|---|---|
| [Historical SLSA provenance v0.2](https://slsa.dev/spec/v0.2/provenance) | Attests subjects, builder, invocation/configuration, environment, materials, digests, completeness, and claimed reproducibility. It explicitly relies on the builder being trustworthy. | Does not test inference numerics or make a claimed builder trustworthy. | Continue binding source/build/material identities and explicit unavailable states. Do not substitute an attestation envelope for local admission checks or numerical evidence. |
| [in-toto provenance predicate](https://github.com/in-toto/attestation/blob/051624ce466deaed4c5a66e66877f69b471fccbe/spec/predicates/provenance.md) | Defines a provenance predicate for build definition, run details, materials, and outputs within the wider in-toto attestation framework. | Attestation and transport semantics do not establish execution equivalence, runtime dispatch, or result correctness. | Keep InferSpec's local self-contained evidence model. Defer external signing/transparency-log integration until portable artifact distribution has a demonstrated consumer. |
| [repro-env](https://github.com/kpcyrd/repro-env/tree/04df19d47abefb2e415b9f24e578ce661b8203a0) | Resolves a human-selected container/package environment into a lockfile with content digests and builds inside a user-namespace container. | A reproducible build environment does not pin runtime hardware, scheduler behavior, kernels, or inference outputs. Platform/package-archive coverage is bounded. | Reuse its manifest/lock separation as a design precedent. Defer migration of the existing reviewed launchers until it can preserve the macOS/AArch64 evidence and reduce, rather than duplicate, proof surface. |
| [NixOS reproducible-build guidance](https://reproducible.nixos.org/) and [sandbox reference](https://nix.dev/manual/nix/2.21/command-ref/conf-file.html#conf-sandbox) | Uses deterministic dependency references and isolated builds, supports rebuild checks, and recommends output differencing; explicitly warns that Nix alone does not make builds reproducible. | Build isolation is not runtime numerical reproducibility, and sandbox behavior differs by platform. Hardware behavior remains outside a derivation. | Consider Nix only as an optional build-environment layer. Do not equate a reproducible artifact with an equivalent inference run or weaken runtime execution-provenance requirements. |

## 4. Moving-source identities

The mutable upstream repository claims above were checked at these HEADs:

| Repository | Observed HEAD |
|---|---|
| `ggml-org/llama.cpp` | `c060ca974c773c7c3d17fd1b66dc9d312bc292c0` |
| `onnx/onnx` | `07f3a68f7dcfe23b0704a442bff4baeac5610417` |
| `vllm-project/vllm` | `185cada36bb25aa55f762d004d54c5ca1e3fc753` |
| `sgl-project/sglang` | `d1af3c89233c475fc1bf11939d86787e6cddd58c` |
| `NVIDIA/TensorRT-LLM` | `88592cda9dfa7acdb71863776e8bf2d7a6ab0b29` |
| `mlcommons/inference_policies` | `d3eba2f21026d868ad65cdcad2bb81e4a17ce3d3` |
| `evalplus/evalplus` | `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` |
| `pytorch/ao` | `36027d82d1ad9949597ea16002ff4940374b1b94` |
| `pytorch/pytorch` | `b9d5675c1a34837fd3bc508561b07652b82327bb` |
| `pytorch/tutorials` | `4d66ab3f9226b7e712b725f9cf0f03fe5b0f1531` |
| `csmith-project/creduce` | `31e855e290970cba0286e5032971509c0e7c0a80` |
| `uw-pluverse/perses` | `58e3912e198850302fd77b7ad06696bd9bf621cb` |
| `DRMacIver/shrinkray` | `eee7dec77de65547d1c1d34639a91eedb9c8dbd8` |
| `googleprojectzero/halfempty` | `ad15964d0fcaba12e5aca65c8935ebe3f37d7ea3` |
| `google/oss-fuzz` | `a4df12d70b5420567d893b3f53e5818a74df5db7` |
| `ise-uiuc/tzer` | `01d446ab86495c84e6e7853c8aaf78ebd1ca7011` |
| `in-toto/attestation` | `051624ce466deaed4c5a66e66877f69b471fccbe` |
| `kpcyrd/repro-env` | `04df19d47abefb2e415b9f24e578ce661b8203a0` |

The vLLM documentation URL and versioned TorchAO/Nix documentation were also checked on
2026-08-24. Their prose may change; the conclusions above are deliberately narrower than any one
release's wording.

## 5. Direction of travel

The primary sources support five bounded conclusions:

1. **Serving context is part of correctness evidence.** vLLM is productizing batch invariance;
   SGLang warns that batching and engine nondeterminism move sanity-check accuracy; the recent
   papers isolate batch, topology, precision, backend kernels, caches, and defaults as material
   variables.
2. **The ecosystem uses layered evidence, not one oracle.** Operator tests, conversion/build/load
   integration, benchmark accuracy, repeatability, and audit manifests answer different questions.
3. **Generated tests are useful only with independent truth and exclusions.** NNSmith, EvalPlus,
   and PrecisionDiff expand the search space, but validity, exceptional/equivalent cases, exact
   inputs, and reference identities remain necessary.
4. **Reduction needs a stable interestingness oracle and a resource budget.** ddmin, HDD,
   C-Reduce, Perses, ShrinkRay, and halfempty provide useful reducer contracts or scheduling
   patterns, but none supplies InferSpec's path-preserving truth condition.
5. **Build provenance and numerical equivalence are complementary.** SLSA, in-toto, repro-env,
   and Nix can bind or recreate artifacts; none establishes that two inference executions are
   numerically equivalent.

InferSpec should therefore concentrate on the seam the sources leave fragmented: one
content-addressed fixture/run identity, repeatability before comparison, typed execution context,
portable observations, earliest-divergence ground truth, and a smaller replayable reproducer. This
is a design focus, not a claim that no other project combines any subset of those properties.

## 6. Adopted and deferred ideas

Adopt now:

- singleton-versus-mixed-batch and scheduler-context probes when serving adapters are runnable;
- layered operator/load/run/normalize/compare failures with exact denominators;
- validity-by-construction generation and explicit equivalent/non-triggered exclusions;
- content identities for fixtures, campaigns, build materials, and execution contexts;
- semantic fault injection at the operation/state boundary, never mislabeled weight corruption;
- first-divergence capture and path-preserving reduction;
- an explicit interestingness-test boundary, deterministic reduction passes, content-keyed
  memoization, and conservative resource ceilings.

Deliberately defer:

- generic graph fuzzing, swarm testing, and coverage-guided saturation before the capped profile;
- speculative, parallel, or LLM-assisted reduction until a serial baseline measures replay cost;
- GPU and quantized precision campaigns before Gate A's CPU evidence and comparison policy;
- external signing, transparency logs, hosted dashboards, or certification without a consumer;
- replacing reviewed launch/admission paths with Nix or repro-env without an evidence-preserving
  migration;
- any competitive-superiority, standards-authority, or product-value claim.

## 7. Revisit triggers

Re-run this audit when an initial adapter changes its determinism/batch-invariance contract, a
fault-campaign schema is proposed for acceptance, the reducer begins cross-engine execution, or a
new external tool claims portable intermediate-state localization plus replayable reduction. A
single negative search pass is never evidence of absence.
