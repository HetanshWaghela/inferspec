# First queue external-engine options

- **Status:** Candle is validated; the separately identified llama.cpp candidate is `PAUSE` at the
  remote unsuppressed-UBSan checkpoint
- **Research snapshot:** 2026-07-13
- **Evidence refresh:** 2026-07-16
- **Decision owner:** InferSpec architect
- **Governing plan:** `inferspec_final_flexible_plan.md`, first queue review after F-10
- **Normative profile:** immutable `spec/VERSION` v0 and `decisions/v0-mathematical-profile.md`
- **Scope:** Candle CPU, llama.cpp CPU, and Transformers plus PyTorch CPU eager

This record supplies the first queue review with current integration and path-visibility evidence.
It does not approve an engine, change D8, define tolerances, change v0 semantics, or authorize engine
integration. F-09/F-10 validation evidence and a recommended queue disposition are recorded below;
the final choice remains architect-owned.

## Decision constraints

The v0 proof target is a dense decoder-only Llama-like model with GQA, RMSNorm, half-split RoPE,
SwiGLU, fp32 CPU source data, exact prefill/decode position and cache semantics, and greedy exact
maximum selection with the lowest token ID winning exact ties. The required stock external
observation is final evaluated logits. Hidden observations and semantic state digests are optional,
capability-declared evidence. Raw engine layouts may not cross the observation ABI.

The quality floor requires separate stock and instrumented identities. Instrumented execution may
localize a disagreement, but an instrumented-only failure is `INSTRUMENTATION_SENSITIVE`, not a
stock-engine finding. No candidate below has an approved numerical tolerance. Initial spikes must
measure same-engine repeatability through F-10 and must not convert a difference into a conformance
accusation.

The profile semantics are frozen by the repository, not by the background papers. Relevant primary
research is:

- [LLaMA](https://arxiv.org/abs/2302.13971)
- [Grouped-Query Attention](https://arxiv.org/abs/2305.13245)
- [RoFormer / rotary position embedding](https://arxiv.org/abs/2104.09864)
- [RMSNorm](https://arxiv.org/abs/1910.07467)
- [GLU variants / SwiGLU](https://arxiv.org/abs/2002.05202)

These papers provide architecture context only. Where a paper or engine differs from the frozen v0
record, the v0 record governs InferSpec.

## Comparison

| Boundary | Candle 0.11.0 CPU | llama.cpp b9986 CPU | Transformers 5.13.1 + PyTorch 2.13.0 CPU eager |
|---|---|---|---|
| Canonical safetensors | Direct load through `VarBuilder` | Not a runtime input; deterministic derived GGUF required | Direct local safetensors/state-dict load |
| Config mapping | Validated `ModelSpec` to Candle `Config` | Derived HF-compatible config plus GGUF metadata | Validated `ModelSpec` to `LlamaConfig` |
| Stock final logits | Public `Llama::forward`, last token | Public `llama_get_logits_ith` | Public `LlamaForCausalLM` output |
| Stock semantic KV visibility | No; cache fields are private | No; public state is operational/opaque | Yes; `DynamicCache` exposes per-layer key/value tensors |
| Intermediate visibility | Private model internals | Public graph callback, but callback-enabled execution is instrumented | Public hidden/attention options and module hooks, but option-enabled execution is instrumented |
| Path visibility | Low without custom model code | High through graph node callback and system/backend identity | High at module boundaries; lower certainty about native kernel dispatch |
| Model-code independence | Lower relative to Transformers because Candle cites that implementation lineage | Highest among these candidates | Lower relative to Candle |
| Build/dependency surface | Rust-native and smallest | C/C++, CMake, GGML, plus Python conversion toolchain | Python plus large native PyTorch and BLAS/OpenMP stack |
| Portability evidence | Official Rust CI includes Linux, macOS, and Windows | Official release assets cover Linux, macOS, Windows, and several architectures | Official wheels and upstream CI are broad, but exact wheel/platform availability must be locked and verified |
| Main proof risk | Required logits are easy; localization hooks are weak | Export, dispatch, and security surfaces may dominate | Dependency and dispatch identity may obscure what exact path ran |

This table is not a ranking. Candle minimizes translation for the stock final-logit seam, llama.cpp
maximizes independent path evidence, and Transformers/PyTorch maximizes high-level observability.
Those are different review objectives.

## Shared semantic boundary: canonical f64 parameters

`rope_theta` and `rms_norm_epsilon` are canonical finite f64 values in v0. All three candidate
paths effectively consume them in f32:

- Candle stores `rope_theta` as f32. Its RMSNorm path casts epsilon to f32.
- llama.cpp records the corresponding GGUF metadata as float32.
- Transformers stores Python configuration values as double-precision host floats, but the tagged
  Llama RoPE path explicitly constructs and evaluates inverse frequencies in f32; RMSNorm applies
  epsilon to f32 hidden-state arithmetic.

An adapter must not silently narrow these values. A safe proof spike can use only values exactly
representable as f32 and return typed `UNSUPPORTED` for other values. That is a factual capability
boundary, not a change to v0. Supporting non-representable values requires an architect-owned
conversion or successor-profile decision.

## Candle 0.11.0

### Inspected version and sources

- `candle-core` 0.11.0, published 2026-06-26
- Inspected repository commit
  [`31f35b147389700ed2a178ee66a91c3cc25cc80d`](https://github.com/huggingface/candle/commit/31f35b147389700ed2a178ee66a91c3cc25cc80d),
  dated 2026-06-26
- [crate record](https://crates.io/crates/candle-core)
- [tagged Llama implementation](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-transformers/src/models/llama.rs)
- [tagged rotary implementation](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/rotary_emb.rs)
- [tagged safetensors `VarBuilder`](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/var_builder.rs)
- [official Rust CI matrix](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/.github/workflows/rust-ci.yml)
- License: MIT OR Apache-2.0

### Fit and visibility

The inspected official Llama implementation supports GQA, RMSNorm, half-split RoPE, SwiGLU, tied
embeddings, safetensors, a mutable KV cache, and prefill/decode offsets. InferSpec can map a
validated `ModelSpec` to Candle configuration and pass token IDs directly without a tokenizer
runtime. Canonical weight names align with Candle's variable-builder paths closely enough that no
derived model container is required.

Stock public `Llama::forward` returns last-token f32 logits, which satisfies the required v0
external observation. `embed` is public. Decoder blocks, attention, MLP internals, and KV cache
fields are private, and the existing tracing spans expose timing rather than tensor values.

Copying or forking the model to expose hidden tensors is an instrumented/custom model path. Building
the architecture from Candle tensor primitives tests Candle kernels but is also not the stock
`candle-transformers::Llama` path. Either path must carry a distinct engine/run identity.

### Determinism and dispatch controls

- Pin exact `=0.11.0` dependencies and the generated `Cargo.lock`.
- Use `Device::Cpu` with CUDA, Metal, MKL, Accelerate, and optional acceleration features disabled
  for the first proof.
- Set and record `RAYON_NUM_THREADS=1` and `CANDLE_NUM_THREADS=1`.
- Record adapter binary digest, `rustc -Vv`, target, complete Cargo feature graph, and thread
  environment.
- Select greedily in adapter code by scanning logits in ascending token-ID order and replacing the
  candidate only on strict `>`.

### Smallest proof spike

1. Exact-pin Candle 0.11.0 with CPU-only features.
2. Load one current tiny canonical safetensors fixture without exporting a new container or leaking
   an engine-native raw layout.
3. Map the validated model only after exact f64-to-f32 representability checks.
4. Run full prefill and token-at-a-time cached decode through stock `Llama::forward`.
5. Emit final evaluated logits and apply the v0 exact-tie rule in the adapter.
6. Repeat with identical binary and environment, recording F-10 self-noise without an invented
   tolerance.
7. Record the crate, feature, compiler, target, binary, thread, and stock CPU Llama-forward
   identities.

## llama.cpp b9986

### Inspected version and sources

- Release `b9986`, published 2026-07-13 09:06 UTC
- Inspected commit
  [`91c631b21d6e5d09e9c6659efdf6baeef5a44ddb`](https://github.com/ggml-org/llama.cpp/commit/91c631b21d6e5d09e9c6659efdf6baeef5a44ddb)
- [release and platform assets](https://github.com/ggml-org/llama.cpp/releases/tag/b9986)
- [tagged C API](https://github.com/ggml-org/llama.cpp/blob/b9986/include/llama.h)
- [tagged Llama graph construction](https://github.com/ggml-org/llama.cpp/blob/b9986/src/models/llama.cpp)
- [official evaluation-callback example](https://github.com/ggml-org/llama.cpp/blob/b9986/examples/eval-callback/eval-callback.cpp)
- [official conversion implementation](https://github.com/ggml-org/llama.cpp/blob/b9986/conversion/llama.py)
- [official security policy and advisories](https://github.com/ggml-org/llama.cpp/security)
- License: MIT

The release supplies CPU assets for macOS arm64/x64, Ubuntu x64/arm64/s390x, and Windows
x64/arm64, in addition to accelerator variants. InferSpec still needs its own pinned source build
and exact runtime controls for scientific identity.

### GGUF export boundary

llama.cpp runs GGUF, not safetensors. GGUF must be a derived artifact carrying the canonical source
fixture digest, exporter commit and settings, mapping digest, and derived artifact digest.

The official converter expects an HF-style model directory with configuration and tokenizer
artifacts. InferSpec's canonical `ModelSpec` JSON and current proof tokenizer are not directly that
input. The smallest adapter path therefore needs a deterministic, derived HF-compatible wrapper or
a separately reviewed deterministic exporter.

The inspected Llama converter permutes Q/K rows from half-split RoPE storage to llama.cpp's
adjacent-pair convention. That matches the mapping already documented at the InferSpec adapter
boundary. Export tests must prove the forward permutation and inverse mapping exactly. The pinned
converter also brings Python, PyTorch, NumPy, and tokenizer parsing into artifact generation.

### Stock and instrumented visibility

Stock `llama_decode` supports prefill/decode, and `llama_get_logits_ith` exposes evaluated logits.
Public KV-state operations are useful for execution but are opaque or engine-private. Serialized
state bytes are not InferSpec's canonical semantic state digest.

`llama_context_params.cb_eval` is a public scheduler evaluation callback. The official example
requests graph-node tensor data, providing strong path visibility without a source patch. Enabling
the callback is nevertheless instrumentation: asking the scheduler for nodes can alter batching
or evaluation behavior. A proof must run stock with `cb_eval = null`, then run a separately
identified callback-enabled execution and compare their final logits and repeatability.

The inspected graph names include `attn_norm-{L}`, `Qcur-{L}`, `Kcur-{L}`, `Vcur-{L}`,
`attn_out-{L}`, `ffn_norm-{L}`, `ffn_up-{L}`, `ffn_gate-{L}`, `ffn_swiglu-{L}`,
`result_norm`, and `result_output`. Names and order are commit-sensitive. `ffn_out` appears at more
than one current graph position, so a name alone is not a stable semantic mapping. Capture graph
order, op, type, and shape and validate the mapping for the pinned commit.

Callback Q/K tensors use adjacent RoPE coordinates and require inverse normalization to canonical
half-split coordinates. V is not RoPE-permuted. `kq` is a raw pre-softmax dot product, while
`kq_soft_max` is post-softmax; neither may be relabeled without validating scale and mask semantics.

### Determinism and dispatch controls

- Use F32 K and V cache types, `n_threads=1`, and `n_threads_batch=1`.
- Disable flash attention, GPU layers/offload, RPC, server functionality, remote backends, extra
  buffer types, and optional acceleration/repacking for the first proof.
- Build a static CPU-only target with exact compiler and CMake flags. Prefer `GGML_NATIVE=OFF` for
  the portable proof build, while recording runtime CPU features separately.
- Enable tensor checking and record `llama_print_system_info()`, backend device name/description,
  exact commit, CMake cache, compiler, binary digest, thread settings, and graph signature where
  instrumented.
- Scan the returned logits directly in ascending token-ID order with strict `>`.

### Security boundary

The official policy recommends sandboxing untrusted models and disabling RPC/server on untrusted
networks. Its current advisory list includes 2026 high-severity GGUF parser integer-overflow and
heap-overflow issues and a critical RPC remote-code-execution issue.

F-08 provides process/resource containment, not a filesystem or network sandbox. The initial spike
can therefore use only InferSpec-generated, digest-verified GGUF; a current patched pinned commit;
no RPC, server, or remote backend; no inherited credentials; and strict artifact prevalidation.
Running arbitrary external GGUF remains a separate security-posture decision.

### Smallest proof spike

1. Generate only the HF-compatible derived configuration/tokenizer wrapper required for the current
   tiny fixture.
2. Run the pinned official converter with f32 output twice. Require byte-identical GGUF bytes and
   exact Q/K permutation and inverse tests.
3. Build pinned b9986 as static CPU-only code with recorded compiler/CMake identity.
4. Run F32 KV, one thread, and no flash, offload, RPC, server, remote backend, or optional repacking
   in stock mode; emit final evaluated logits.
5. Run a separate callback-enabled mode capturing only a minimal graph signature plus unambiguous
   `result_norm` and Q/K/V points.
6. Measure stock and instrumented repeatability and compare their final logits without defining a
   tolerance or stock-engine verdict.

## Transformers 5.13.1 plus PyTorch 2.13.0

### Why it is included

This is the strongest credible alternative inspected because it directly implements the v0 model
family, reads safetensors, exposes mature public cache and model observations, and has broad CPU
and platform support. It is not automatically a better second implementation: its Llama model
lineage overlaps with Candle, and its dependency/dispatch surface is larger. ONNX Runtime would
introduce a graph-export/compiler boundary before inference, while less mature Rust alternatives
provide weaker current evidence for exact Llama path visibility.

### Inspected versions and sources

- Transformers 5.13.1, released 2026-07-11 09:15 UTC
- Inspected Transformers commit
  [`4626421dc6b741a329300682a6408246ee465490`](https://github.com/huggingface/transformers/commit/4626421dc6b741a329300682a6408246ee465490)
- [Transformers release](https://github.com/huggingface/transformers/releases/tag/v5.13.1)
- [tagged Llama implementation](https://github.com/huggingface/transformers/blob/v5.13.1/src/transformers/models/llama/modeling_llama.py)
- [tagged cache implementation](https://github.com/huggingface/transformers/blob/v5.13.1/src/transformers/cache_utils.py)
- [tagged output-capture implementation](https://github.com/huggingface/transformers/blob/v5.13.1/src/transformers/utils/output_capturing.py)
- [Llama API documentation](https://huggingface.co/docs/transformers/v5.13.1/en/model_doc/llama)
- [KV-cache documentation](https://huggingface.co/docs/transformers/v5.13.1/en/kv_cache)
- PyTorch 2.13.0, released 2026-07-08 17:39 UTC
- [PyTorch release](https://github.com/pytorch/pytorch/releases/tag/v2.13.0)
- [PyTorch 2.13 reproducibility documentation](https://docs.pytorch.org/docs/2.13/notes/randomness.html)
- Licenses: Transformers Apache-2.0; PyTorch BSD-style

### Fit and visibility

The tagged Llama implementation provides GQA, RMSNorm, half-split RoPE, SwiGLU, DynamicCache
prefill/decode, and final logits. A proof adapter can map validated `ModelSpec` to `LlamaConfig`,
load local canonical safetensors into the state dict, and pass token IDs directly. It should drive
`forward` rather than `.generate()` so InferSpec controls positions, token count, and exact ties.

Final logits and the returned `DynamicCache` are public. Each dynamic layer exposes key/value
tensors shaped `[batch, num_kv_heads, sequence, head_dim]`, close to canonical semantic
coordinates. `output_hidden_states=True` exposes embedding and decoder-layer boundaries, and
`output_attentions=True` exposes post-softmax attention probabilities.

In Transformers 5.13.1 those public output options are implemented through lazily installed
forward hooks. They are an unmodified-upstream but instrumented runtime. A stock-confirmation run
must keep both options false. User-installed PyTorch module hooks can expose norm and projection
boundaries, but Q/K projection hooks observe pre-RoPE tensors. Exact post-RoPE Q/K requires a more
fragile wrapped or modified attention path and a distinct custom/instrumented identity.

### Determinism and dispatch controls

- Lock Python, Transformers, PyTorch, safetensors, NumPy, exact wheel URLs/hashes, and platform
  tags. Use CPU-only packages.
- Use CPU f32, `.eval()`, `torch.no_grad()`, `attn_implementation="eager"`, no `torch.compile`, no
  SDPA/flash/flex attention, and no autocast.
- Set one intra-op and one inter-op thread and record BLAS/OpenMP thread environment.
- Call `torch.use_deterministic_algorithms(True, warn_only=False)` and seed Python, NumPy, and
  PyTorch even though the forward path should not sample.
- Load only local safetensors with no `trust_remote_code`, no pickle model, and no network access.
- Record `torch.__config__.show()`, CPU capability, BLAS/OpenMP backend, package lock, interpreter,
  wheel hashes, adapter digest, thread settings, and model/runtime options.

PyTorch's own 2.13 documentation says complete reproducibility is not guaranteed across releases,
commits, or platforms. InferSpec must include platform/build identity and measure repeatability
rather than assume cross-platform bit equality.

### Smallest proof spike

1. Exact-lock a CPU-only Python environment with hashed wheels.
2. Instantiate the exact tiny configuration from validated `ModelSpec` and load only canonical
   local safetensors.
3. Force CPU eager f32, no compilation or optimized attention, one thread, deterministic
   algorithms, eval, and no-grad.
4. Run explicit prefill and token-at-a-time DynamicCache decode in stock mode, emitting final
   evaluated logits and declared cache capability metadata.
5. Repeat in a separately identified instrumented mode with public hidden-state/attention outputs
   and public cache-tensor inspection.
6. Measure same-mode repeatability and compare stock/instrumented final logits without an invented
   tolerance.

## Pre-spike evidence gaps

The following gaps were recorded when this candidate review was written. The later evidence and
disposition sections are authoritative for which gaps the Candle and llama.cpp spikes subsequently
resolved or converted into a pause condition.

- No external-engine proof spike has been built or executed in this commitment horizon.
- No candidate has loaded the current fixture through the InferSpec subprocess protocol.
- No candidate has current InferSpec-owned Linux, macOS, and Windows repeatability evidence.
- The Candle public model path has no verified hidden-state or semantic-KV hook.
- The deterministic GGUF derivation, exact Q/K mapping round trip, and current proof-tokenizer
  compatibility have not been executed.
- llama.cpp graph-name mapping is commit-sensitive and contains at least one ambiguous repeated
  name; it needs a pinned graph-signature test.
- F-08 is not a sandbox. Safety for arbitrary or untrusted GGUF is unproven and out of current
  scope.
- Exact CPU wheel availability and hashed dependency locks for the selected Python/platform matrix
  have not been generated.
- Effective f64-to-f32 parameter handling is unresolved beyond the safe exact-representability
  capability subset.
- Cross-build and cross-platform numerical drift is unmeasured for all candidates.
- Numerical comparison policy remains intentionally unratified; no evidence here authorizes a
  tolerance.
- Release labels above are a dated snapshot. Any spike must pin the inspected version/commit rather
  than resolve `latest` dynamically.

## Architect-owned decisions

The review must explicitly decide the following and no implementation should infer the answers:

1. **First spike objective:** prioritize the smallest stock final-logit translation, the strongest
   independent path localization, or the richest exploratory instrumentation.
2. **First engine order:** Candle first or llama.cpp first. Order does not by itself change the
   eventual D8 engine set.
3. **D8 composition:** retain Candle plus llama.cpp, or replace one with Transformers/PyTorch. If
   model-code independence is required, the overlap between Candle and Transformers must be an
   explicit accepted risk.
4. **Parameter capability:** accept exact-f32-representable v0 values as the initial external-engine
   subset, or schedule a normative conversion/successor-profile decision before integration.
5. **Instrumentation evidence:** accept public callbacks/hooks as separately identified localization
   evidence only when a stock final-logit run is also confirmed, or require a different visibility
   mechanism.
6. **GGUF trust boundary:** permit trusted InferSpec-generated and digest-verified GGUF under F-08
   containment, or require stronger sandboxing before any llama.cpp spike.
7. **Required path identity:** state whether version/build/thread/backend identity is enough for the
   first adapter or whether a stable internal graph signature is mandatory from the first spike.
8. **Queue disposition:** record `CONTINUE`, `NARROW`, `PIVOT`, `PAUSE`, or `STOP`, plus the selected
   first spike and any accepted risks.

Until the architect records those answers and the main agent appends F-09/F-10 evidence, no later
engine task is committed.

## Completed proof-horizon evidence

F-01 through F-10 are implemented on `feat/gate-a-foundations`. The final local milestone at
commit `330bdbf` passed all repository gates:

- `cargo fmt --all --check`;
- `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings`;
- `cargo test --workspace --all-features --locked`, including the independent F-06 validator,
  reference/validator fault injection, F-07 subprocess equivalence, F-08 hostile-process cases,
  F-09 deterministic normalization, and F-10 scientific-control cases;
- `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked`;
- `cargo deny check` with advisories, bans, licenses, and sources all accepted.

The F-09 and F-10 evidence proves only the current proof boundaries. It does not establish an
external-engine tolerance, cross-engine comparability identity, or accusation policy. The
committed comparison profile deliberately leaves near-tie and numerical policies unavailable.

## Recommended queue disposition

Recommendation: `CONTINUE`, with the following single bundled disposition for architect approval:

1. Run the Candle 0.11.0 CPU stock final-logit spike first. It has the smallest translation and
   artifact surface for proving the existing protocol, fixture, runner, normalization, and
   repeatability path end to end.
2. Retain the identified llama.cpp b9986 plus defined-arithmetic candidate as the recommended second
   adapter direction. Its independent C/C++ and GGML lineage provides stronger diversity than
   replacing it with Transformers/PyTorch. Keep Transformers/PyTorch as a diagnostic fallback if
   Candle visibility or llama.cpp source maintenance blocks useful localization.
3. Initially accept only v0 fixtures whose `rope_theta` and `rms_norm_epsilon` are exactly
   representable as f32. Return typed `UNSUPPORTED` for the rest. Do not round or change v0.
4. Treat callbacks, hooks, or copied model code as separately identified instrumentation. Require
   a stock final-logit run before using instrumented evidence.
5. Permit only InferSpec-generated, digest-verified GGUF with the exact candidate source identity.
   Do not run arbitrary GGUF under F-08, which is containment rather than a security sandbox, and
   never identify the corrected source as stock b9986.
6. Require version, source commit, build configuration, compiler, binary digest, backend, CPU
   feature, and thread identity for the first adapter. Add an internal graph signature when the
   llama.cpp instrumented spike begins, not as a blocker for Candle stock execution.

This order optimizes scientific learning rather than implementation effort: Candle validates that
the committed neutral seams can carry a real stock engine with minimal conversion confounding;
llama.cpp then supplies the more independent execution path and richer dispatch evidence.

## Risks carried into the next review

- `ProfileId` currently identifies canonical profile bytes in both F-09 execution context input
  and the F-10 comparison artifact, but `Normalizer` cannot depend on the oracle-layer strict
  comparison-profile loader. Before any numerical cross-engine policy is enabled, introduce or
  approve a typed profile-binding boundary so callers cannot mislabel arbitrary canonical bytes as
  the v0 policy. This does not bypass the current comparator because all numerical policy is
  unavailable.
- F-08 has wall, output, frame, blob, temporary-tree, process-tree teardown, and optional
  fail-closed memory controls. It does not offer portable mandatory process-count or whole-tree
  memory ceilings on every configured host. A buggy or hostile adapter could still fork or consume
  host resources before the wall timeout. The recommended spikes therefore remain trusted-adapter
  proofs. Stronger portable sandboxing is required before untrusted engine binaries or artifacts.
- POSIX process-group descendants can escape with `setsid`, and the temporary quota is polled.
  Successful evidence records the actual containment mechanism so these limits are not hidden.
- Candle and the llama.cpp candidate now exercise the external-engine, deterministic artifact,
  subprocess, graph-signature, and repeatability paths. That evidence is proof-envelope evidence,
  not a numerical cross-engine policy or a broader capability claim.
- The llama.cpp correction is an InferSpec-maintained source delta until an equivalent reviewed
  upstream commit is available. Its exact patch and effective-source digests are part of dispatch
  identity and must change if the correction changes.
- Local macOS arm64 and isolated Linux aarch64 runs are positive evidence. Remote portability then
  proceeded through a fail-closed sequence: `29416386832` rejected clone-dependent identity;
  `29419188905` exposed Windows path length and the Linux UBSan trait call; `29421734857` exposed
  GNU-style archive selection on Windows; `29423845985` exposed upstream warnings under `cl.exe`
  `/WX`; `29425075874` exposed disabled bridge exceptions under clang-cl; and `29475731573` exposed
  the missing Advapi32 import after audited `/EHs` compilation. Run `29477859607` at
  `2a57aed1770938eeab7c17ff678c5e511bcd903b` completed with seven green jobs and only UBSan red.
  Windows job `87554683301` used clang-cl 20.1.8 for `x86_64-pc-windows-msvc`, passed the exact `.lib`
  archive and Advapi32 boundary checks, had no unresolved or other `LNK` diagnostics, and passed all
  36 tests in debug and release.
- Official Rust does not support UBSan instrumentation. Remote native C/C++ UBSan remains
  unsuppressed and reports exactly one known runtime error at `ggml-cpu.c:1243:21` through
  `ggml_vec_dot_f32`, with no new sanitizer class. Upstream issue `ggml-org/llama.cpp#6202` has no
  linked correction. As observed at 2026-07-16T07:21:55Z, official master
  `5839ba352471b2a7b45e7ba401619a6896f10f8b` and latest release b10038 at
  `a320cbfcb7056b7b81fb854d97fe01d0ea77c4b5` had byte-identical relevant source and retained all 58
  casts: three `ggml_vec_dot_t`, 28 `ggml_from_float_t`, and 27 `ggml_to_float_t`. The separate ASan
  job passed across the rebuilt Rust standard library, Rust code, and native closure. This boundary
  must not be overstated.
- Windows proof uses clang-cl with the MSVC ABI rather than the `cl.exe` frontend. Hosted-runner tool
  versions may drift, but exact compiler identity is recorded. Dispatch identity schema v2 records
  direct build-script system-link requests in `explicit_system_link_libraries`; it is not a complete
  transitive imported-DLL audit.
- Numerical comparison policy remains intentionally unavailable. No green engine result authorizes
  a tolerance, near-tie policy, cross-engine accusation, or change to profile v0.

## Smallest next human decision

The original `CONTINUE` decision below has been exercised through the Candle review and the bounded
llama.cpp candidate spike. The existing architect-owned policy now determines the next step: pause
for a reviewed upstream trait-function correction or a newly reviewed viable pin. Promotion is not
available while the unsuppressed sanitizer gate is red.

Recommendation: keep Candle as the validated first stock proof path and retain llama.cpp as the
preferred independent second-adapter direction, but do not broaden the private patch or weaken
UBSan. Resume only after a reviewed upstream closure can be locked and the complete source,
artifact, graph, protocol, sanitizer, repeatability, and portability evidence is regenerated. A
new human decision is required only to depart from that policy, for example by authorizing a much
broader private trait-dispatch patch or choosing a different second-adapter investigation.

This decision does not activate external-engine integration, numerical comparison policy, external
publication, arbitrary model-file support, broader Gate A work, or any later phase.

## Architect disposition

- **Decision:** `CONTINUE`
- **Approved first spike:** Candle 0.11.0 CPU stock final logits
- **Approved second adapter:** llama.cpp b9986, deferred until the Candle spike is reviewed
- **Fallback:** Transformers/PyTorch only if Candle visibility or llama.cpp integration friction
  prevents useful evidence
- **Accepted boundaries:** exact-f32-representable profile parameters, separately identified
  instrumentation, trusted generated GGUF only, and the recorded build/backend/thread identity
- **Not approved:** numerical tolerances, external findings, arbitrary model files, broader Gate A,
  or Phases B-E
- **Owner:** InferSpec architect
- **Date:** 2026-07-13

Approval evidence: the architect responded `Continue` to the bundled disposition after reviewing
the completed F-01 through F-10 report and recommendation.

After reviewing the completed Candle evidence, its residual risks, and the recommendation to retain
the independent second engine, the architect responded `Continue` again on 2026-07-13. This
activates only the bounded llama.cpp b9986 stock plus separately identified instrumented spike in
`llama-cpp-b9986-spike.md`. It does not activate numerical comparison policy, arbitrary GGUF,
broader Gate A work, or Phases B-E.

The audited spike contract established that frozen protocol v1 cannot truthfully encode the exact
llama.cpp capability without reusing a false context predicate. The architect's approval of all
required bounded-spike directions therefore includes a protocol v2 successor that adds only the
llama.cpp b9986 constraint vocabulary and leaves profile v0 mathematics and the complete frozen v1
definition unchanged. There is no released or external v1 consumer.

After the stock b9986 UBSan pause and a separate tradeoff review, the architect approved private
validation of option 3 on 2026-07-15: an audited defined-arithmetic correction under a distinct
source identity, with no suppression and no claim that corrected code is stock. That approval
activates only `A3-LLAMA-10` validation and this queue review. It does not make the final engine
promotion decision described above.

## A3 sanitizer checkpoint disposition

- **Decision:** `PAUSE` at the remote `A3-LLAMA-10` sanitizer checkpoint
- **Completed evidence:** Candle proof spike; llama.cpp local macOS arm64 and isolated Linux
  aarch64 checkpoint; remote ordinary Linux, ASan, macOS, and Windows debug and release execution
- **Stock result:** unmodified b9986 still executes nonzero pointer arithmetic from a null pointer in
  `ggml_graph_nbytes` and remains a historical `PAUSE`
- **Candidate result:** policy `b9986+inferspec.ggml-graph-size-defined-arithmetic.v1` replaces only
  size-only null-pointer accumulation with checked integer arithmetic under a distinct identity
- **Correction SHA-256:**
  `10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017`
- **Effective `ggml/src/ggml.c` SHA-256:**
  `f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d`
- **Scientific checkpoint:** 74 real-layout cases pass across alignment, bitset-word, hash-prime,
  and default-graph-size boundaries; graph signatures are unchanged; three fresh processes per mode
  are bitwise repeatable; uninstrumented and instrumented final logits are bitwise identical; the
  complete adapter suite passes 36 tests: 18 library, one native-build contract, seven proof
  checkpoint, and ten subprocess protocol tests
- **Dispatch identity:** schema v2 records the deterministic, newline-terminated
  `explicit_system_link_libraries` manifest. Windows records the direct `advapi32` request; the field
  is not a complete transitive imported-DLL audit
- **Windows portability:** run `29477859607`, job `87554683301`, used clang-cl 20.1.8 for
  `x86_64-pc-windows-msvc`; exact `.lib` archives, Advapi32 linkage, and all 36 debug and release
  tests passed without unresolved or other `LNK` diagnostics
- **Sanitizers:** full Rust plus native ASan passes with leak detection; unsuppressed
  halt-on-first-error Linux x86_64 UBSan reports exactly one known runtime error at
  `ggml-cpu.c:1243:21` through `ggml_vec_dot_f32`, with no new sanitizer class
- **Containment:** the disconnected Cargo-offline Linux suite passes; peak RSS is 39,528 KiB, 15.1
  percent of the 256 MiB review ceiling and 7.5 percent of the 512 MiB hard profile
- **Upstream check:** as observed at 2026-07-16T07:21:55Z, official master
  `5839ba352471b2a7b45e7ba401619a6896f10f8b` and latest release b10038 at
  `a320cbfcb7056b7b81fb854d97fe01d0ea77c4b5` have byte-identical relevant source and retain all 58
  explicit trait casts: three vector-dot, 28 from-float, and 27 to-float; issue `#6202` has no linked
  correction
- **Remaining evidence:** a reviewed upstream trait-function correction or viable reviewed pin and
  complete identity and scientific revalidation against it
- **Portability residuals:** Windows proves clang-cl with the MSVC ABI rather than the `cl.exe`
  frontend; hosted tool versions may drift but are recorded; explicit system-link identity is not a
  full transitive imported-DLL audit
- **Rejected:** suppressing the check, patching while retaining stock identity, or repinning only to
  make the gate green
- **Not activated:** numerical cross-engine comparison, engine integration, later Gate A expansion,
  campaigns, or Phases B-E
- **Owner:** InferSpec architect
- **Date:** 2026-07-16

The stock reproduction and tradeoffs are recorded in
[`llama-cpp-b9986-ubsan-review.md`](llama-cpp-b9986-ubsan-review.md). The exact candidate semantics,
identity, and acceptance matrix are recorded in
[`llama-cpp-b9986-defined-arithmetic-candidate.md`](llama-cpp-b9986-defined-arithmetic-candidate.md).
The executed validation is recorded in
[`llama-cpp-b9986-spike-evidence.md`](llama-cpp-b9986-spike-evidence.md).
