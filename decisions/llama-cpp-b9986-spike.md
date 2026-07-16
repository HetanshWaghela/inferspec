# A3 llama.cpp b9986 proof spike

- **Status:** `PAUSE` at `A3-LLAMA-10`; remote source identity and Linux, macOS, and Windows
  portability execution pass, but Linux x86_64 UBSan exposes an unresolved upstream trait-function
  cast family
- **Task ID:** `A3-LLAMA-01` through `A3-LLAMA-10`
- **Decision:** Prove the neutral seams with a pinned b9986 baseline, the exact defined-arithmetic
  correction, and separately identified graph instrumentation
- **Current default:** Portable static CPU archives, one thread, f32 weights and KV, exact tiny proof envelope
- **Owner:** InferSpec architect
- **Date:** 2026-07-13

## Task contract

Purpose: Prove a second, independently implemented external engine can traverse the canonical
fixture, derived-artifact, subprocess, protocol, normalization, identity, repeatability, and graph
visibility boundaries without changing v0 mathematics or enabling numerical conformance judgment.

Dependencies: F-01 through F-10, the accepted v0 mathematical profile, the reviewed Candle stock
spike, and the architect-approved llama.cpp continuation recorded in
`first-queue-engine-options.md`.

Inputs: `spec/VERSION` v0, canonical fixture bundles, protocol v2, the F-08 runner, the F-09
normalizer, the F-10 repeatability probe, untouched llama.cpp tag `b9986` at commit
`91c631b21d6e5d09e9c6659efdf6baeef5a44ddb` with tree
`17e857349a47a0010e494c4fb8cca692a68bd1e1`, and the exact separately identified correction in
[`llama-cpp-b9986-defined-arithmetic-candidate.md`](llama-cpp-b9986-defined-arithmetic-candidate.md).

Single output: Two separately identified adapter executables built from one nested Cargo workspace:

1. an uninstrumented candidate CPU/f32 executable with no evaluation callback, emitting the
   required generated token sequence and final evaluated logits as its only numerical observation
   family;
2. an instrumented CPU/f32 executable using the public `cb_eval` boundary, emitting final logits,
   and only the approved final-position Q, K, V, and final-norm observations after canonical
   normalization. It validates separately pinned prefill and decode graph signatures internally and
   records their canonical digests in dispatch evidence; graph signatures are not protocol
   observations.

Both executables consume only verified canonical fixture bundles. A private Rust exporter derives a
minimal trusted GGUF in the runner-owned temporary area. No public adapter API accepts an arbitrary
GGUF path, and no Python converter runs in the adapter process.

Primary local behavioral command:

```sh
cargo test --manifest-path adapters/llama-cpp/Cargo.toml --all-features --locked
```

Expected evidence:

- a recursive clean checkout contains the exact upstream commit and tree without build-time
  downloads;
- missing, dirty, or incorrectly pinned upstream source fails before native compilation;
- the Rust exporter produces byte-identical GGUF and provenance records twice from one fixture;
- a logically independent parser proves exact metadata, tensor inventory, shapes, offsets, source
  correspondence, Q/K permutation, digest, and file length before llama.cpp is invoked;
- the pinned candidate loader accepts the generated artifact with tensor checking enabled;
- uninstrumented and instrumented handshakes truthfully declare distinct implementation and evaluator
  identities and exact capabilities;
- prefill and cached token-at-a-time decode preserve R7 committed/pending semantics;
- direct ascending-token strict-greater greedy selection preserves the lowest-ID exact tie rule;
- three fresh uninstrumented subprocesses and three fresh instrumented subprocesses are bitwise repeatable
  within their respective recorded execution contexts;
- uninstrumented and instrumented final logits match bitwise as an instrumentation-sensitivity
  check only;
- graph nodes are selected by ordered signature, operation, dtype, and shape, never name alone;
- Q/K callback coordinates are inverse-permuted to canonical half-split order, while V is not;
- public runtime queries prove the pinned padded context, batch, microbatch, sequence, and thread
  values; bridge parameter captures prove submitted f32 K/V, disabled flash/offload, and null
  uninstrumented
  callback values; backend queries prove one CPU device, no GPU offload, and no RPC support;
- build inspection proves static llama/ggml archives with the reviewed portable CPU flags and no
  linked accelerator, BLAS, OpenMP, RPC, or server dependency;
- Linux, macOS, and Windows build and execute both modes from a clean recursive checkout;
- Linux sanitizer coverage exercises the writer, parser, C++ bridge, loader, decode, callback, and
  cleanup paths.

The primary behavioral command is necessary but not sufficient. Local completion also requires
every format, clippy, warnings-denied documentation, dependency-policy, native
cache/source/symbol, sanitizer, clean recursive-checkout, and available host execution gate in
this contract. Remote portability proceeded through a fail-closed sequence. Run `29416386832`
rejected clone-dependent source identity. Run `29419188905` corrected that identity and exposed
Windows legacy-path overflow plus the Linux x86_64 UBSan trait-call failure. Run `29421734857`
validated short source staging but selected GNU-style `.a` archives on Windows. Run `29423845985`
selected MSVC `.lib` archives, but `cl.exe` failed on upstream conversion warnings promoted by
`/WX`. Run `29425075874` selected clang-cl but reached the project bridge with C++ exceptions
disabled. Run `29475731573` compiled the bridge with audited `/EHs` and correct `.lib` archives,
then failed the final Rust link because `advapi32.lib` was absent from the manually linked static
closure.

Run `29477859607` at commit `2a57aed1770938eeab7c17ff678c5e511bcd903b` completed with seven green
jobs and only the known UBSan job red. Windows job `87554683301` used clang-cl 20.1.8 targeting
`x86_64-pc-windows-msvc`, passed the exact `.lib` archive contract and Advapi32 boundary test,
linked without unresolved symbols or other `LNK` diagnostics, and passed all 36 tests in both debug
and release. Linux x86_64 UBSan reported exactly one known runtime error at `ggml-cpu.c:1243:21`
through `ggml_vec_dot_f32`, with no new sanitizer class. A reviewed upstream sanitizer correction
or newly reviewed pin remains required before promotion.

Do not:

- accept external or arbitrary GGUF, add a general GGUF importer, or place derived GGUF in the
  canonical fixture inventory;
- run the official Python converter, PyTorch, Transformers, a tokenizer runtime, or network access
  in adapter execution;
- patch, prune, fork, or copy llama.cpp model code under the stock identity;
- enable GPU, Metal, Accelerate, BLAS, OpenMP, RPC, server, remote backend, flash attention,
  quantization, mmap, repacking, batching, native-host tuning, fast-math, or parallel decode;
- represent an instrumented-only failure as a stock failure;
- expose raw ggml tensor layout, operational KV bytes, or a semantic state digest;
- map raw `kq` or `kq_soft_max` to canonical attention scores or probabilities;
- compare llama.cpp with Candle or the reference, invent a tolerance, define a ULP rule, or change
  near-tie policy;
- silently round canonical f64 parameters, transpose canonical matrix payloads, stop on EOS, or
  evaluate the final pending token;
- broaden the exact tiny proof envelope before measured resource evidence is reviewed;
- begin campaigns, reduction, later Gate A work, or Phases B-E.

Rollback path: Revert the task commits, nested generated lockfile, upstream gitlink, correction,
workspace exclusion, and CI jobs. Retain the review evidence if the pinned baseline or separately
identified candidate cannot remain exact, portable, repeatable, or safely bounded. Return `PAUSE`
or `PIVOT`; never repair disagreement with a tolerance or an engine switch inside this task.

## Exact initial capability envelope

The first spike deliberately admits only the exact tiny model envelope already used by the Candle
proof. This is a proof checkpoint, not the eventual Gate A adapter capability:

```text
vocabulary size       = 3
context length        = 4
decoder layers        = 1
hidden size           = 4
query heads           = 2
key/value heads       = 1
intermediate size     = 6
tied embeddings       = true or false
weight dtype          = f32
operational KV dtype  = f32
device                = CPU
```

`rope_theta` and `rms_norm_epsilon` remain capability values only when their
`f64 -> f32 -> f64` round trip is exact. Scenarios remain subject to the existing validated R7
context relation. Token IDs must fit llama.cpp's signed token domain.

One machine-checkable protocol predicate is the source of truth for handshake and execution. It
must reject a case outside this envelope before source-weight reads, GGUF allocation, or native
model construction. Exporter permutation property tests may cover wider validated shapes without
advertising them as executable capabilities.

Frozen protocol v1 cannot truthfully encode this exact engine predicate because its context enum
contains only the reference and stock-Candle constraints. The approved spike therefore introduces
protocol v2 with `stock_llama_cpp_b9986_v0` while preserving the complete frozen v1 document and
wire definition. Protocol v2 changes only the capability vocabulary needed by this adapter; it
does not change profile v0 mathematics, framing, observations, completion, or error codes. The
reference and Candle adapters move to the successor wire version with identical capabilities and
behavior. No v1 compatibility runtime is added because no external consumer or release exists.

The llama predicate checks all exact dimensions above, exact f32 round trips for theta and epsilon,
the signed native token domain, and the validated R7 relation. The protocol and adapter call this
same predicate. Neither `validated_model_context` nor `stock_candle_v0` may be reused.

This exact envelope avoids inventing a llama.cpp whole-process memory model before measurement.
The evidence record must include actual peak memory and derived-artifact size. Broader model,
context, prompt, callback, or GGUF limits require a later architect review informed by those
measurements. The prior Candle 64 MiB estimate is not reused as a llama.cpp bound.

## Named runner resource profile

`llama_cpp_b9986_tiny_v0` is the only accepted runner profile for this spike:

```text
wall time                 = 60 seconds
stdout                    = 128 KiB
stderr                    = 128 KiB
single frame              = 64 KiB
protocol blobs            = 1 MiB
safetensors header        = 64 KiB
runner temporary tree     = 4 MiB
derived GGUF              = 1 MiB
callback nodes            = 4
callback bytes total      = 64 KiB
hard process-tree memory  = 512 MiB where enforceable
```

The protocol limits are conservative containment ceilings, not numerical tolerances or capability
claims. Exact-envelope checked arithmetic must prove source weights, GGUF, callback capture, logits,
tokens, positions, and tensor products fit their smaller structural maxima before reading source
payloads or allocating output. GGUF bytes count against the temporary-tree ceiling, not protocol
blob output. Acceptance requires measured peak RSS below half the hard ceiling on the Linux proof
runner; exceeding that review threshold pauses rather than silently raising the ceiling. A
designated Linux containment job requests the hard limit only on a runner advertising enforceable
cgroup delegation and fails closed if installation fails. Other Linux jobs record the hard limit as
unverified rather than claiming it. macOS records that the current runner cannot enforce a kernel
hard-memory limit. Windows requires the existing Job Object path where the hard-limit gate runs.

The canonical safetensors file inherits the 1 MiB protocol-blob ceiling. Before JSON or safetensors
deserialization, its header is limited to 64 KiB and its top-level key count is limited to the exact
tied or untied tensor inventory plus the single reserved `__metadata__` entry. These are parser
containment bounds only and do not change tensor semantics.

## Deterministic GGUF boundary

The runtime exporter is a small private Rust implementation, not the upstream Python converter.
This is the separately reviewed deterministic-exporter option already identified by the queue
review. It reduces the runtime dependency and attack surface while retaining the official pinned
converter as an independent mapping oracle during development.

The exporter supports exactly GGUF v3, little-endian encoding, 32-byte alignment, zero padding,
one unsplit file, fixed key order, fixed tensor order, and f32 tensor payloads. Required metadata is:

| Key | Type | Value |
|---|---|---|
| `general.architecture` | string | `llama` |
| `general.name` | string | `inferspec-v0-proof` |
| `general.alignment` | u32 | `32` |
| `general.file_type` | u32 | `0` |
| `llama.vocab_size` | u32 | model vocabulary size |
| `llama.context_length` | u32 | model context length |
| `llama.embedding_length` | u32 | hidden size |
| `llama.block_count` | u32 | layer count |
| `llama.feed_forward_length` | u32 | intermediate size |
| `llama.attention.head_count` | u32 | query heads |
| `llama.attention.head_count_kv` | u32 | KV heads |
| `llama.attention.key_length` | u32 | head dimension |
| `llama.attention.value_length` | u32 | head dimension |
| `llama.rope.dimension_count` | u32 | head dimension |
| `llama.rope.freq_base` | f32 | exact admitted theta |
| `llama.rope.scaling.type` | string | `none` |
| `llama.attention.layer_norm_rms_epsilon` | f32 | exact admitted epsilon |
| `llama.attention.causal` | bool | `true` |
| `tokenizer.ggml.model` | string | `none` |

Pinned b9986 constructs dummy vocabulary entries from `llama.vocab_size` for tokenizer model
`none`. The adapter passes token IDs directly, so it emits no tokenizer strings, merges, BOS, EOS,
or sampling metadata.

Canonical row-major `[out, in]` matrix bytes are not transposed. GGUF descriptor dimensions are the
reversed logical dimensions expected by ggml. Tensor names map exactly:

| Canonical | GGUF |
|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` |
| `model.layers.L.input_layernorm.weight` | `blk.L.attn_norm.weight` |
| `model.layers.L.self_attn.q_proj.weight` | `blk.L.attn_q.weight` |
| `model.layers.L.self_attn.k_proj.weight` | `blk.L.attn_k.weight` |
| `model.layers.L.self_attn.v_proj.weight` | `blk.L.attn_v.weight` |
| `model.layers.L.self_attn.o_proj.weight` | `blk.L.attn_output.weight` |
| `model.layers.L.post_attention_layernorm.weight` | `blk.L.ffn_norm.weight` |
| `model.layers.L.mlp.gate_proj.weight` | `blk.L.ffn_gate.weight` |
| `model.layers.L.mlp.up_proj.weight` | `blk.L.ffn_up.weight` |
| `model.layers.L.mlp.down_proj.weight` | `blk.L.ffn_down.weight` |
| `model.norm.weight` | `output_norm.weight` |
| `lm_head.weight` | `output.weight` |

Tied embeddings omit `output.weight`; the pinned candidate aliases the token embedding. Untied
embeddings require it.

For Q and K only, each even head dimension `D = 2M` maps canonical half-split rows to llama.cpp
adjacent pairs:

```text
llama_row[2j]     = canonical_row[j]
llama_row[2j + 1] = canonical_row[j + M]
```

Q applies the mapping independently per query head. K applies it independently per KV head. V and
all other tensors retain their exact source bytes. The independent parser recomputes all inventory,
offset, shape, payload, inverse-mapping, finiteness, and digest evidence without trusting writer
bookkeeping.

The exporter manifest records the source `FixtureId`, config and source-weight digests, exporter
schema/version/source digest, mapping version/digest, llama.cpp tag/commit/tree, GGUF version,
ordered metadata digest, GGUF digest, and byte length. Derived GGUF is never a protocol observation
and is removed on both success and failure where portable.

A required development gate runs pinned `convert_hf_to_gguf.py` and `conversion/llama.py` from the
same commit against a deterministic project-owned Hugging Face wrapper in a fully locked offline
Python wheel environment. The two exporters must agree on parsed semantic metadata, tensor
inventory, shapes, dtypes, and exact tensor bytes, especially Q and K. Whole-file identity between
the official and Rust exporters is not required because tokenizer and nonsemantic metadata may
differ. Each exporter must be byte-repeatable independently.

The oracle uses CPython 3.13.12. A generated hashed requirements file records every exact wheel
version and SHA-256 in a committed wheel manifest. Installation uses `--no-index`,
`--require-hashes`, and a project-controlled wheel directory. Execution sets `HF_HUB_OFFLINE=1`
and `TRANSFORMERS_OFFLINE=1`, runs under OS-level network denial where supported, and records the
dependency audit result. The converter environment and wheels are absent from adapter runtime and
release artifacts.

## Pinned stock build

llama.cpp is a git submodule pinned to the full commit. Cargo and CMake never fetch it. A missing,
dirty, or wrong-revision checkout fails before native compilation. The parent checkout uses
recursive submodule initialization and verifies the commit, tree, source manifest, and MIT license.
The commit and tree are authoritative; tag presence is evidence only because a shallow clone may
not carry the tag ref. `b9986` is a lightweight, unverifiable tag.

```text
commit                    = 91c631b21d6e5d09e9c6659efdf6baeef5a44ddb
tree                      = 17e857349a47a0010e494c4fb8cca692a68bd1e1
git-manifest SHA-256      = 4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1
LICENSE SHA-256           = 94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d
```

The git manifest digest is SHA-256 over the exact `git ls-files -s` byte stream. It excludes Git
metadata and out-of-source build products.

The nested adapter build uses Release-mode upstream static llama/ggml archives and a narrow
project-owned C++ RAII bridge. Every C ABI entrypoint catches C++ exceptions, and Rust panics are
contained before the ABI. Upstream assertions and `GGML_ABORT` remain uncatchable and become typed
contained subprocess failures. The bridge owns upstream structs; Rust does not duplicate unstable
upstream struct layouts.

The complete cache is audited, including these required values:

```text
BUILD_SHARED_LIBS=OFF
CMAKE_EXPORT_COMPILE_COMMANDS=ON
LLAMA_BUILD_COMMON=OFF
LLAMA_BUILD_TESTS=OFF
LLAMA_BUILD_TOOLS=OFF
LLAMA_BUILD_EXAMPLES=OFF
LLAMA_BUILD_SERVER=OFF
LLAMA_BUILD_APP=OFF
LLAMA_BUILD_UI=OFF
LLAMA_USE_PREBUILT_UI=OFF
LLAMA_OPENSSL=OFF
LLAMA_LLGUIDANCE=OFF
LLAMA_TOOLS_INSTALL=OFF
LLAMA_TESTS_INSTALL=OFF
LLAMA_ALL_WARNINGS=ON
LLAMA_FATAL_WARNINGS=ON
LLAMA_BUILD_NUMBER=9986
LLAMA_BUILD_COMMIT=91c631b21d6e5d09e9c6659efdf6baeef5a44ddb
GGML_BUILD_TESTS=OFF
GGML_BUILD_EXAMPLES=OFF
GGML_STATIC=OFF
GGML_BACKEND_DL=OFF
GGML_NATIVE=OFF
GGML_LTO=OFF
GGML_CCACHE=OFF
GGML_CPU=ON
GGML_CPU_HBM=OFF
GGML_CPU_REPACK=OFF
GGML_CPU_KLEIDIAI=OFF
GGML_CPU_ALL_VARIANTS=OFF
GGML_CANN=OFF
GGML_ACCELERATE=OFF
GGML_BLAS=OFF
GGML_LLAMAFILE=OFF
GGML_OPENMP=OFF
GGML_RPC=OFF
GGML_CUDA=OFF
GGML_HIP=OFF
GGML_MUSA=OFF
GGML_METAL=OFF
GGML_VULKAN=OFF
GGML_WEBGPU=OFF
GGML_ZDNN=OFF
GGML_VIRTGPU=OFF
GGML_VIRTGPU_BACKEND=OFF
GGML_SYCL=OFF
GGML_OPENVINO=OFF
GGML_ET=OFF
GGML_OPENCL=OFF
GGML_HEXAGON=OFF
GGML_ZENDNN=OFF
GGML_ALL_WARNINGS=ON
GGML_FATAL_WARNINGS=ON
GGML_SSE42=OFF
GGML_AVX=OFF
GGML_AVX_VNNI=OFF
GGML_AVX2=OFF
GGML_BMI2=OFF
GGML_FMA=OFF
GGML_F16C=OFF
GGML_AVX512=OFF
GGML_AVX512_VBMI=OFF
GGML_AVX512_VNNI=OFF
GGML_AVX512_BF16=OFF
GGML_AMX_TILE=OFF
GGML_AMX_INT8=OFF
GGML_AMX_BF16=OFF
```

The x86-only settings are applied conditionally where upstream exposes them. Effective compile
commands must contain no native tuning or prohibited ISA flag. Host-tuned or accelerated builds
require a distinct later identity. `GGML_STATIC` remains off because upstream
uses it to request whole-executable static linkage on Unix; `BUILD_SHARED_LIBS=OFF` supplies the
required project static archives.

Build identity includes the submodule commit/tree/source manifest/license digests, CMake version,
generator, normalized cache and `compile_commands.json` digests, compiled-source manifest, compiler
paths and versions, complete flags, static-library digests, Rust lock/feature/source digests, final
executable digest, linked-library inspection, and target triple. Dispatch identity schema v2 adds
the deterministic, newline-terminated `explicit_system_link_libraries` manifest. It records
`advapi32` for `windows-msvc`; `c++` for Apple, FreeBSD, and OpenBSD; and `stdc++` for other
supported targets. This field records direct build-script requests, not the final executable's
complete transitive imported-library closure. Repository and build prefixes are normalized before
identity hashing; raw path-bearing digests remain evidence only.

The upstream static closure remains broad even with features disabled. Compile-unit, final-symbol,
and linked-object manifests record it explicitly. Adapter and bridge reference guards reject loader,
RPC, sampler, chat, quantize, model-save, and server APIs. The spike does not describe the native
closure as minimal.

## Runtime controls

The bridge begins from upstream default structs but explicitly assigns every field. Model parameters
set `devices=[CPU,null]`, null tensor-buffer overrides, zero GPU layers, split none, main GPU zero,
null tensor split, null progress callback and null progress-callback user data, null metadata
overrides, vocabulary-only false,
mmap/direct-I/O/mlock false, tensor checking true, extra buffers false, host buffers enabled, and
ordinary allocation.

Context parameters request context 4, prompt-sized batch and microbatch, one sequence, no recurrent
snapshot, one output, one execution thread, one batch thread, default context type, RoPE scaling
none, exact admitted RoPE base, scale 1, YaRN extension 0, attention factor 1, both beta values 0,
original YaRN context 4, defragmentation threshold 0, pooling none, causal attention, flash disabled,
f32 K and V, null abort callback/user data, no embeddings, no KQV or operation offload, performance
collection disabled, full SWA true, unified KV false, null samplers, zero sampler count, and null
other context. Stock sets callback and callback user data null.

Bridge parameter tests distinguish every explicit RoPE and YaRN submission above from the GGUF or
upstream default path.

Pinned b9986 pads requested context 4 to 256. Public getters must therefore report context and
per-sequence context 256, prompt-sized batch and microbatch, one sequence, and one thread. Requested
and effective values are recorded separately, model training context remains 4, and the adapter
continues to reject `P + N - 1 > 4`. Submitted non-queryable parameters are captured and asserted
before construction; source and behavioral tests cover them without claiming nonexistent getters.

The batch supplies every token ID, absolute position, sequence ID zero, and one final-logit request
explicitly. The prompt evaluates positions `0..P-1`. For `N` emissions, the adapter evaluates only
the first `N-1` emitted tokens at positions `P..P+N-2`. Thus committed positions remain `P+N-1`,
and the final emitted token remains pending.

The bridge returns exactly `vocab_size` finite f32 logits. Rust widens each with `f64::from` and
selects the next token by ascending ID with strict `>`.

## Stock and instrumented separation

Stock and instrumented modes have separate executable names, implementation IDs, evaluator IDs,
binary digests, and dispatch identities. Stock sets `cb_eval = null` and advertises only final
evaluated logits.

Instrumented mode selects callback nodes by an ordered tuple of graph phase, ordinal, exact name,
operation, dtype, rank, shape, and strides. Missing, duplicate, unexpected, or reordered signature
points fail closed. The initial callback requests only final-position post-RoPE Q, post-RoPE K, V,
and `result_norm`. Q/K values are inverse-permuted to canonical half-split coordinates. V is not
permuted. Raw ggml layouts never cross the protocol.

The callback receives whole tensors. Before `ggml_backend_tensor_get`, the bridge validates rank,
shape, strides, checked element product, and checked byte count against the fixed four-node and
64-KiB capture ceilings. Allocation never trusts graph metadata alone. It copies the bounded tensor
internally and then extracts the final position. Callback failure and Rust panic cannot cross the C
ABI.

Instrumented mode advertises only final-position attention query, attention key, attention value,
final norm, and logits. It does not expose scores, probabilities, all-position claims, operational
KV state, or semantic state.

The callback can change scheduler behavior. Three fresh instrumented runs must therefore be
repeatable independently. Stock and instrumented final logits must also match bitwise. Any mismatch
is `INSTRUMENTATION_SENSITIVE`: stop the spike, do not apply tolerance, and do not use instrumented
observations as stock localization evidence.

## Security boundary and residuals

Only InferSpec-generated GGUF reaches the pinned parser after strict Rust preflight. The process
inherits no credential-bearing environment variables or intentionally passed credential handles,
exposes no arbitrary model path, and contains no statically linked RPC or server implementation.
Adapter and bridge code make no socket calls. Host-user filesystem access remains because this is
not a user-identity, keychain, inherited-authority, or filesystem credential sandbox.
The runner remains process/resource containment, not a network or filesystem sandbox.

In b9986, `GGML_BACKEND_DL=OFF` controls backend construction but does not remove the public dynamic
loader implementation from the static source archive. The graph-size correction therefore carries
its exact digest and a distinct non-stock source identity. It does not change or remove the dynamic
loader implementation. Acceptance proves:

- `GGML_BACKEND_PATH` and platform loader variables are absent;
- the private working directory starts with only the verified fixture and controlled blob area;
- the executable directory is trusted, contains no matching backend library, and is not written by
  adapter code; same-user permissions are not claimed as a security boundary;
- neither directory contains a matching backend library before or after execution;
- adapter and bridge code never call a `ggml_backend_load*` API;
- runtime registration contains exactly one CPU device;
- `llama_supports_rpc()` and `llama_supports_gpu_offload()` are false.

The static CPU registry is initialized and enumerated before support queries, because those queries
may load backends when the registry is empty. OS-level network denial is verified separately where
supported. macOS and Windows record it as unverified if no equivalent deny mechanism is available.

The existence of dormant loader code remains a recorded trusted-build risk. The spike does not
claim an operating-system sandbox or safety for hostile engine binaries, GGUF, plugins, or local
users. A same-UID process retains host filesystem authority, so transient writes outside the
runner-owned tree are not excluded by F-08.

The exporter creates the file exclusively with no-follow semantics in the runner-owned area. Rust
preflight retains the same open file object, rewinds it, duplicates its POSIX descriptor or Windows
OS handle with explicit ownership, and the C++ CRT converts that duplicate to `FILE *`. Only
`llama_model_load_from_file_ptr` may load it. Path and split-model load APIs are forbidden. Tests
cover every ownership and close path and prove the loader call count is zero after any parser
rejection.

Failure ownership is frozen in this order:

1. request sequencing or portable paths: `InvalidRequest`;
2. manifest and `FixtureId` validation, bounded config/scenario member length and digest checks,
   decode, and `CaseSpec` construction: `InvalidFixture`;
3. exact predicate rejection: `UnsupportedCapability`;
4. source inventory, length, digest, finiteness, or fixture identity: `InvalidFixture`;
5. exporter/write failure after an admitted verified fixture: `Internal`;
6. independent GGUF or provenance disagreement: `Internal`, with no native loader call;
7. uninstrumented loader, context, decode, logits, or control failure: `Internal`;
8. callback signature/copy/normalization failure: instrumented `Internal` only;
9. unequal uninstrumented/instrumented logits: `INSTRUMENTATION_SENSITIVE` and immediate review.

Items 1 through 8 use existing protocol `AdapterErrorCode` values. Item 9 is a runner/evidence
verdict produced only after separately successful uninstrumented and instrumented runs. It is never an
adapter terminal event or protocol error code.

## Acceptance coverage before implementation

Tests must be written or activated and observed failing before their corresponding production
behavior is implemented. The suite includes:

- exact hand-worked and property-based Q/K permutation and inverse cases, including GQA and no
  cross-head mixing;
- byte identity for unchanged V, O, MLP, norm, embedding, and output tensors;
- exact GGUF metadata, order, types, tensor names, ranks, reversed descriptor shapes, offsets,
  alignment, padding, tied/untied inventory, and double-export bytes;
- parser mutation coverage for magic, version, counts, strings, ranks, shapes, types, offsets,
  alignment, gaps, overlaps, truncation, trailing bytes, nonfinite payload, changed payload, digest,
  duplicates, missing items, unknown items, and split metadata;
- capability rejection before weight read or output creation for every model-envelope,
  f32-representability, signed-token, position, and arithmetic boundary;
- FFI null, length, conversion, forced-exception, callback-failure, repeated-create/free, and
  cleanup paths without unwinding across the ABI;
- uninstrumented prefill, `P=1,N=1`, `P=1,N=2`, multi-token prompt/decode, GQA, nonzero RoPE, tied/untied
  output, exact tie, output-head causality, logit length/finiteness/widening, and no-callback cases;
- pinned prefill/decode graph signatures, duplicate-name disambiguation, exact Q/K/V/final-norm
  shape and coordinate normalization, and missing/changed-signature rejection;
- three-process uninstrumented and instrumented repeatability, exact
  uninstrumented/instrumented final-logit equality, and instrumentation-sensitive classification;
- cache-variable, compiled-source, symbol, runtime-registry, linked-library, no-network-surface, and
  clean recursive-checkout checks;
- separate Linux ASan and UBSan native builds with halt-on-first-error settings, instrumenting the
  bridge and llama/ggml objects as well as Rust, plus root, Candle, and llama.cpp format, clippy,
  test, documentation, dependency, and portability gates. The sanitizer lifecycle covers exporter,
  mutation parser, handle transfer, forced C++ exceptions, load/decode, callback ask and capture,
  cleanup, and repeated construction.

## Optimization boundary

Safe proof optimizations are Release-mode upstream static archives, minimal GGUF metadata, no
tokenizer, final submitted-token logits only, no undeclared observation copies, checked
preallocation, bounded buffer reuse, and Cargo/CMake build caching that is never required for
correctness.

SIMD-specific native tuning, BLAS, Accelerate, OpenMP, fast-math, mmap, repacking, flash attention,
quantization, batching, parallel decode, GPU, and derived-artifact caching remain separate future
identities. Performance work may not silently change the portable proof path.

## Review and stop condition

Stop immediately if the Rust writer and independent parser disagree, official mapping and Q/K
tests disagree, uninstrumented or instrumented execution is not repeatable, their logits differ,
runtime controls are not honored, any non-CPU or RPC capability appears, malformed derived
bytes reach llama.cpp, or a clean recursive checkout needs undeclared state.

When every check passes, create `decisions/llama-cpp-b9986-spike-evidence.md` with exact local,
sanitizer, portability, identity, peak-memory, artifact-size, audit, and CI evidence. Then stop for
architect review. Do not continue into numerical cross-engine policy or later Gate A work.
