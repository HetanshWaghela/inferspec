# InferSpec v0 mathematical profile

- **Status:** Accepted for the F-05 through F-10 proof horizon
- **Decision owner:** Architect
- **Specification boundary:** `spec/VERSION` v0
- **Scope:** One tiny dense, decoder-only, Llama-like GQA model on fp32 CPU source data

This record freezes the first profile's mathematical meaning before F-05. Published profile
versions are immutable. A later profile may supersede v0, but an implementation, adapter, or
comparison policy may not silently change these rules.

## Normative architecture semantics

### R1 - Canonical parameters and tensor orientation

The canonical source tensors use Hugging Face-compatible names. Every matrix has logical shape
`[out_features, in_features]`; vectors have shape `[features]`. Matrix-vector multiplication is
therefore `y[o] = sum_i W[o, i] * x[i]`. The complete parameter set is:

| Canonical name | Logical shape |
|---|---|
| `model.embed_tokens.weight` | `[vocab_size, hidden_size]` |
| `model.layers.{L}.input_layernorm.weight` | `[hidden_size]` |
| `model.layers.{L}.self_attn.q_proj.weight` | `[query_head_count * head_dim, hidden_size]` |
| `model.layers.{L}.self_attn.k_proj.weight` | `[kv_head_count * head_dim, hidden_size]` |
| `model.layers.{L}.self_attn.v_proj.weight` | `[kv_head_count * head_dim, hidden_size]` |
| `model.layers.{L}.self_attn.o_proj.weight` | `[hidden_size, query_head_count * head_dim]` |
| `model.layers.{L}.post_attention_layernorm.weight` | `[hidden_size]` |
| `model.layers.{L}.mlp.gate_proj.weight` | `[intermediate_size, hidden_size]` |
| `model.layers.{L}.mlp.up_proj.weight` | `[intermediate_size, hidden_size]` |
| `model.layers.{L}.mlp.down_proj.weight` | `[hidden_size, intermediate_size]` |
| `model.norm.weight` | `[hidden_size]` |
| `lm_head.weight` | `[vocab_size, hidden_size]` |

`L` is the zero-based layer index. `head_dim = hidden_size / query_head_count` and is even.
When `tied_embeddings` is true, `lm_head.weight` is the same semantic tensor as
`model.embed_tokens.weight`, not a separately supplied value. There are no biases.

### R2 - Pre-norm residual block

Let `x_l,t` be the residual stream at layer `l`, absolute position `t`. A block is evaluated in
this exact semantic order:

```text
a_l,t       = RMSNorm(x_l,t, input_layernorm_l)
attn_l,t    = Attention_l(a_l,<=t)
r_l,t       = x_l,t + attn_l,t
m_l,t       = RMSNorm(r_l,t, post_attention_layernorm_l)
ffn_l,t     = MLP_l(m_l,t)
x_(l+1),t   = r_l,t + ffn_l,t
```

After the last block,

```text
h_t      = RMSNorm(x_layer_count,t, model.norm.weight)
logits_t = lm_head.weight * h_t
```

There is no dropout, attention bias, MLP bias, residual scaling, or affine RMSNorm bias.

### R3 - RMSNorm

For width `H`, weight `w`, and the model's positive `rms_norm_epsilon`:

```text
mean_square = (sum_(i=0..H-1) x[i]^2) / H
RMSNorm(x,w)[i] = w[i] * x[i] / sqrt(mean_square + rms_norm_epsilon)
```

The epsilon is inside the square root. RMSNorm is applied before attention and before the MLP,
plus once after the final block as specified in R2.

### R4 - Half-split rotary position embedding

RoPE applies to the full even `head_dim = D` of queries and keys, before keys enter the cache.
For zero-based absolute token position `p` and `j in [0, D/2)`:

```text
frequency_j = rope_theta^(-2*j/D)
angle_p,j   = p * frequency_j
rot(x)[j]       = x[j]       * cos(angle_p,j) - x[j+D/2] * sin(angle_p,j)
rot(x)[j+D/2]   = x[j]       * sin(angle_p,j) + x[j+D/2] * cos(angle_p,j)
```

This half-split coordinate system is canonical. It is not the adjacent-pair storage convention
used by every engine.

### R5 - Grouped-query causal attention

Let `Hq = query_head_count`, `Hkv = kv_head_count`, `G = Hq / Hkv`, and `D = head_dim`.
Projection outputs are partitioned into heads without changing coordinate order. Query head `h`
uses key/value head `floor(h / G)`.

For query position `t`, eligible key positions are exactly `s <= t`. For an eligible `s`:

```text
score[h,t,s] = dot(q_rot[h,t], k_rot[floor(h/G),s]) / sqrt(D)
m[h,t]       = max_(u<=t) score[h,t,u]
alpha[h,t,s] = exp(score[h,t,s] - m[h,t])
               / sum_(u<=t) exp(score[h,t,u] - m[h,t])
head[h,t]    = sum_(s<=t) alpha[h,t,s] * v[floor(h/G),s]
```

Ineligible positions have mathematical score negative infinity and do not participate in the max,
exponential, denominator, or value sum. Concatenate heads in ascending query-head order and apply
`o_proj`. Softmax is the max-shifted equation above. An all-masked row is invalid and must not be
fabricated into zeros or NaNs.

### R6 - SwiGLU MLP

The gated MLP is:

```text
gate = gate_proj * x
up   = up_proj * x
silu(z) = z / (1 + exp(-z))
MLP(x) = down_proj * (silu(gate) elementwise-multiplied-by up)
```

`gate_proj` and `up_proj` are independent tensors. Their order must not be inferred from an
engine-specific fused representation.

### R7 - Prefill, greedy decode, and positions

Prompt token positions are zero-based `0..P-1`. Prefill evaluates the complete nonempty prompt
under the causal equation in R5. A decode scenario emits exactly `N = max_new_tokens` tokens.
The emitted token indices are `P..P+N-1`, but only the first `N-1` emitted tokens are evaluated to
produce the later emissions. The number of consumed input positions is therefore `P + N - 1`, and
structural validity requires `P + N - 1 <= context_length`. The first emitted token is selected
from the logits at prompt position `P-1`. For each later emission, the preceding emitted token is
evaluated at its absolute position before the next token is selected. The highest evaluated and
cached position after the scenario is `P+N-2`; the final emitted token at `P+N-1` remains pending
until a later step consumes it. Thus a full-context prompt may emit exactly one token. No EOS-based
early stop, sampling, batching, speculative decoding, or position reset exists in v0.

Greedy selection takes the greatest finite logit. If two or more logits are exactly equal at that
greatest value under the normative evaluator, the lowest token ID is selected.

### R8 - Semantic KV cache

At every layer the semantic cache contains, for each previously evaluated absolute position and KV
head, the post-RoPE key vector and the unrotated value vector in canonical component order. Cache
append order is increasing absolute position. The cache has no normative byte layout, padding,
capacity scheme, paging, quantization, or engine-specific strides. Incremental decode must have the
same mathematical result as evaluating the corresponding full prefix under R1-R7. After a prompt
of length `P` emits `N` tokens, the cache contains `P + N - 1` committed positions and excludes the
last emitted, not-yet-consumed token.

### R9 - Required reference observations

The scalar reference emits the plan's canonical logical ABI observations at these boundaries:

1. `token_ids`;
2. `embedding_out`;
3. `block[L].attn_out`, after `o_proj` and before the attention residual addition;
4. `block[L].mlp_out`, after `down_proj` and before the MLP residual addition;
5. `block[L].resid_out`, after the complete block;
6. `final_norm_out`;
7. `logits`;
8. `filtered_logits`, identical to `logits` in v0 because v0 defines no logit filtering; and
9. `state_digest`, for the semantic KV state.

F-05 golden localization additionally records `block[L].attention_norm_out`,
`block[L].q_post_rope`, `block[L].k_post_rope`, `block[L].v`,
`block[L].attention_scores`, `block[L].attention_probabilities`,
`block[L].post_attention_residual`, `block[L].ffn_norm_out`, `block[L].mlp_gate`,
`block[L].mlp_up`, and `block[L].mlp_product`. These points use the same logical coordinates but do
not become mandatory external-engine capabilities.

`state_digest` is BLAKE3 over this exact incremental input:

1. the ASCII domain separator `inferspec.semantic-kv-state.v0\0`;
2. `layer_count`, committed position count, `kv_head_count`, and `head_dim`, each as an unsigned
   32-bit little-endian integer; then
3. for layer, absolute position, and KV head in ascending order, every post-RoPE K component in
   ascending component order followed by every V component in ascending component order, each as
   its IEEE-754 binary64 bit pattern in little-endian order.

Signed-zero bits are preserved. A non-finite component is a typed reference failure and cannot be
digested. The terminal pending token described in R7-R8 is not included.

For decode, `token_ids` contains the prompt and all emissions and therefore has length `P+N`.
Embeddings, hidden observations, logits, and semantic cache state cover the `P+N-1` evaluated
positions through `P+N-2`. A stock external adapter is required to expose only the final evaluated
position's logits; additional hidden observations and `state_digest` are capability-declared.
`state_digest` is an exact reference repeatability and state-identity observation, not a tolerant
cross-engine comparison. An unavailable digest is reported honestly, and a digest mismatch alone
cannot support an engine accusation. Its semantic value is the 32 digest bytes; the control and
observation wire rendering is exactly 64 lowercase hexadecimal characters.

Coordinates are logical and row-major, with sequence position before the feature/head coordinates
defined above. Raw engine layouts never cross the observation ABI. Hidden-state hooks unavailable
from an adapter are not a v0 capability requirement; the reference's observations remain golden
localization points.

## Normative reference evaluation policy

### R10 - Source values and scalar f64 order

All model source weights are finite IEEE-754 binary32 bit patterns. `source-weights.bin` is their
concatenation as 4-byte little-endian values, traversing tensors in the exact R1 order and each
row-major tensor in logical coordinate order. `model.safetensors` must contain the identical f32
bits under the R1 names; generation verifies this rather than assuming it. Each source pattern is
decoded and promoted exactly to binary64 before mathematical evaluation. Signed zero is preserved.
Initial golden fixtures avoid subnormal source values without excluding them from the schema.
When embeddings are tied, neither artifact carries a separate `lm_head.weight` payload.
Embedding lookup produces those promoted values. The reference evaluates only scalar binary64
operations in the written order:

- matrix rows, vector coordinates, heads, layers, positions, and vocabulary IDs in ascending
  index order;
- every dot product and sum starts from positive zero and accumulates left to right;
- multiplication and addition are separate operations; fused multiply-add and reassociation are
  forbidden;
- every primitive result is rounded to IEEE-754 binary64 with round-to-nearest, ties-to-even; no
  extended-precision register value may cross an operation boundary, and gradual underflow is
  preserved rather than flushed to zero;
- max scans left to right; softmax denominator and weighted-value sums scan increasing key
  position;
- conversions back to binary32 do not occur inside the reference forward pass.

`rope_theta` and `rms_norm_epsilon` remain the canonical finite binary64 values carried by
`ModelSpec`; only source tensor elements begin as binary32.

The real-number equations R1-R8 define the architecture. This fixed f64 procedure defines the
reproducible normative reference evaluator. It is deliberately not an fp32 engine execution
contract and does not imply that an engine must reproduce reference bits.

### R11 - Portable transcendental evaluator

All reference `sin`, `cos`, `exp`, `pow`, and `sqrt` evaluations use the pure-Rust `libm`
dependency pinned exactly as `libm = "=0.2.16"`; host C libraries and platform intrinsics are not
substitutes. `pow(rope_theta, -2*j/D)` evaluates R4's frequency.
The Cargo dependency disables `libm` default features and enables `force-soft-floats`; the default
`arch` feature is forbidden because it permits architecture-specific implementations.
The evaluator computes integer `2*j`, converts it and `D` to binary64, divides and negates to form
the exponent, calls `libm::pow`, converts absolute position `p` to binary64, and multiplies it by
the frequency before calling `libm::sin` and `libm::cos`.
F-05 must prove bit stability of every golden observation on the configured Linux, macOS, and
Windows targets. If the pinned evaluator plus R10 order is not bit-stable, work stops and this
evaluator decision is revised explicitly. Goldens, equations, or comparison expectations must not
be weakened to conceal portability failure.

### R12 - Independent validator and authority

F-06 uses a small scalar Python validator written independently from the Rust reference. It follows
the equations and fixed scalar order in R1-R10, uses Python's independent standard-library math
functions and tensor loading, and must not import, bind to, translate, or mechanically reproduce
reference implementation code. NumPy and PyTorch are not required for v0 validation.

Agreement has two exact, non-tolerance relations. Cases whose complete operation chain is exactly
representable compare binary64 bits. Other cases, including nonzero-angle RoPE and nontrivial
transcendentals, round each validator and reference observation independently to IEEE-754 binary32
using round-to-nearest, ties-to-even, then compare those projected bits exactly. Binary64 absolute,
relative, and ULP distances are recorded only as measurements and have no pass threshold. This
binary32 projection is solely the F-06 independence check justified by the profile's fp32 source
domain; it is not an engine tolerance or execution-contract reference. Any projected mismatch or
exact-case mismatch pauses F-07 until its cause is resolved.

Every golden case declares `exact_f64` or `projected_f32` in canonical fixture metadata and states
the operator-chain reason. The Rust reference and Python validator consume that same declaration;
they may not independently downgrade a case after observing disagreement.

The Python validator implements binary32 projection explicitly from IEEE-754 fields with
round-to-nearest, ties-to-even; it does not rely on an unstated host cast. Structural values and
token IDs compare exactly. Semantic K/V components compare through the floating relation above;
R9's exact binary64 `state_digest` is a reference repeatability observation and is not used to hide
component-level validator disagreement. Deliberate fault fixtures must change at least one exact or
projected comparison so a same-bin perturbation cannot satisfy the fault-detection acceptance test.

## Non-normative adapter mappings

The canonical half-split RoPE layout and `[out, in]` tensors may be converted only at an adapter or
export boundary. A future llama.cpp exporter is expected to apply the engine revision's reversible
Q/K row permutation between canonical half-split coordinates and its native adjacent-pair
coordinates, separately per query or KV head. The mapping, direction, engine revision, and mapping
digest must be recorded and round-trip tested. It does not change R4 and is not part of F-05-F-10.

For half-head width `M = head_dim/2`, the forward mapping is explicitly
`W_adjacent[2*j] = W_half[j]` and `W_adjacent[2*j+1] = W_half[j+M]` for every input column and
`j in [0,M)`, separately within each Q or K head. The inverse mapping is
`W_half[j] = W_adjacent[2*j]` and `W_half[j+M] = W_adjacent[2*j+1]`. V and O are not permuted.

Likewise, transposition for an engine's storage convention, fused gate/up packing, cache layout,
and dtype conversion are derived adapter artifacts. They never reinterpret canonical source
weights.

## Assumptions

- `hidden_size`, `query_head_count`, and `kv_head_count` satisfy the validated divisibility rules;
  `head_dim` is even.
- Model and scenario inputs have already passed F-03 validation, including finite positive epsilon
  and theta, token vocabulary bounds, and the evaluated-position bound `P+N-1 <= context_length`.
- F-04 proves source and fixture byte length, identity, and digest integrity. F-05 separately proves
  tensor inventory, names, shapes, dtype, finiteness, and equality between source and safetensors
  bits before evaluation.
- A case is executable only while every required reference intermediate is finite. A non-finite
  intermediate is a typed reference failure, not a comparable logit.
- The first profile is fp32-source, CPU-oriented, dense, decoder-only, and deliberately tiny.

## Exclusions

V0 does not define biases, dropout, padding masks, sliding-window attention, local attention,
partial RoPE, RoPE scaling, position interpolation, learned positions, MoE, Mamba, convolution,
quantization, batching, speculative decoding, sampling, beam search, tokenizer semantics, EOS
stopping, GPU kernels, fused execution, serving, or a custom fixture container. It makes no
conformance claim for those features.

## Deferred comparison policy

Engine comparison tolerances are **not defined by this record**. In particular, R10 and R11 do not
license exact-bit accusations against fp32 engines. F-10 may load only architect-reviewed profile
comparison policy; it must not invent a global epsilon or infer tolerance from a passing fixture.

Near-tie thresholds and numerical uncertainty classification are deferred to that reviewed policy.
Until it exists, only exact equality under the normative evaluator uses the lowest-ID rule in R7.
An engine result whose winning margin is within an unresolved or near-tie region cannot support a
token-level accusation. Same-engine repeatability and self-noise measurement precede every
differential judgment.

## Required execution order and stop conditions

1. **F-05:** implement R1-R11 as an inspectable scalar Rust reference; add hand-authored golden
   outputs and every R9 intermediate; prove the portability condition in R11. Do not optimize.
2. **F-06:** independently implement R12; agree with the Rust reference on the golden suite and
   detect deliberate RoPE, mask, transpose, KV-position, and omission faults. Any unexplained
   disagreement pauses the queue.
3. **F-07:** expose the agreed reference through the framed subprocess protocol and prove it matches
   in-process execution.
4. **F-08:** contain hostile subprocess behavior without changing reference semantics or inheriting
   credentials.
5. **F-09:** normalize R9 observations into canonical coordinates; raw tensor layouts do not reach
   oracles.
6. **F-10:** measure repeatability first, classify exact ties safely, load reviewed comparator
   policy, and boundary-test comparator behavior. No unreviewed tolerance may be hard-coded.

External-engine integration begins only after the first queue review following F-10.

## Traceability

| Rule or evidence | `ModelSpec` / scenario field | Acceptance obligation |
|---|---|---|
| R1 dimensions and shapes | `vocab_size`, `hidden_size`, `layer_count`, `query_head_count`, `kv_head_count`, `intermediate_size`, `tied_embeddings`; derived `head_dim` | F-05 enumerates the exact canonical names/shapes and rejects missing, duplicate, or wrongly shaped tensors; F-04 preserves source bits |
| R2-R3 pre-norm and RMSNorm | `rms_norm_epsilon`, `layer_count`, `hidden_size` | F-05 hand cases cover both residual branches, epsilon placement, final norm, and named intermediates; F-06 agrees independently |
| R4 half-split RoPE | `rope_theta`; derived even `head_dim` | F-05 hand cases distinguish half-split from adjacent-pair and wrong position; F-06 catches the deliberate RoPE-position fault |
| R5 GQA and causal softmax | `query_head_count`, `kv_head_count`, `hidden_size`; derived grouping | F-05 covers KV sharing, causal exclusion, stable softmax, and full head concatenation; F-06 catches mask/transposition faults |
| R6 SwiGLU | `intermediate_size`, `hidden_size` | F-05 observes gate/up order and down projection; F-06 uses an independent expression |
| R7 prefill/decode | `ScenarioSpec::kind`, `tokens`, `max_new_tokens`, `context_length`, `vocab_size` | F-05 covers prefill, exactly `N` emissions, the `P+N-1` consumed-position bound, and the pending final token; F-10 covers exact lowest-ID ties without token accusation for deferred near ties |
| R8 semantic cache | layer/head dimensions and decode scenario | F-05 proves full-prefix versus incremental equivalence and cache append/position behavior; F-06 catches KV-position faults; F-07 preserves state across protocol execution |
| R9 observations | layer/head/sequence dimensions | F-05 emits all named points and the exact state digest; F-07 transports references; F-09 preserves the visible-token versus evaluated-position extents, canonicalizes coordinates deterministically, and prevents raw layouts from reaching oracles |
| R10 fixed f64 evaluator | all fp32 source tensors; f64 `rope_theta` and `rms_norm_epsilon` | F-05 validates both weight artifacts, source-bit promotion, round-to-nearest ties-to-even, gradual underflow, left-to-right reductions, and no intermediate narrowing; goldens include evaluator identity |
| R11 portable transcendentals | RoPE frequency/angle, RMSNorm and attention square roots, softmax/SwiGLU exponential | F-05 records `libm 0.2.16` and proves golden bits on Linux/macOS/Windows or stops |
| R12 independent validator | all above | F-06 has no Rust-reference dependency, uses the exact or binary32-projected relation at every floating golden point, compares structure/tokens exactly, and rejects deliberately broken variants that cross the relation boundary |
| Deferred engine comparison | profile loader, not a `ModelSpec` field | F-10 accepts only reviewed policy, measures self-noise first, and never converts unresolved near ties into token accusations |

## Evidence basis

The equations and naming were cross-checked against primary architecture papers and pinned upstream
implementations. These sources are evidence for this decision, not mutable substitutes for it:

- [LLaMA architecture, arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
- [Llama 2, arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- [RoFormer / rotary position embedding, arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- [RMSNorm, arXiv:1910.07467](https://arxiv.org/abs/1910.07467)
- [GLU variants / SwiGLU, arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- [Grouped-query attention, arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- [Meta Llama 3 at `a0940f9`](https://github.com/meta-llama/llama3/commit/a0940f9cf7065d45bb6675660f80d305c041a754)
- [Transformers at `4517f14`](https://github.com/huggingface/transformers/commit/4517f141cca1825aad8354a9ef154bfe9c81bd32)
- [Candle at `31f35b1`](https://github.com/huggingface/candle/commit/31f35b147389700ed2a178ee66a91c3cc25cc80d)
- [llama.cpp at `99f3dc3`](https://github.com/ggml-org/llama.cpp/commit/99f3dc32296f825fec94f202da1e9fede1e78cf9)

The line-level implementation cross-checks are the pinned
[Meta block/cache/RoPE code](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L35-L248),
[Transformers RMSNorm/RoPE/GQA code](https://github.com/huggingface/transformers/blob/4517f141cca1825aad8354a9ef154bfe9c81bd32/src/transformers/models/llama/modeling_llama.py#L53-L332),
[Candle Llama implementation](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-transformers/src/models/llama.rs#L262-L531),
[Candle half-split primitive](https://github.com/huggingface/candle/blob/31f35b147389700ed2a178ee66a91c3cc25cc80d/candle-nn/src/rotary_emb.rs#L555-L598), and
[llama.cpp Llama RoPE selection](https://github.com/ggml-org/llama.cpp/blob/99f3dc32296f825fec94f202da1e9fede1e78cf9/src/llama-model.cpp#L2436-L2474), and
[llama.cpp adjacent/half-split kernels](https://github.com/ggml-org/llama.cpp/blob/99f3dc32296f825fec94f202da1e9fede1e78cf9/ggml/src/ggml-cpu/ops.cpp#L5866-L6008).
The papers establish the operator families, but do not settle serialized half-split versus adjacent
coordinates, finite evaluation order, cache byte identity, or greedy tie behavior; those are the
explicit v0 decisions in this record.

If an upstream implementation differs, the adapter reports or maps that difference explicitly. It
does not alter this profile.

## Decision maintenance

Revisit trigger: None for the published v0 semantics. New evidence that requires different
mathematics creates a successor profile rather than editing v0.

Migration boundary: A successor uses a new `spec/VERSION`, profile artifact, evaluator identity,
and corresponding fixture/run evidence. Existing v0 fixtures, goldens, and identities remain
interpretable only under this record.

Owner: InferSpec architect

Date: 2026-07-13
