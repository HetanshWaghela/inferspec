# F-09 canonical observation ABI

- **Status:** Accepted for the F-09 normalization proof
- **Profile:** immutable `spec/VERSION` v0
- **Normative source:** `decisions/v0-mathematical-profile.md`, especially R7-R10
- **Wire boundary:** adapter protocol v1; frozen protocol v0 remains archived
- **Scope:** v0 dense/CPU/f32 predicates with exact declared observation/state coverage

## Coordinate and shape decision

InferSpec v0 has one sequence, so every canonical observation has `sequence_id = 0`.
An event at absolute evaluated position `p` has the half-open singleton position range
`[p, p + 1)`. The position dimension is represented by that range and is not repeated in
`canonical_shape`.

Logical point names use exact ASCII grammar. Global points are `embedding_out`,
`final_norm_out`, `logits`, and `filtered_logits`. A block point is exactly
`block[L].suffix`, where `L` is the canonical unsigned decimal layer index: `0` is valid,
leading zeroes, signs, whitespace, Unicode numerals, overflow, and `L >= layer_count` are
invalid. Suffixes are the names frozen by R9. The protocol's family classifier is not the
normalizer's grammar parser because it intentionally performs only coarse classification.

Per-position row-major shapes are exact:

| Family | Shape |
|---|---|
| embedding, attention norm/output/residual, FFN norm/output/residual, final norm | `[H]` |
| query | `[Hq, D]` |
| key, value | `[Hkv, D]` |
| attention scores, probabilities at `p` | `[Hq, p + 1]` |
| MLP gate, up, product | `[I]` |
| logits, filtered logits | `[V]` |

Canonical order is sequence, position, then the mathematical execution order: embedding,
numeric layer order with each R9 intermediate in execution order, final norm, logits, and
filtered logits. Adapter event sequence, blob paths, and event arrival order do not affect the
normalized identity. Equality of canonical observations is exact bitwise f64 equality, so signed
zero remains distinguishable.

## Completion semantics

Let `E` be terminal `committed_positions`. Prefill requires `E` returned token IDs. Decode
requires `E + 1`: the final emission remains pending and is not evaluated or cached, exactly as
R7-R9 specify. All observation positions are less than `E`; the prompt prefix is exact; every
returned token is in the model vocabulary. `Normalizer` accepts a `CaseSpec`, not independent
model and scenario values, so these cross-object invariants cannot be bypassed at its public
boundary.

Protocol v1 pairs each claimed family with `AllEvaluatedPositions` or
`FinalEvaluatedPosition`. The normalizer requires exactly the declared coordinates and rejects
missing, duplicate, or extra coordinates. The reference declares all 18 families at all
evaluated positions. Every v0 predicate must declare final logits, with either coverage, because
R9 makes final evaluated logits the stock minimum. Other hidden families and filtered logits are
optional. Their absence is the explicit public `Unavailable` state, not a fabricated hook.

Semantic KV state is a separate sorted typed constraint set. When
`SemanticKvDigestV0` is advertised, terminal `state_digest` must be present; when it is not
advertised, the field must be absent and normalization exposes `StateDigestAvailability::Unavailable`.
The reference advertises and returns the unchanged R9 digest. The end-to-end partial adapter proof
declares final-position-only logits, no hidden hooks, and no state hook; it normalizes one final
logit coordinate and both unavailable states exactly.

Protocol v1 encodes unavailable state by omitting `state_digest`; explicit JSON `null` is invalid.
Every valid v0 capability predicate is constructible only when it declares final logits. Strict
deserialization enforces the same invariant.

## Verification and privacy boundary

F-08 has already captured blobs inside its private run area, but F-09 independently rechecks each
reference's dtype, canonical row-major layout, file storage kind, length, and BLAKE3 digest. It
rejects unreferenced captured blobs, wrong shapes, missing or duplicate coordinates, extra points,
and non-finite f64 values. Decoding preserves every finite IEEE-754 bit pattern, including signed
zero and subnormals. There are no numerical tolerances.

Inventory completeness is proved without materializing the declared Cartesian coordinate set.
The normalizer computes its checked cardinality, compares the actual count, rejects duplicates,
then validates each actual coordinate against coverage, committed positions, and layer bounds.
Huge valid layer counts therefore return a typed error for tiny hostile inventories without
allocation proportional to the declaration.

Normalizer setup binds a verified `FixtureBundle` to a cross-validated `CaseSpec` by comparing the
bundle's exact canonical model and scenario bytes. F-08 separately verifies the private copied
bundle and records its `FixtureId` in `RunSuccess`; normalization requires that identity to be
present and equal. Caller-supplied fixture IDs are not accepted, and fixture paths remain absent
from normalized results and identities.

`NormalizedRun` and all coordinate types have private fields. Normalized observation coverage and
execution containment use normalize-owned enums; no protocol or runner type crosses the normalized
result ABI. `Normalizer::normalize` intentionally accepts the F-08 `RunSuccess` at the single
ingress boundary. The actual Job Object, cgroup v2, or process-group containment is preserved
explicitly. The transport event stream,
`BlobRef`, paths, and encoded bytes are not exposed. Oracles depend on `inferspec-normalize`, not
on the protocol or runner crates, and receive typed logical coordinates plus canonical scalar
values only.

## Run identity inputs

`ExecutionContextId` is a normalize-owned BLAKE3 identity using the exact derive-key domain
`inferspec execution context identity v1` over canonical JSON schema
`inferspec.execution-context` version 0. Its controlled fields are fixture ID; canonical scenario
digest; profile ID and version; adapter protocol version;
adapter and evaluator IDs; caller-supplied environment and dispatch digests; actual runner
containment; declared families with exact position coverage; and the semantic-state capability
set. It deliberately excludes committed count, returned tokens, state result, and observation
values. F-10 can therefore require equal context identities before measuring repeatability while
still allowing the samples' outputs to differ.

The v0 normalized `RunId` is canonical JSON containing `ExecutionContextId` plus committed count,
tokens, optional semantic state result, and sorted observations with coordinates, shapes, and
exact f64 bits encoded as fixed 16-character lowercase hexadecimal. Equal context with different
output bits preserves `ExecutionContextId` and changes `RunId`.

The environment and dispatch values are explicit aggregate digests because F-09 cannot derive
their later engine-specific component records. Their caller owns completeness: before F-10 treats
two contexts as comparable, those aggregates must cover every controlled engine, binary, build,
compiler, device, driver, thread, and relevant-environment input. F-09 fabricates none of those
fields. Paths, event sequence numbers, arrival order, committed count, tokens, state results, and
observation values are deliberately excluded from the context identity. A later separately
reviewed identity schema may expand the aggregates without changing v0 semantics silently.

Protocol v1 validates adapter and evaluator IDs as bounded portable ASCII identifiers before they
can enter normalization or RunId. Paths, whitespace, Unicode, and unstable free-form diagnostics
cannot masquerade as implementation identities.

## Decision maintenance

Revisit trigger: A successor mathematical profile requires new coordinates, a supported engine
cannot express the required stock final-logit observation, or an enabled comparison policy needs a
stronger cross-engine comparability identity.

Migration boundary: Preserve the v0 normalized ABI and identity domains. Add a versioned successor
normalizer or identity schema rather than reinterpreting existing `ExecutionContextId` or `RunId`
values.

Owner: InferSpec architect

Date: 2026-07-13
