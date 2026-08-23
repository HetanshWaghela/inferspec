# W2 generation-instance and semantic ground-truth binding

- **Status:** ACCEPTED for the bounded v0 implementation
- **Date:** 2026-08-24
- **Scope:** generator-family identity correction, exact choice retention, five semantic reference
  faults, and replay-derived canonical ground truth
- **Gate effect:** none; Gate A items 5 and 6 remain open

## 1. Identity defect and correction

`GenerationIdentity.identity` in execution provenance names the immutable reviewed generator
source/configuration identity. The WI-1 materializer instead filled it with a digest of one
instance's seed, choice count, RNG name, and generator version. That overloaded a family identity
with instance data and guaranteed a mismatch against the reviewed profile registry.

Admission remains unchanged and fail-closed. The materializer now obtains the exact
source-controlled generator identity from the selected reviewed profile and verifies that its
closed kind and version match the compiled generator before emitting provenance. A producer cannot
make a different identity admissible by changing a seed or choice count.

Seed and exact choices belong to a separate generation-instance binding. `GeneratedFixture` now
retains the complete ordered `u64` choice sequence rather than only its length. Clean and
provisionally perturbed generation expose the same base sequence, with the perturbed target draw as
one final recorded choice.

## 2. Separate canonical ground truth

The `inferspec.fault-ground-truth` v0 artifact is separate from the fixed six-file fixture bundle.
This avoids an identity cycle: the artifact can bind a base `FixtureId`, while the fixture does not
contain an artifact that names its own identity.

The artifact binds:

- the reviewed generator-family identity;
- the closed RNG identity `rand_chacha::ChaCha8Rng` from crate `0.9.0`;
- the full `u64` seed as a canonical decimal string;
- a sequence-content digest over the complete ordered fixed-width choices;
- the base fixture and exact same-fixture/no-fault clean control;
- one implemented semantic fault and its original execution coordinates;
- the earliest observation boundary that can be affected;
- mathematical-reference observation availability and explicitly unestablished stock/instrumented
  candidate visibility; and
- an eligible, equivalent, or non-triggered descriptive classification. Eligible instances carry
  their actual first bit-differing reference observation; exclusions carry a bounded reason.

The sequence digest covers the documented domain, checked `u64` length, and each choice encoded as
little-endian `u64`. It deliberately does not claim that a seed or RNG produced those bytes. The
containing canonical artifact binds the family, RNG, seed, and sequence digest together; a producer
must replay and cross-check those facts.

Full-range seeds and signed offsets are strings because strict canonical JSON rejects integers
outside the interoperable exact-integer range. Decimal encodings reject signs where inappropriate,
leading zeros, negative zero for accepted nonzero offsets, and out-of-range values.

## 3. Implemented semantic faults

The artifact covers only operations implemented as mathematical reference semantics:

1. **`rope_position(layer, position, offset)`** — supplies the checked shifted position to both
   query and key `RoPE` at the selected point.
2. **`weight_transposition(layer, position)`** — evaluates the selected square canonical Q
   projection as the true row-major transpose without changing source bytes.
3. **`kv_key_position_advance(layer, position, offset)`** — rotates only the selected key at the
   checked offset position while preserving Q, V, the original cache append index, and cache shape.
4. **`mlp_output_contribution_omission(layer, position)`** — computes and observes the selected MLP
   output but omits only its residual contribution.
5. **`attention_self_only_mask(layer, position)`** — retains finite raw attention scores, then
   excludes prior keys from the selected query's softmax and value aggregation.

The earliest possible boundaries are respectively query-post-`RoPE`, query-post-`RoPE`,
key-post-`RoPE`, block residual output, and attention probabilities. “Possible” is load-bearing:
an injected operation may be bit-equivalent. A `RoPE` query can also remain equal while its key is
the actual first difference. Eligible artifacts therefore record the actual first differing closed
coordinate, while fully equivalent instances are excluded rather than forced into a denominator.

## 4. Trust boundary and deliberate omissions

Parsing proves canonical encoding and schema invariants, not truth of the claims. The
`inferspec-ground-truth` integration layer establishes one artifact by:

1. reopening the named base fixture;
2. replaying the exact seed with the compiled generator, materializing and publishing it in bounded
   temporary storage, and requiring exact `FixtureId` equality;
3. comparing verified provenance with the source-controlled reviewed generator-family identity;
4. retaining the replayed complete choice sequence;
5. validating and running clean and faulted mathematical references; and
6. deriving classification and the first differing observation from exact structure and IEEE-754
   bits rather than accepting either from the caller.

Campaign/corpus identity, candidate results, policy thresholds, verdicts, and adapter visibility
remain absent. The artifact is not carried inside execution provenance and cannot make an
unavailable generated fixture admissible.

## 5. Attention observation boundary

The historical independent validator defines its mask fault as self-only eligibility. The Rust
reference preserves `attention_scores` as the finite raw pre-mask dot products, then computes the
selected query's max, exponentials, denominator, probabilities, and value sum over only the current
key. Thus `attention_probabilities`, not raw scores, is the earliest possible difference. This is
exact exclusion without `-f64::MAX`, negative-infinity serialization, or a shape change. It is an
opt-in faulted path, not a redefinition of clean R5 attention.

## 6. Historical item-1 evidence

The 1,000/1,000 structural-validity campaign remains exact historical evidence at its recorded
implementation commit `8522f68`. Its bundles used the former provenance identity recipe, so a
future campaign at the corrected implementation will have different fixture and corpus identities.
The old corpus identity must not be described as reproducible from current HEAD, rewritten, or
silently compared with a new run. This correction changes no recorded attempted/valid/published
count and does not turn the generation-only fixtures into trusted replay inputs.
