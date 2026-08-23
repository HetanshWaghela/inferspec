# W2 generation-instance and semantic ground-truth binding

- **Status:** ACCEPTED for the bounded v0 implementation
- **Date:** 2026-08-24
- **Scope:** generator-family identity correction, exact choice retention, five semantic reference
  faults, replay-derived canonical ground truth, and aggregate campaign/corpus identity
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
`inferspec-ground-truth` integration layer establishes artifacts by:

1. reopening the named base fixture;
2. replaying the exact seed with the compiled generator, materializing and publishing it in bounded
   temporary storage, and requiring exact `FixtureId` equality;
3. comparing verified provenance with the source-controlled reviewed generator-family identity;
4. retaining the replayed complete choice sequence;
5. validating and running one clean mathematical reference plus each requested fault against that
   same run; and
6. deriving classification and the first differing observation from exact structure and IEEE-754
   bits rather than accepting either from the caller.

The single-fixture API and aggregate API share that trust boundary. A batch reuses one verified
replay and clean reference run without sharing mutable fault state.

## 5. Aggregate campaign and corpus binding

`inferspec.fault-ground-truth-campaign` v0 is a separate strict canonical manifest. For one to
1,000 checked consecutive seeds it binds:

- contiguous ordinals, each common choice-sequence digest and evaluated-position count, and the
  exact seed-to-`FixtureId` mapping;
- the common reviewed generator family and closed RNG identity;
- exactly five artifact references per fixture in a closed stable fault order;
- each exact artifact canonical digest, semantic fault, and complete descriptive classification;
- a corpus identity over ordered ordinal/seed/fixture triples; and
- a campaign identity over all manifest content other than the identity field itself.

The manifest enforces, rather than merely labels, the fixed target policy
`layer=0;position=min(1,evaluated_positions-1);offset=+1`. Position one exercises prior-key masking
when the scenario reaches it; a one-position scenario retains the position-zero equivalent control.
The binder verifies and materializes each fixture once, evaluates the clean reference once, then
evaluates all five independent faults. A maximum-size 1,000-entry request is therefore bounded but
may perform up to 6,000 scalar reference evaluations and persist the generated fixture corpus; it
is an explicit heavy campaign, not a default background action.

The CLI persists `manifest.canonical.json` plus all `5 × N` exact canonical artifacts in a new
external output tree before emitting the identical manifest bytes on stdout. Publication of that
tree is staged and renamed only after complete serialization. Fixture-store publication is
content-addressed and intentionally resumable: if a later entry fails, an already-verified prefix
may remain in the external fixture store, but no completed artifact tree or success output is
published. Output paths never enter either identity.

The read-only `inferspec verify-ground-truth --artifacts <PATH>` consumer checks that persisted
contract independently of generation. It requires exactly the manifest, the consecutive ordinal
directories, and the five closed fault filenames per ordinal; rejects symlinks and non-regular
entries; admits at most 16 MiB for the manifest and 64 KiB per artifact; parses every document as
strict canonical JSON; and invokes the manifest's detached binding verification before emitting
the exact manifest bytes. It performs no fixture-store access, generation, or replay.

The manifest stores artifact digests rather than treating copied summary fields as truth. Its
verification API requires every supplied artifact's exact digest, seed, fixture, generation/RNG,
common choice-sequence digest, fault, and classification to match before detached summary metadata
is trusted. Neither the detached-artifact verifier nor canonical parsing replays the fixture, so
only the integration binder establishes that `evaluated_positions` was derived from the named
scenario. Neither the manifest nor its identities establish candidate execution, adapter
visibility, detection, localization, comparison policy, a denominator rate, or a verdict. They do
not satisfy Gate A item 5 or 6 and cannot make unavailable execution provenance admissible.

The external store and artifact paths are trusted-workflow hygiene, not a same-UID or adversarial
filesystem isolation boundary. Preflight canonicalization prevents accidental writes into the
source workspace and ordinary store/output overlap. A hostile process able to replace ancestor
paths concurrently remains outside the accepted threat model, consistent with W1.1b/W1.2's
explicit filesystem-isolation limit.

## 6. Attention observation boundary

The historical independent validator defines its mask fault as self-only eligibility. The Rust
reference preserves `attention_scores` as the finite raw pre-mask dot products, then computes the
selected query's max, exponentials, denominator, probabilities, and value sum over only the current
key. Thus `attention_probabilities`, not raw scores, is the earliest possible difference. This is
exact exclusion without `-f64::MAX`, negative-infinity serialization, or a shape change. It is an
opt-in faulted path, not a redefinition of clean R5 attention.

## 7. Historical item-1 evidence

The 1,000/1,000 structural-validity campaign remains exact historical evidence at its recorded
implementation commit `8522f68`. Its bundles used the former provenance identity recipe, so a
future campaign at the corrected implementation will have different fixture and corpus identities.
The old corpus identity must not be described as reproducible from current HEAD, rewritten, or
silently compared with a new run. This correction changes no recorded attempted/valid/published
count and does not turn the generation-only fixtures into trusted replay inputs.
