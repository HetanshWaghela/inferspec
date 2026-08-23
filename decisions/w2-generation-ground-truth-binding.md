# W2 generation-instance and semantic ground-truth binding

- **Status:** ACCEPTED for the bounded v0 implementation
- **Date:** 2026-08-24
- **Scope:** generator-family identity correction, exact choice retention, and a separate canonical
  ground-truth artifact for implemented mathematical faults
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
- an eligible, equivalent, or non-triggered descriptive classification with a bounded reason.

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

For both, the earliest possible affected observation is the original-coordinate
`block[layer].q_post_rope`. “Possible” is load-bearing: symmetric Q weights, zero/invariant values,
or a transpose-difference nullspace may make an injected operation bit-equivalent. Such an instance
is classified and excluded rather than forced into a detection denominator.

## 4. Trust boundary and deliberate omissions

Parsing proves canonical encoding and schema invariants, not truth of the claims. Before a campaign
accepts an artifact, a higher layer must:

1. reopen the named base fixture;
2. compare the artifact's generator identity with verified fixture provenance and the reviewed
   profile;
3. regenerate the exact seed/RNG choice sequence and match its digest;
4. validate the fault against the bound model/scenario;
5. run clean and faulted mathematical references; and
6. derive, rather than trust, the classification and earliest actual differing observation.

Campaign/corpus identity, candidate results, policy thresholds, verdicts, and adapter visibility
remain absent. The artifact is not carried inside execution provenance and cannot make an
unavailable generated fixture admissible.

## 5. Attention-mask deferral

A truthful incremental attention-mask fault can suppress one otherwise eligible prior key before
softmax. Exact masking is mathematical ineligibility, conventionally represented by negative
infinity, while the current reference observation ABI requires every recorded score to be finite.
Using `-f64::MAX` would be an approximation and omitting the score would change shape semantics.

Attention-mask implementation is therefore deferred until a reviewed observation/profile decision
chooses a typed non-finite masked-score representation or a shape-preserving alternative. The
provisional generator label must not be promoted as a substitute.

## 6. Historical item-1 evidence

The 1,000/1,000 structural-validity campaign remains exact historical evidence at its recorded
implementation commit `8522f68`. Its bundles used the former provenance identity recipe, so a
future campaign at the corrected implementation will have different fixture and corpus identities.
The old corpus identity must not be described as reproducible from current HEAD, rewritten, or
silently compared with a new run. This correction changes no recorded attempted/valid/published
count and does not turn the generation-only fixtures into trusted replay inputs.
