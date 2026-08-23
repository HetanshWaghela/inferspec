# W2 fault pairing and semantic reference ground truth

- **Status:** ACCEPTED and implemented for the bounded scope below
- **Date:** 2026-08-24
- **Authority:** delegated autonomous engineering authority for this session
- **Scope:** generator pairing honesty plus mathematical reference-level `RoPE` position and Q
  weight-transposition faults
- **Gate effect:** none; Gate A items 5 and 6 remain open

## 1. Finding

The five public `FaultKind` names in `crates/gen` did not implement the runtime semantics named by
those labels. They selected a source tensor and mutated its weight bytes. In addition, target
selection consumed an RNG draw before weight generation, so a clean and nominally faulted fixture
from the same seed did not share the same base weight stream.

Neither behavior is valid ground truth for a named execution fault. No existing Gate A evidence
depends on these paths: the item-1 campaign generated clean fixtures only, and items 5 and 6 are
open.

## 2. Accepted pairing correction

The existing names remain temporarily available for API compatibility, but are documented as
provisional source-weight perturbation labels. They are not fault-operator implementations and
must not appear in a detection-rate denominator.

For a fixed generator version and seed:

1. clean and provisionally perturbed fixtures generate the identical model, scenario, and base
   weight byte stream;
2. the target-selection draw occurs only after every base-weight draw;
3. only the selected tensor's bytes may differ;
4. the additional target draw is recorded in the perturbed choice sequence; and
5. each label produces a deterministic, finite, content-distinct target transformation without
   claiming the runtime semantics suggested by its stable string.

This pairing contract is regression-tested across multiple seeds and every label.

## 3. Accepted semantic `RoPE` fault

The scalar reference evaluator now supports one opt-in mathematical fault plan:

```text
RopePositionFault(layer, position, nonzero signed offset)
```

The evaluator validates the layer, that the target position is actually evaluated, checked signed
position arithmetic, and the shifted position against the model context. At exactly the selected
layer and execution position, it supplies the shifted position to both query and key `RoPE`.
All observation coordinates and every other scalar operation remain unchanged.

Because the reference evaluator records query before key at each attention point, the earliest
observation that can expose this injection is:

```text
block[layer].q_post_rope at the original execution position
```

The accepted nondegenerate test fixture changes both query and key there and has no earlier
difference. A fixture whose values make the transform observationally invariant must instead be
classified as equivalent/non-triggered; the injection boundary alone does not manufacture a
detection denominator. Tests also establish bit-deterministic faulted replay, typed invalid-plan
failures, decode-position targeting, and unchanged clean-run behavior.

## 4. Accepted semantic weight-transposition fault

The second accepted semantic operator evaluates the selected square canonical Q projection as its
true row-major transpose, without mutating source weights. Its earliest possible affected boundary
is also `block[layer].q_post_rope`; symmetric weights or a transpose-difference nullspace are
explicit equivalent controls. Exact identity/location/control/visibility and exclusion semantics
for both implemented operators are defined separately in
`w2-generation-ground-truth-binding.md`.

## 5. Deliberate limits

These are mathematical reference ground truths only. They are not:

- a campaign or corpus identity;
- a candidate-runtime injection mechanism;
- stock/instrumented visibility evidence;
- a detection or localization campaign;
- a comparison-policy decision; or
- Gate A item-5 or item-6 evidence.

Attention-mask, KV-position-advance, and tensor-omission semantic faults remain unimplemented.
Attention masking is specifically blocked on a reviewed representation for mathematically masked
scores under the finite-observation ABI. W2.2 still owes the remaining semantic operators and
campaign/corpus binding.

## 6. Revisit trigger

Before either implemented fault enters a candidate campaign, cross-check its canonical artifact
against verified fixture provenance and a reproduced mathematical reference classification. Before
any remaining fault enters the schema, define an injection boundary with the exact named semantics
and predeclare the clean control plus earliest possible observation. Provisional generator labels
may then be replaced or migrated; they must never be silently reinterpreted as completed semantic
operators.
