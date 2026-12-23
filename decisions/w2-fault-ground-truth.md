# W2 fault pairing and semantic reference ground truth

- **Status:** ACCEPTED and implemented for the bounded scope below
- **Date:** 2026-08-24
- **Authority:** delegated autonomous engineering authority for this session
- **Scope:** generator pairing honesty plus explicit mathematical reference semantics for all five
  historical validator fault classes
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

The scalar reference evaluator supports this opt-in mathematical fault plan:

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
difference. If query bits remain equal but key bits differ, the actual first difference is the
selected `k_post_rope`, not a fabricated query difference. Only a fully bit-equivalent reference
run is classified equivalent and excluded. Tests also establish bit-deterministic faulted replay,
typed invalid-plan failures, decode-position targeting, and unchanged clean-run behavior.

## 4. Accepted remaining semantic faults

The other four historical validator labels now have narrow names that state their actual operation:

1. **Q weight transposition** evaluates the selected square canonical Q projection as its true
   row-major transpose without mutating source weights. Its earliest possible boundary is
   `block[layer].q_post_rope`; symmetric weights and transpose-difference nullspaces are equivalent
   controls.
2. **KV-key position advance** rotates only the selected key with a checked offset position. Query
   position, V, the K/V pair's original append index, and cache shape stay clean. This is not a
   cache-slot move. Its earliest possible boundary is `block[layer].k_post_rope`.
3. **MLP output-contribution omission** still computes and observes `mlp_out`, but omits its
   addition to the post-attention residual at the selected point. This is not a missing tensor. Its
   earliest possible boundary is `block[layer].resid_out`; a zero MLP output is an equivalent
   control.
4. **Self-only attention mask** preserves the finite raw dot-product score observation, then makes
   every prior key mathematically ineligible for the selected query's max, exponential,
   denominator, and value aggregation. Prior probabilities become zero and self probability one.
   Its earliest possible boundary is `block[layer].attention_probabilities`; position zero is an
   equivalent empty-prior control.

The attention distinction is explicit: `attention_scores` is a raw pre-mask diagnostic boundary,
while `attention_probabilities` reflects the faulted eligibility set. No finite sentinel stands in
for negative infinity and no observation shape changes. Exact identity, location, control,
visibility, actual-first-difference, and exclusion semantics are defined separately in
`w2-generation-ground-truth-binding.md`.

## 5. Deliberate limits

These are mathematical reference ground truths only. They are not:

- a candidate-runtime injection mechanism;
- stock/instrumented visibility evidence;
- a detection or localization campaign;
- a comparison-policy decision; or
- Gate A item-5 or item-6 evidence.

All five mathematical reference operators are implemented and the separate aggregate manifest now
binds their exact artifact digests to an ordered seed/fixture corpus. Generic physical cache-slot
movement and physical tensor deletion are deliberately not aliases for the accepted key-position
and MLP contribution faults. They remain separate invalid-artifact/cache-model questions. Candidate
execution and detection/localization evidence remain W2.5 work, not a property of this manifest.

## 6. Revisit trigger

Before any implemented fault enters a candidate campaign, derive its canonical artifact from a
replayed, content-identical published bundle and clean/faulted mathematical reference traces. The
provisional generator labels may later be migrated to these operators, but must never be silently
reinterpreted as runtime semantics or used as detection evidence.
