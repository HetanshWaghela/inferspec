//! Deterministic validity-by-construction fixture generation for `InferSpec`.
//!
//! This crate implements the W2.4 capped v0 generator: a pinned `ChaCha8Rng`
//! seeded choice sequence that produces structurally valid dense Llama-like
//! GQA/RMSNorm/RoPE/gated-MLP models in fp32, greedy-decode scenarios, and
//! deterministic source weights.  It also exposes five stable labels for
//! provisional, deterministic source-weight perturbations.  These labels are
//! useful for fixture plumbing and reproducibility, but are not implementations
//! of runtime `RoPE`, masking, KV-cache, transposition, or omission faults.
//!
//! # Invariants
//!
//! - The RNG is exactly pinned to `rand_chacha::ChaCha8Rng`, seeded from a
//!   fixed `u64`.  `StdRng`, `SmallRng`, and `usize` sampling are never used.
//! - Every model is valid by construction: the generator only emits dimensions
//!   that satisfy `ModelSpec`'s validation (even head dimensions, GQA
//!   divisibility, positive floats, nonzero counts).
//! - The choice sequence is a flat `Vec<u64>` so a future reducer can shrink
//!   it without generating invalid states.
//! - No generated fixture, weight, or scenario is committed; the generator
//!   produces values that callers persist outside Git by content identity.

mod bundle;

use std::num::NonZeroU32;

pub use bundle::{MaterializeError, materialize};
use inferspec_schema::{CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioSpec, TensorSpec};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};

/// The exact RNG algorithm version recorded in provenance.
pub const RNG_ALGORITHM: &str = "rand_chacha::ChaCha8Rng";

/// The generator format version recorded in provenance.
pub const GENERATOR_VERSION: u32 = 0;

/// Errors returned when a caller supplies an incomplete or overlong choice
/// sequence to one of the custom-choice generation APIs.
///
/// These errors describe only the mechanics of consuming the supplied slice.
/// They do not make any provenance, admission, or fault-evidence claim about
/// the origin of the choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ChoiceReplayError {
    /// Generation requested a choice at `position`, but the supplied slice
    /// contained only `provided` choices.
    #[error("choice sequence underflow at position {position}: provided {provided} choices")]
    ChoiceUnderflow {
        /// Zero-based position of the first choice that was requested but not
        /// supplied.
        position: usize,
        /// Number of choices supplied by the caller.
        provided: usize,
    },
    /// Generation completed after consuming only `consumed` choices from the
    /// `provided` choices in the caller's slice.
    #[error("choice sequence has trailing choices: consumed {consumed}, provided {provided}")]
    TrailingChoices {
        /// Number of choices consumed by the generator.
        consumed: usize,
        /// Number of choices supplied by the caller.
        provided: usize,
    },
}

/// A flat, reducible sequence of fixed-width choices that drives all generation.
///
/// A sequence created with [`ChoiceSequence::from_seed`] records each `u64`
/// drawn from the pinned [`RNG_ALGORITHM`] stream. The custom-choice methods
/// on [`Generator`] use the same flat representation for caller-supplied
/// values, which need not be draws from that stream. In either case, the
/// sequence is deliberately flat (not a tree) so a future reducer can shrink
/// individual choices without restructuring. The generator never samples
/// `usize`.
///
/// The live seeded RNG is stored internally so each draw is O(1). The full
/// consumed choice history is retained for reproducibility and future
/// reduction. A sequence's `seed` is its origin-seed label: for seeded
/// generation it initializes the RNG, while custom-choice generation may
/// retain the same label for values supplied by a reducer. It is not, by
/// itself, proof of provenance or admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceSequence {
    /// The origin seed associated with this sequence.
    seed: u64,
    /// The live pinned RNG, advanced in place on each seeded draw.
    rng: ChaCha8Rng,
    /// Every consumed choice, in order, for reduction and reproducibility.
    choices: Vec<u64>,
}

impl ChoiceSequence {
    /// Creates a choice sequence from a fixed seed.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        Self {
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            choices: Vec::new(),
        }
    }

    /// Returns the origin-seed label.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the consumed choices so far.
    #[must_use]
    pub fn choices(&self) -> &[u64] {
        &self.choices
    }
}

/// A borrowed cursor over caller-supplied choices.
///
/// The input remains borrowed for the duration of generation; only consumed
/// values are copied into the returned fixture's retained sequence. This is
/// important for rejecting overlong reducer candidates without retaining or
/// copying their unused tail.
#[derive(Debug)]
struct SuppliedChoiceSequence<'a> {
    values: &'a [u64],
    cursor: usize,
    choices: Vec<u64>,
    failure: Option<ChoiceReplayError>,
}

impl<'a> SuppliedChoiceSequence<'a> {
    fn new(values: &'a [u64]) -> Self {
        Self {
            values,
            cursor: 0,
            choices: Vec::new(),
            failure: None,
        }
    }
}

/// Common choice consumption used by seeded and supplied generation.
trait ChoiceInput {
    /// Draws one fixed-width choice, recording it when available.
    fn draw(&mut self) -> u64;

    /// Finishes generation and returns the consumed choices after enforcing
    /// the input's exact-consumption contract.
    fn finish(self) -> Result<Vec<u64>, ChoiceReplayError>
    where
        Self: Sized;

    /// Draws and maps a choice into `[0, bound)` using rejection-free modulo.
    /// The caller guarantees that `bound` is nonzero.
    fn draw_in(&mut self, bound: u64) -> u64 {
        self.draw() % bound
    }
}

impl ChoiceInput for ChoiceSequence {
    fn draw(&mut self) -> u64 {
        let value = self.rng.next_u64();
        self.choices.push(value);
        value
    }

    fn finish(self) -> Result<Vec<u64>, ChoiceReplayError> {
        Ok(self.choices)
    }
}

impl ChoiceInput for SuppliedChoiceSequence<'_> {
    fn draw(&mut self) -> u64 {
        let position = self.cursor;
        let Some(value) = self.values.get(position).copied() else {
            if self.failure.is_none() {
                self.failure = Some(ChoiceReplayError::ChoiceUnderflow {
                    position,
                    provided: self.values.len(),
                });
            }
            return 0;
        };
        self.cursor += 1;
        self.choices.push(value);
        value
    }

    fn finish(self) -> Result<Vec<u64>, ChoiceReplayError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        if self.cursor != self.values.len() {
            return Err(ChoiceReplayError::TrailingChoices {
                consumed: self.cursor,
                provided: self.values.len(),
            });
        }
        Ok(self.choices)
    }
}

/// Stable labels for provisional deterministic source-weight perturbations.
///
/// Each perturbation has a clean counterpart: the same model, scenario, and
/// base weight bytes generated from the same seed.  The current implementation
/// only changes bytes in one selected tensor; it does not alter runtime
/// execution semantics and must not be treated as Gate A item-5 evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FaultKind {
    /// A provisional sign inversion of every value in the selected tensor.
    RopePosition,
    /// A provisional zeroing of every value in the selected tensor.
    AttentionMask,
    /// A provisional deterministic reversal of values in the selected tensor.
    WeightTransposition,
    /// A provisional cyclic shift of values in the selected tensor.
    KvPositionAdvance,
    /// A provisional negative-zero fill of the selected tensor.
    TensorOmission,
}

impl FaultKind {
    /// Returns the five provisional perturbation labels in canonical order.
    #[must_use]
    pub const fn all() -> [FaultKind; 5] {
        [
            FaultKind::RopePosition,
            FaultKind::AttentionMask,
            FaultKind::WeightTransposition,
            FaultKind::KvPositionAdvance,
            FaultKind::TensorOmission,
        ]
    }

    /// Returns the stable canonical string for this provisional label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            FaultKind::RopePosition => "rope_position",
            FaultKind::AttentionMask => "attention_mask",
            FaultKind::WeightTransposition => "weight_transposition",
            FaultKind::KvPositionAdvance => "kv_position_advance",
            FaultKind::TensorOmission => "tensor_omission",
        }
    }
}

/// A generated model with its source weights and optional perturbation label.
#[derive(Debug, Clone)]
pub struct GeneratedFixture {
    seed: u64,
    model: ModelSpec,
    scenario: ScenarioSpec,
    weights: Vec<u8>,
    fault: Option<FaultKind>,
    fault_tensor_index: Option<u64>,
    choice_sequence: Vec<u64>,
}

impl GeneratedFixture {
    /// Returns the exact seed that produced this fixture.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the validated model specification.
    #[must_use]
    pub const fn model(&self) -> &ModelSpec {
        &self.model
    }

    /// Returns the validated scenario specification.
    #[must_use]
    pub fn scenario(&self) -> &ScenarioSpec {
        &self.scenario
    }

    /// Returns the raw little-endian f32 source-weight bytes.
    #[must_use]
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }

    /// Returns the applied provisional source-weight perturbation label, if any.
    #[must_use]
    pub const fn fault(&self) -> Option<FaultKind> {
        self.fault
    }

    /// Returns the index of the tensor targeted by the perturbation, if applicable.
    #[must_use]
    pub const fn fault_tensor_index(&self) -> Option<u64> {
        self.fault_tensor_index
    }

    /// Returns the number of choices consumed during generation.
    #[must_use]
    pub const fn choice_count(&self) -> usize {
        self.choice_sequence.len()
    }

    /// Returns the exact ordered fixed-width choices consumed during generation.
    ///
    /// This sequence is descriptive replay/reduction input. Its values do not
    /// establish a fault verdict or candidate-runtime behavior.
    #[must_use]
    pub fn choice_sequence(&self) -> &[u64] {
        &self.choice_sequence
    }

    /// Returns the validated model-scenario binding.
    ///
    /// # Errors
    ///
    /// Returns validation errors if cross-object invariants are violated.
    /// For a validly generated fixture this never fails.
    pub fn case_spec(&self) -> Result<CaseSpec, inferspec_schema::ValidationErrors> {
        CaseSpec::new(self.model.clone(), self.scenario.clone())
    }
}

/// Constrained dimension bounds for the v0 generator.
///
/// These bounds keep generated models small enough for fast local execution
/// while exercising the structural variation needed by the campaign.
struct DimensionBounds {
    /// Candidate hidden sizes, all even and divisible by common head counts.
    hidden_sizes: &'static [u32],
    /// Candidate query-head counts.
    query_heads: &'static [u32],
    /// Candidate KV-head counts (all divide some query-head count).
    kv_heads: &'static [u32],
    /// Candidate layer counts.
    layer_counts: &'static [u32],
    /// Candidate vocabulary sizes.
    vocab_sizes: &'static [u32],
    /// Candidate context lengths.
    context_lengths: &'static [u32],
    /// Candidate intermediate sizes (all divisible by hidden for gating).
    intermediate_sizes: &'static [u32],
    /// Candidate prompt lengths (as fraction of context, numerator).
    prompt_fractions: &'static [u32],
    /// Candidate decode step counts.
    decode_steps: &'static [u32],
}

impl DimensionBounds {
    const V0: Self = Self {
        // All even, all divisible by 2, 4, 8, 16 head counts.
        hidden_sizes: &[16, 24, 32, 48, 64],
        // All divide at least one hidden size above.
        query_heads: &[2, 4, 8],
        // Proper divisors of query heads (GQA groups).
        kv_heads: &[1, 2, 4],
        layer_counts: &[1, 2, 3],
        vocab_sizes: &[32, 64, 128],
        context_lengths: &[16, 32, 48, 64],
        // Multiples of hidden for gated MLP.
        intermediate_sizes: &[32, 48, 64, 96, 128],
        prompt_fractions: &[2, 3, 4],
        decode_steps: &[1, 2, 4, 8],
    };
}

/// The v0 validity-by-construction generator.
pub struct Generator {
    bounds: &'static DimensionBounds,
}

impl Generator {
    /// Creates a generator with the default v0 dimension bounds.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bounds: &DimensionBounds::V0,
        }
    }

    /// Generates one clean (unfaulted) fixture from a seed.
    ///
    /// The generation is deterministic: the same seed always produces the same
    /// model, weights, and scenario.
    ///
    /// # Panics
    ///
    /// This panics only if the pinned seeded generator violates its internal
    /// exact-consumption invariant, which cannot occur for the supported v0
    /// bounds.
    #[must_use]
    pub fn generate(&self, seed: u64) -> GeneratedFixture {
        self.generate_from_sequence(seed, ChoiceSequence::from_seed(seed), None)
            .expect("seeded choice sequence cannot underflow or leave trailing choices")
    }

    /// Generates one clean fixture from an explicitly supplied choice
    /// sequence.
    ///
    /// `origin_seed` is retained as the fixture's origin seed, but the values
    /// in `choices` are consumed directly and need not be the
    /// [`RNG_ALGORITHM`] stream for that seed. This API is generation and
    /// reduction plumbing only; a successful result does not establish
    /// provenance, admission, or fault evidence. Every supplied choice must
    /// be consumed exactly once. In particular, changing an early dimension
    /// choice can change the number of later scenario or weight choices, so a
    /// reducer must explicitly trim or extend its candidate sequence.
    ///
    /// # Errors
    ///
    /// Returns [`ChoiceReplayError::ChoiceUnderflow`] when generation needs a
    /// value that is not present, or [`ChoiceReplayError::TrailingChoices`]
    /// when values remain after generation completes.
    pub fn generate_from_choices(
        &self,
        origin_seed: u64,
        choices: &[u64],
    ) -> Result<GeneratedFixture, ChoiceReplayError> {
        self.generate_from_sequence(origin_seed, SuppliedChoiceSequence::new(choices), None)
    }

    /// Generates one provisionally perturbed fixture from a seed.
    ///
    /// The perturbed fixture shares the same model and scenario as the clean
    /// fixture generated from the same seed.  Its base weights are generated
    /// on the identical RNG stream; one target-selection draw is then consumed
    /// and the selected tensor receives the named source-weight perturbation.
    /// The result is plumbing for reproducible pairs, not a semantic runtime
    /// fault and not Gate A item-5 evidence.
    ///
    /// # Panics
    ///
    /// This panics only if the pinned seeded generator violates its internal
    /// exact-consumption invariant, which cannot occur for the supported v0
    /// bounds.
    #[must_use]
    pub fn generate_faulted(&self, seed: u64, fault: FaultKind) -> GeneratedFixture {
        self.generate_from_sequence(seed, ChoiceSequence::from_seed(seed), Some(fault))
            .expect("seeded choice sequence cannot underflow or leave trailing choices")
    }

    /// Generates one provisionally perturbed fixture from an explicitly
    /// supplied choice sequence.
    ///
    /// `origin_seed` is retained as the fixture's origin seed, but the values
    /// in `choices` are consumed directly and need not be the
    /// [`RNG_ALGORITHM`] stream for that seed. This API is generation and
    /// reduction plumbing only; a successful result does not establish
    /// provenance, admission, or semantic fault evidence. Every supplied
    /// choice, including the final target-selection choice, must be consumed
    /// exactly once. Changing an early dimension or scenario choice can
    /// change the sequence length, so a reducer must explicitly trim or extend
    /// its candidate before retrying.
    ///
    /// # Errors
    ///
    /// Returns [`ChoiceReplayError::ChoiceUnderflow`] when generation needs a
    /// value that is not present, or [`ChoiceReplayError::TrailingChoices`]
    /// when values remain after generation completes.
    pub fn generate_faulted_from_choices(
        &self,
        origin_seed: u64,
        fault: FaultKind,
        choices: &[u64],
    ) -> Result<GeneratedFixture, ChoiceReplayError> {
        self.generate_from_sequence(
            origin_seed,
            SuppliedChoiceSequence::new(choices),
            Some(fault),
        )
    }

    /// Runs the common generation implementation for seeded and supplied
    /// choices. The seeded public methods unwrap only because that source is
    /// infinite and cannot produce a replay-consumption error.
    fn generate_from_sequence<C: ChoiceInput>(
        &self,
        seed: u64,
        mut choices: C,
        fault: Option<FaultKind>,
    ) -> Result<GeneratedFixture, ChoiceReplayError> {
        let model = self.generate_model(&mut choices);
        let scenario = self.generate_scenario(&mut choices, &model);
        let (weights, fault_tensor_index) = if let Some(fault) = fault {
            let mut values = Self::generate_weight_values(&model, &mut choices);
            // Keep target selection after all base-weight draws. This
            // guarantees that clean and faulted generation share exactly the
            // same model, scenario, and unperturbed weight stream.
            let fault_tensor_index = Self::select_fault_tensor(&mut choices, &model);
            apply_provisional_weight_perturbation(&model, &mut values, fault, fault_tensor_index);
            (Self::serialize_weights(&values), Some(fault_tensor_index))
        } else {
            (Self::generate_weights(&model, &mut choices), None)
        };
        let choice_sequence = choices.finish()?;
        Ok(GeneratedFixture {
            seed,
            model,
            scenario,
            weights,
            fault,
            fault_tensor_index,
            choice_sequence,
        })
    }

    /// Generates a valid model by constructing dimensions that satisfy all
    /// `ModelSpec` validation rules.
    fn generate_model<C: ChoiceInput>(&self, choices: &mut C) -> ModelSpec {
        let hidden = Self::pick(choices, self.bounds.hidden_sizes);
        let query_heads = Self::pick_divisor(choices, hidden, self.bounds.query_heads);
        let head_dim = hidden / query_heads;
        // Ensure even head dimension for RoPE.
        let (query_heads, head_dim) = if head_dim.is_multiple_of(2) {
            (query_heads, head_dim)
        } else {
            (query_heads * 2, head_dim * 2)
        };
        let hidden = query_heads * head_dim;
        let kv_heads = Self::pick_divisor(choices, query_heads, self.bounds.kv_heads);
        let layers = Self::pick(choices, self.bounds.layer_counts);
        let vocab = Self::pick(choices, self.bounds.vocab_sizes);
        let context = Self::pick(choices, self.bounds.context_lengths);
        let intermediate = Self::pick_multiple(choices, hidden, self.bounds.intermediate_sizes);
        let tied = choices.draw().is_multiple_of(2);

        let input = DenseLlamaGqaV0Input {
            vocab_size: vocab,
            context_length: context,
            layer_count: layers,
            hidden_size: hidden,
            query_head_count: query_heads,
            kv_head_count: kv_heads,
            intermediate_size: intermediate,
            // f32-exact RMSNorm epsilon. The stock Candle adapter requires
            // `rms_norm_epsilon` and `rope_theta` to satisfy exact `f64 -> f32
            // -> f64` round-trip equality (Candle narrows both to f32 in its CPU
            // kernels; a non-exact value would be silently rounded, corrupting
            // cross-engine comparison). See decisions/candle-stock-spike.md
            // §"Both `rope_theta` and `rms_norm_epsilon` must satisfy exact
            // `f64 -> f32 -> f64` round-trip equality." `2f64.powi(-10)` =
            // 0.0009765625 is a canonical finite binary64 value (per
            // decisions/v0-mathematical-profile.md R10) that is also exactly
            // representable in binary32, so both the f64 reference evaluator
            // and the f32 Candle engine accept it without narrowing.
            rms_norm_epsilon: 2f64.powi(-10),
            rope_theta: 10_000.0,
            tied_embeddings: tied,
        };
        ModelSpec::dense_llama_gqa_v0(input)
            .expect("generator dimensions are valid by construction")
    }

    /// Generates a valid scenario that fits within the model's context window.
    fn generate_scenario<C: ChoiceInput>(
        &self,
        choices: &mut C,
        model: &ModelSpec,
    ) -> ScenarioSpec {
        let max_context = model.context_length();
        let is_decode = choices.draw().is_multiple_of(2);
        if is_decode {
            let fraction = Self::pick(choices, self.bounds.prompt_fractions);
            let max_prompt = max_context / fraction;
            let prompt_len = u32::try_from(choices.draw_in(u64::from(max_prompt).max(1)))
                .unwrap_or(1)
                .max(1);
            let prompt_len = prompt_len.min(max_prompt);
            let prompt = Self::generate_tokens(choices, prompt_len, model.vocab_size());
            let max_steps = Self::pick(choices, self.bounds.decode_steps);
            let max_steps = max_steps.min(max_context - prompt_len + 1).max(1);
            let max_steps = NonZeroU32::new(max_steps).expect("max_steps is at least 1");
            ScenarioSpec::decode(prompt, max_steps)
                .expect("decode scenario is valid by construction")
        } else {
            let fraction = Self::pick(choices, self.bounds.prompt_fractions);
            let max_tokens = max_context / fraction;
            let token_count = u32::try_from(choices.draw_in(u64::from(max_tokens).max(1)))
                .unwrap_or(1)
                .max(1);
            let token_count = token_count.min(max_context);
            let tokens = Self::generate_tokens(choices, token_count, model.vocab_size());
            ScenarioSpec::prefill(tokens).expect("prefill scenario is valid by construction")
        }
    }

    /// Generates deterministic little-endian f32 source weights for the model.
    ///
    /// Weights are drawn from a small, finite, reproducible set so that the
    /// reference forward pass produces deterministic, finite logits.
    fn generate_weights<C: ChoiceInput>(model: &ModelSpec, choices: &mut C) -> Vec<u8> {
        let values = Self::generate_weight_values(model, choices);
        Self::serialize_weights(&values)
    }

    /// Generates the finite f32 values that make up the source weights.
    fn generate_weight_values<C: ChoiceInput>(model: &ModelSpec, choices: &mut C) -> Vec<f32> {
        let param_count = model.parameter_count();
        let element_count = usize::try_from(param_count).expect("parameter count fits usize");
        let mut values: Vec<f32> = Vec::with_capacity(element_count);

        // Use a small set of fixed reproducible values.
        let palette: [f32; 8] = [0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.01, -0.01];

        for _ in 0..element_count {
            let choice = choices.draw();
            let value = palette[usize::try_from(choice % 8).expect("fits usize")];
            values.push(value);
        }

        values
    }

    /// Serializes f32 values as little-endian bytes.
    fn serialize_weights(values: &[f32]) -> Vec<u8> {
        // Serialize as little-endian f32 bytes.
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        bytes
    }

    /// Selects which tensor index a provisional perturbation targets.
    fn select_fault_tensor<C: ChoiceInput>(choices: &mut C, model: &ModelSpec) -> u64 {
        let total_tensors = model.expected_tensors().count() as u64;
        choices.draw_in(total_tensors)
    }

    /// Generates a nonempty token sequence within the vocabulary.
    fn generate_tokens<C: ChoiceInput>(choices: &mut C, count: u32, vocab_size: u32) -> Vec<u32> {
        let count = count.max(1);
        (0..count)
            .map(|_| u32::try_from(choices.draw_in(u64::from(vocab_size))).expect("vocab fits u32"))
            .collect()
    }

    /// Picks one value from a closed slice using a fixed-width draw.
    fn pick<C: ChoiceInput>(choices: &mut C, options: &[u32]) -> u32 {
        let idx = choices.draw_in(options.len() as u64);
        options[usize::try_from(idx).expect("index fits usize")]
    }

    /// Picks a value from `options` that divides `target` evenly.
    fn pick_divisor<C: ChoiceInput>(choices: &mut C, target: u32, options: &[u32]) -> u32 {
        let divisors: Vec<u32> = options
            .iter()
            .copied()
            .filter(|v| *v != 0 && target.is_multiple_of(*v))
            .collect();
        if divisors.is_empty() {
            // Fallback: use 1, which divides everything.
            return 1;
        }
        let idx = choices.draw_in(divisors.len() as u64);
        divisors[usize::try_from(idx).expect("index fits usize")]
    }

    /// Picks a value from `options` that is a multiple of `target`.
    fn pick_multiple<C: ChoiceInput>(choices: &mut C, target: u32, options: &[u32]) -> u32 {
        let multiples: Vec<u32> = options
            .iter()
            .copied()
            .filter(|v| *v != 0 && v.is_multiple_of(target))
            .collect();
        if multiples.is_empty() {
            // Fallback: return target itself.
            return target;
        }
        let idx = choices.draw_in(multiples.len() as u64);
        multiples[usize::try_from(idx).expect("index fits usize")]
    }
}

impl Default for Generator {
    fn default() -> Self {
        Self::new()
    }
}

/// Applies a provisional source-weight perturbation to one tensor.
///
/// These operations intentionally operate only on the serialized source
/// values.  They are deterministic and finite, but do not model the runtime
/// semantics suggested by their public labels.
fn apply_provisional_weight_perturbation(
    model: &ModelSpec,
    values: &mut [f32],
    fault: FaultKind,
    tensor_index: u64,
) {
    let tensors: Vec<TensorSpec> = model.expected_tensors().collect();
    let Ok(index) = usize::try_from(tensor_index) else {
        return;
    };
    let Some(spec) = tensors.get(index) else {
        return;
    };
    let spec = spec.clone();

    // Find the byte offset and element count of the target tensor.
    let mut offset = 0_usize;
    for (i, ts) in model.expected_tensors().enumerate() {
        if i as u64 == tensor_index {
            break;
        }
        let elements: usize = ts
            .shape()
            .iter()
            .map(|d| usize::try_from(*d).unwrap_or(0))
            .product();
        offset += elements;
    }
    let element_count: usize = spec
        .shape()
        .iter()
        .map(|d| usize::try_from(*d).unwrap_or(0))
        .product();

    if offset + element_count > values.len() {
        return;
    }

    let slice = &mut values[offset..offset + element_count];
    let original = slice.to_vec();

    match fault {
        FaultKind::RopePosition => {
            // Provisional source perturbation: negate the target tensor.
            for value in slice.iter_mut() {
                *value = -*value;
            }
        }
        FaultKind::AttentionMask => {
            // Provisional source perturbation: fill the target tensor with
            // positive-zero bits.
            for value in slice.iter_mut() {
                *value = 0.0;
            }
        }
        FaultKind::TensorOmission => {
            // Provisional source perturbation: fill the target tensor with
            // negative-zero bits.  This remains distinct from the mask label
            // in content identity while making no semantic omission claim.
            for value in slice.iter_mut() {
                *value = -0.0;
            }
        }
        FaultKind::WeightTransposition => {
            // Provisional source perturbation: reverse each row of a 2D tensor,
            // or the complete flat tensor for another rank.  This is not a
            // shape-changing matrix transpose.
            if spec.shape().len() == 2 {
                let rows = usize::try_from(spec.shape()[0]).unwrap_or(1);
                let cols = usize::try_from(spec.shape()[1]).unwrap_or(1);
                for r in 0..rows {
                    let row_start = r * cols;
                    slice[row_start..row_start + cols].reverse();
                }
            } else {
                slice.reverse();
            }
        }
        FaultKind::KvPositionAdvance => {
            // Provisional source perturbation: rotate the target tensor by one
            // element.  This does not alter any runtime KV-cache position.
            slice.rotate_right(1);
        }
    }

    // The generated palette is nonzero, but keep the perturbation contract
    // explicit even if the palette or selection policy changes later: every
    // valid target must differ from its clean counterpart.
    if slice == original.as_slice()
        && let Some(first) = slice.first_mut()
    {
        *first = -*first;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferspec_schema::ScenarioKind;

    fn tensor_byte_range(model: &ModelSpec, tensor_index: u64) -> std::ops::Range<usize> {
        let mut element_offset = 0_usize;
        for (index, tensor) in model.expected_tensors().enumerate() {
            let element_count: usize = tensor
                .shape()
                .iter()
                .map(|dimension| usize::try_from(*dimension).expect("dimension fits usize"))
                .product();
            if u64::try_from(index).expect("tensor index fits u64") == tensor_index {
                return element_offset * 4..(element_offset + element_count) * 4;
            }
            element_offset += element_count;
        }
        panic!("tensor index {tensor_index} is out of range");
    }

    fn replay_target_and_choice_count(generator: &Generator, seed: u64) -> (u64, usize) {
        let mut choices = ChoiceSequence::from_seed(seed);
        let model = generator.generate_model(&mut choices);
        let _scenario = generator.generate_scenario(&mut choices, &model);
        let _values = Generator::generate_weight_values(&model, &mut choices);
        let target = Generator::select_fault_tensor(&mut choices, &model);
        (target, choices.choices().len())
    }

    #[test]
    fn same_seed_produces_same_clean_fixture() {
        let generator = Generator::new();
        let a = generator.generate(42);
        let b = generator.generate(42);
        assert_eq!(a.model(), b.model());
        assert_eq!(a.scenario(), b.scenario());
        assert_eq!(a.weights(), b.weights());
        assert_eq!(a.choice_sequence(), b.choice_sequence());
    }

    #[test]
    fn different_seeds_produce_different_models() {
        let generator = Generator::new();
        let a = generator.generate(1);
        let b = generator.generate(2);
        // Not guaranteed to differ on every field, but the weights should differ.
        assert_ne!(a.weights(), b.weights());
    }

    #[test]
    fn generated_models_are_valid_by_construction() {
        let generator = Generator::new();
        for seed in 0..100 {
            let fixture = generator.generate(seed);
            // The model must already be valid (construction would panic otherwise).
            assert_eq!(
                fixture.model().parameter_count(),
                ModelSpec::dense_llama_gqa_v0(DenseLlamaGqaV0Input::from(fixture.model()))
                    .expect("re-validation succeeds")
                    .parameter_count()
            );
            // The scenario must fit the model's context window.
            let case = fixture
                .case_spec()
                .expect("generated fixture produces a valid case spec");
            assert!(matches!(
                case.scenario().kind(),
                ScenarioKind::Prefill | ScenarioKind::Decode
            ));
        }
    }

    #[test]
    fn perturbed_fixture_pairs_preserve_base_bytes_outside_target() {
        let generator = Generator::new();
        for seed in 0..16 {
            let clean = generator.generate(seed);
            let (expected_target, expected_choice_count) =
                replay_target_and_choice_count(&generator, seed);
            assert_eq!(expected_choice_count, clean.choice_count() + 1);

            for fault in FaultKind::all() {
                let faulted = generator.generate_faulted(seed, fault);
                assert_eq!(clean.model(), faulted.model());
                assert_eq!(clean.scenario(), faulted.scenario());
                assert_eq!(faulted.fault(), Some(fault));
                assert_eq!(faulted.fault_tensor_index(), Some(expected_target));
                assert_eq!(faulted.choice_count(), expected_choice_count);
                assert_eq!(
                    clean.choice_sequence(),
                    &faulted.choice_sequence()[..faulted.choice_count() - 1],
                    "seed {seed} label {fault:?} changed the base choice sequence"
                );

                let target = tensor_byte_range(clean.model(), expected_target);
                assert_eq!(
                    &clean.weights()[..target.start],
                    &faulted.weights()[..target.start],
                    "seed {seed} label {fault:?} changed bytes before target tensor"
                );
                assert_eq!(
                    &clean.weights()[target.end..],
                    &faulted.weights()[target.end..],
                    "seed {seed} label {fault:?} changed bytes after target tensor"
                );
                assert_ne!(
                    &clean.weights()[target.clone()],
                    &faulted.weights()[target],
                    "seed {seed} label {fault:?} did not change target tensor bytes"
                );
            }
        }
    }

    #[test]
    fn same_seed_and_label_produces_same_perturbed_fixture() {
        let generator = Generator::new();
        for fault in FaultKind::all() {
            let a = generator.generate_faulted(7, fault);
            let b = generator.generate_faulted(7, fault);
            assert_eq!(a.weights(), b.weights());
            assert_eq!(a.fault_tensor_index(), b.fault_tensor_index());
            assert_eq!(a.choice_count(), b.choice_count());
        }
    }

    #[test]
    fn provisional_labels_with_distinct_transforms_do_not_collapse_identity_bytes() {
        let generator = Generator::new();
        let mask = generator.generate_faulted(7, FaultKind::AttentionMask);
        let omission = generator.generate_faulted(7, FaultKind::TensorOmission);
        assert_ne!(mask.weights(), omission.weights());
    }

    #[test]
    fn weight_byte_length_matches_parameter_count() {
        let generator = Generator::new();
        let fixture = generator.generate(0);
        let expected = usize::try_from(fixture.model().parameter_count())
            .expect("parameter count fits usize")
            * 4;
        assert_eq!(fixture.weights().len(), expected);
    }

    #[test]
    fn choice_sequence_is_recorded_and_reproducible() {
        let generator = Generator::new();
        let fixture = generator.generate(123);
        assert!(fixture.choice_count() > 0);
        // Regenerating from the same seed must produce the same choices.
        let again = generator.generate(123);
        assert_eq!(fixture.choice_sequence(), again.choice_sequence());
    }

    fn assert_same_fixture(expected: &GeneratedFixture, actual: &GeneratedFixture) {
        assert_eq!(expected.seed(), actual.seed());
        assert_eq!(expected.model(), actual.model());
        assert_eq!(expected.scenario(), actual.scenario());
        assert_eq!(expected.weights(), actual.weights());
        assert_eq!(expected.fault(), actual.fault());
        assert_eq!(expected.fault_tensor_index(), actual.fault_tensor_index());
        assert_eq!(expected.choice_sequence(), actual.choice_sequence());
    }

    #[test]
    fn supplied_clean_choices_replay_byte_identically_and_are_retained() {
        let generator = Generator::new();
        for seed in [0, 7, 42, 123, u64::MAX] {
            let original = generator.generate(seed);
            let replayed = generator
                .generate_from_choices(seed, original.choice_sequence())
                .expect("recorded clean choices replay exactly");
            assert_same_fixture(&original, &replayed);
        }
    }

    #[test]
    fn supplied_faulted_choices_replay_byte_identically_for_every_label() {
        let generator = Generator::new();
        for fault in FaultKind::all() {
            for seed in [0, 42] {
                let original = generator.generate_faulted(seed, fault);
                let replayed = generator
                    .generate_faulted_from_choices(seed, fault, original.choice_sequence())
                    .expect("recorded faulted choices replay exactly");
                assert_same_fixture(&original, &replayed);
            }
        }
    }

    #[test]
    fn supplied_choice_consumption_rejects_underflow_and_trailing_values() {
        let generator = Generator::new();
        let original = generator.generate(42);
        let choices = original.choice_sequence();

        let underflow = generator
            .generate_from_choices(42, &choices[..choices.len() - 1])
            .expect_err("truncated sequence must underflow");
        assert_eq!(
            underflow,
            ChoiceReplayError::ChoiceUnderflow {
                position: choices.len() - 1,
                provided: choices.len() - 1,
            }
        );

        let mut trailing_choices = choices.to_vec();
        trailing_choices.push(0);
        let trailing = generator
            .generate_from_choices(42, &trailing_choices)
            .expect_err("appended sequence value must be rejected");
        assert_eq!(
            trailing,
            ChoiceReplayError::TrailingChoices {
                consumed: choices.len(),
                provided: trailing_choices.len(),
            }
        );
    }

    #[test]
    fn supplied_faulted_choices_reject_truncation_at_final_target_draw() {
        let generator = Generator::new();
        let original = generator.generate_faulted(42, FaultKind::RopePosition);
        let choices = original.choice_sequence();
        let error = generator
            .generate_faulted_from_choices(
                42,
                FaultKind::RopePosition,
                &choices[..choices.len() - 1],
            )
            .expect_err("removing the target-selection choice must underflow");
        assert_eq!(
            error,
            ChoiceReplayError::ChoiceUnderflow {
                position: choices.len() - 1,
                provided: choices.len() - 1,
            }
        );
    }

    #[test]
    fn supplied_cursor_borrows_grossly_overlong_tail_without_retaining_it() {
        let values = vec![0_u64; 1_000_000];
        let supplied = SuppliedChoiceSequence::new(&values);
        assert_eq!(supplied.values.as_ptr(), values.as_ptr());
        assert_eq!(supplied.values.len(), values.len());
        assert_eq!(supplied.choices.capacity(), 0);
    }

    #[test]
    fn fixed_width_choice_mutations_are_valid_or_typed_replay_errors() {
        let generator = Generator::new();
        let original = generator.generate(42);
        let choices = original.choice_sequence();

        // These positions cover an early dimension, the scenario branch, a
        // scenario token, and a weight value. The first two may alter the
        // number of later choices, which is why exact-consumption errors are a
        // valid outcome for a reducer candidate.
        let positions = [0, 8, 11, choices.len() - 1];
        for position in positions {
            let mut mutated = choices.to_vec();
            mutated[position] ^= u64::MAX;
            match generator.generate_from_choices(42, &mutated) {
                Ok(fixture) => {
                    fixture
                        .case_spec()
                        .expect("successful custom choices remain schema-valid");
                    assert_eq!(fixture.choice_sequence(), mutated.as_slice());
                }
                Err(error) => assert!(matches!(
                    error,
                    ChoiceReplayError::ChoiceUnderflow { .. }
                        | ChoiceReplayError::TrailingChoices { .. }
                )),
            }
        }
    }

    #[test]
    fn all_generated_weights_are_finite() {
        let generator = Generator::new();
        for seed in 0..50 {
            let fixture = generator.generate(seed);
            for chunk in fixture.weights().chunks_exact(4) {
                let bits = u32::from_le_bytes(chunk.try_into().unwrap());
                let value = f32::from_bits(bits);
                assert!(value.is_finite(), "non-finite weight at seed {seed}");
            }
        }
    }
}
