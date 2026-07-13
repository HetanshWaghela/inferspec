//! Validated v0 dense GQA model and scenario schemas.

use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

const MODEL_SCHEMA: &str = "inferspec.model";
const SCENARIO_SCHEMA: &str = "inferspec.scenario";
const SCHEMA_VERSION: u32 = 0;
const TENSORS_PER_LAYER: u32 = 9;

/// Stable classification for a schema validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ValidationCode {
    /// A required count is zero.
    Zero,
    /// A required sequence is empty.
    Empty,
    /// One dimension does not divide another exactly.
    NotDivisible,
    /// A paired-coordinate dimension is odd.
    NotEven,
    /// A value is outside its semantic range.
    OutOfRange,
    /// A floating-point value is NaN or infinite.
    NonFinite,
    /// Derived shape or parameter arithmetic overflowed.
    Overflow,
    /// A token ID is not in the model vocabulary.
    TokenOutOfVocabulary,
    /// A scenario exceeds the model context window.
    ContextExceeded,
}

/// One deterministic schema validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    path: String,
    code: ValidationCode,
    message: String,
}

impl ValidationError {
    fn new(path: impl Into<String>, code: ValidationCode, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            code,
            message: message.into(),
        }
    }

    /// Returns the stable field path.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the stable failure classification.
    #[must_use]
    pub const fn code(&self) -> ValidationCode {
        self.code
    }

    /// Returns the human-readable detail.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// A sorted, nonempty collection of validation failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationErrors(Vec<ValidationError>);

impl ValidationErrors {
    fn from_vec(mut errors: Vec<ValidationError>) -> Result<(), Self> {
        if errors.is_empty() {
            return Ok(());
        }
        errors.sort_by(|left, right| {
            (&left.path, left.code, &left.message).cmp(&(&right.path, right.code, &right.message))
        });
        Err(Self(errors))
    }

    /// Returns the collected failures in deterministic order.
    #[must_use]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &ValidationError> {
        self.0.iter()
    }

    /// Reports whether a field has a particular failure classification.
    #[must_use]
    pub fn contains(&self, path: &str, code: ValidationCode) -> bool {
        self.0
            .iter()
            .any(|error| error.path == path && error.code == code)
    }
}

impl fmt::Display for ValidationErrors {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, error) in self.0.iter().enumerate() {
            if index != 0 {
                formatter.write_str("; ")?;
            }
            write!(
                formatter,
                "{} ({:?}): {}",
                error.path, error.code, error.message
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for ValidationErrors {}

/// Unvalidated input for the fixed v0 dense Llama-like architecture.
///
/// This DTO exists only as constructor input. Executable code accepts
/// [`ModelSpec`], whose fields are private and validated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenseLlamaGqaV0Input {
    /// Vocabulary size.
    pub vocab_size: u32,
    /// Maximum number of evaluated input positions and semantic cache slots.
    pub context_length: u32,
    /// Decoder block count.
    pub layer_count: u32,
    /// Residual width.
    pub hidden_size: u32,
    /// Query attention head count.
    pub query_head_count: u32,
    /// Key/value attention head count.
    pub kv_head_count: u32,
    /// Gated MLP intermediate width.
    pub intermediate_size: u32,
    /// `RMSNorm` epsilon.
    pub rms_norm_epsilon: f64,
    /// `RoPE` base frequency.
    pub rope_theta: f64,
    /// Whether token embeddings and the language-model head share weights.
    pub tied_embeddings: bool,
}

/// A validated v0 dense GQA/RMSNorm/RoPE/gated-MLP model.
///
/// Fields are intentionally private, so callers cannot bypass validation with
/// a struct literal or mutation.
///
/// ```compile_fail
/// use inferspec_schema::ModelSpec;
///
/// // Private fields prevent direct construction of an unchecked model.
/// let unchecked = ModelSpec {};
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    body: DenseLlamaGqaV0Input,
    parameter_count: u64,
}

impl ModelSpec {
    /// Validates and constructs the v0 architecture.
    ///
    /// # Errors
    ///
    /// Returns every independently detectable structural error in stable order.
    pub fn dense_llama_gqa_v0(input: DenseLlamaGqaV0Input) -> Result<Self, ValidationErrors> {
        let mut errors = Vec::new();
        validate_nonzero(&input, &mut errors);
        validate_attention(&input, &mut errors);
        validate_positive_float("rms_norm_epsilon", input.rms_norm_epsilon, &mut errors);
        validate_positive_float("rope_theta", input.rope_theta, &mut errors);

        ValidationErrors::from_vec(errors)?;
        let parameter_count = parameter_count(&input).ok_or_else(|| {
            ValidationErrors(vec![ValidationError::new(
                "parameter_count",
                ValidationCode::Overflow,
                "derived parameter count exceeds u64",
            )])
        })?;
        Ok(Self {
            body: input,
            parameter_count,
        })
    }

    /// Returns the vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> u32 {
        self.body.vocab_size
    }

    /// Returns the maximum context length.
    #[must_use]
    pub const fn context_length(&self) -> u32 {
        self.body.context_length
    }

    /// Returns the decoder block count.
    #[must_use]
    pub const fn layer_count(&self) -> u32 {
        self.body.layer_count
    }

    /// Returns the residual width.
    #[must_use]
    pub const fn hidden_size(&self) -> u32 {
        self.body.hidden_size
    }

    /// Returns the query-head count.
    #[must_use]
    pub const fn query_head_count(&self) -> u32 {
        self.body.query_head_count
    }

    /// Returns the key/value-head count.
    #[must_use]
    pub const fn kv_head_count(&self) -> u32 {
        self.body.kv_head_count
    }

    /// Returns the MLP intermediate width.
    #[must_use]
    pub const fn intermediate_size(&self) -> u32 {
        self.body.intermediate_size
    }

    /// Returns the `RMSNorm` epsilon.
    #[must_use]
    pub const fn rms_norm_epsilon(&self) -> f64 {
        self.body.rms_norm_epsilon
    }

    /// Returns the `RoPE` base frequency.
    #[must_use]
    pub const fn rope_theta(&self) -> f64 {
        self.body.rope_theta
    }

    /// Returns whether embeddings and output weights are tied.
    #[must_use]
    pub const fn tied_embeddings(&self) -> bool {
        self.body.tied_embeddings
    }

    /// Returns the derived attention head width.
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.body.hidden_size / self.body.query_head_count
    }

    /// Returns how many query heads share each key/value head.
    #[must_use]
    pub const fn query_heads_per_kv_head(&self) -> u32 {
        self.body.query_head_count / self.body.kv_head_count
    }

    /// Returns the checked total number of scalar source-weight elements.
    #[must_use]
    pub const fn parameter_count(&self) -> u64 {
        self.parameter_count
    }

    /// Enumerates the complete v0 source-weight tensor contract without allocating
    /// in proportion to untrusted layer counts.
    #[must_use]
    pub fn expected_tensors(&self) -> impl ExactSizeIterator<Item = TensorSpec> + '_ {
        ExpectedTensors::new(self)
    }
}

impl From<&ModelSpec> for DenseLlamaGqaV0Input {
    fn from(model: &ModelSpec) -> Self {
        model.body.clone()
    }
}

#[derive(Serialize)]
#[serde(deny_unknown_fields)]
struct ModelWire<'a> {
    schema: &'static str,
    version: u32,
    architecture: &'static str,
    body: &'a DenseLlamaGqaV0Input,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnedModelWire {
    schema: String,
    version: u32,
    architecture: String,
    body: DenseLlamaGqaV0Input,
}

impl Serialize for ModelSpec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        ModelWire {
            schema: MODEL_SCHEMA,
            version: SCHEMA_VERSION,
            architecture: "dense_llama_gqa",
            body: &self.body,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ModelSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = OwnedModelWire::deserialize(deserializer)?;
        if wire.schema != MODEL_SCHEMA {
            return Err(serde::de::Error::custom("unsupported model schema"));
        }
        if wire.version != SCHEMA_VERSION {
            return Err(serde::de::Error::custom("unsupported model schema version"));
        }
        if wire.architecture != "dense_llama_gqa" {
            return Err(serde::de::Error::custom("unsupported model architecture"));
        }
        Self::dense_llama_gqa_v0(wire.body).map_err(serde::de::Error::custom)
    }
}

/// One expected source-weight tensor and its row-major logical shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    name: String,
    shape: Vec<u32>,
}

impl TensorSpec {
    fn new(name: impl Into<String>, shape: impl Into<Vec<u32>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
        }
    }

    /// Returns the canonical tensor name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the row-major logical shape.
    #[must_use]
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }
}

struct ExpectedTensors<'a> {
    model: &'a ModelSpec,
    index: u64,
    length: u64,
}

impl<'a> ExpectedTensors<'a> {
    fn new(model: &'a ModelSpec) -> Self {
        let trailing = if model.tied_embeddings() { 2_u64 } else { 3 };
        Self {
            model,
            index: 0,
            length: u64::from(model.layer_count()) * u64::from(TENSORS_PER_LAYER) + trailing,
        }
    }
}

impl Iterator for ExpectedTensors<'_> {
    type Item = TensorSpec;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.length {
            return None;
        }
        let item = tensor_at(self.model, self.index);
        self.index += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = usize::try_from(self.length - self.index).expect("64-bit target");
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for ExpectedTensors<'_> {}

fn tensor_at(model: &ModelSpec, index: u64) -> TensorSpec {
    let hidden = model.hidden_size();
    let kv_width = model.kv_head_count() * model.head_dim();
    if index == 0 {
        return TensorSpec::new(
            "model.embed_tokens.weight",
            vec![model.vocab_size(), hidden],
        );
    }
    let block_end = 1 + u64::from(model.layer_count()) * u64::from(TENSORS_PER_LAYER);
    if index < block_end {
        let offset = index - 1;
        let layer = offset / u64::from(TENSORS_PER_LAYER);
        let slot = offset % u64::from(TENSORS_PER_LAYER);
        let prefix = format!("model.layers.{layer}");
        return match slot {
            0 => TensorSpec::new(format!("{prefix}.input_layernorm.weight"), vec![hidden]),
            1 => TensorSpec::new(
                format!("{prefix}.self_attn.q_proj.weight"),
                vec![hidden, hidden],
            ),
            2 => TensorSpec::new(
                format!("{prefix}.self_attn.k_proj.weight"),
                vec![kv_width, hidden],
            ),
            3 => TensorSpec::new(
                format!("{prefix}.self_attn.v_proj.weight"),
                vec![kv_width, hidden],
            ),
            4 => TensorSpec::new(
                format!("{prefix}.self_attn.o_proj.weight"),
                vec![hidden, hidden],
            ),
            5 => TensorSpec::new(
                format!("{prefix}.post_attention_layernorm.weight"),
                vec![hidden],
            ),
            6 => TensorSpec::new(
                format!("{prefix}.mlp.gate_proj.weight"),
                vec![model.intermediate_size(), hidden],
            ),
            7 => TensorSpec::new(
                format!("{prefix}.mlp.up_proj.weight"),
                vec![model.intermediate_size(), hidden],
            ),
            8 => TensorSpec::new(
                format!("{prefix}.mlp.down_proj.weight"),
                vec![hidden, model.intermediate_size()],
            ),
            _ => unreachable!("slot is modulo the tensor count"),
        };
    }
    if index == block_end {
        TensorSpec::new("model.norm.weight", vec![hidden])
    } else {
        TensorSpec::new("lm_head.weight", vec![model.vocab_size(), hidden])
    }
}

/// Supported v0 scenario kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioKind {
    /// Evaluate all prompt positions without generating a new token.
    Prefill,
    /// Greedily generate an exact number of continuation tokens.
    Decode,
}

/// A structurally valid prefill or greedy decode scenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioSpec {
    kind: ScenarioKind,
    tokens: Vec<u32>,
    max_new_tokens: Option<NonZeroU32>,
}

impl ScenarioSpec {
    /// Constructs a nonempty prefill scenario.
    ///
    /// # Errors
    ///
    /// Returns an error when `tokens` is empty.
    pub fn prefill(tokens: Vec<u32>) -> Result<Self, ValidationErrors> {
        validate_nonempty_tokens(&tokens)?;
        Ok(Self {
            kind: ScenarioKind::Prefill,
            tokens,
            max_new_tokens: None,
        })
    }

    /// Constructs a nonempty greedy decode scenario with an exact step count.
    ///
    /// # Errors
    ///
    /// Returns an error when `prompt` is empty.
    pub fn decode(prompt: Vec<u32>, max_new_tokens: NonZeroU32) -> Result<Self, ValidationErrors> {
        validate_nonempty_tokens(&prompt)?;
        Ok(Self {
            kind: ScenarioKind::Decode,
            tokens: prompt,
            max_new_tokens: Some(max_new_tokens),
        })
    }

    /// Returns the scenario kind.
    #[must_use]
    pub const fn kind(&self) -> ScenarioKind {
        self.kind
    }

    /// Returns the prompt token IDs.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Returns the exact decode step count, if this is a decode scenario.
    #[must_use]
    pub const fn max_new_tokens(&self) -> Option<NonZeroU32> {
        self.max_new_tokens
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenarioWire {
    schema: String,
    version: u32,
    kind: String,
    #[serde(
        default,
        deserialize_with = "deserialize_present_optional_vec",
        skip_serializing_if = "Option::is_none"
    )]
    tokens: Option<Vec<u32>>,
    #[serde(
        default,
        deserialize_with = "deserialize_present_optional_vec",
        skip_serializing_if = "Option::is_none"
    )]
    prompt: Option<Vec<u32>>,
    #[serde(
        default,
        deserialize_with = "deserialize_present_optional_u32",
        skip_serializing_if = "Option::is_none"
    )]
    max_new_tokens: Option<u32>,
}

fn deserialize_present_optional_vec<'de, D>(deserializer: D) -> Result<Option<Vec<u32>>, D::Error>
where
    D: Deserializer<'de>,
{
    Vec::<u32>::deserialize(deserializer).map(Some)
}

fn deserialize_present_optional_u32<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    u32::deserialize(deserializer).map(Some)
}

impl Serialize for ScenarioSpec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let (tokens, prompt, max_new_tokens) = match self.kind {
            ScenarioKind::Prefill => (Some(self.tokens.clone()), None, None),
            ScenarioKind::Decode => (
                None,
                Some(self.tokens.clone()),
                self.max_new_tokens.map(NonZeroU32::get),
            ),
        };
        ScenarioWire {
            schema: SCENARIO_SCHEMA.to_owned(),
            version: SCHEMA_VERSION,
            kind: match self.kind {
                ScenarioKind::Prefill => "prefill",
                ScenarioKind::Decode => "decode",
            }
            .to_owned(),
            tokens,
            prompt,
            max_new_tokens,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ScenarioSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ScenarioWire::deserialize(deserializer)?;
        if wire.schema != SCENARIO_SCHEMA || wire.version != SCHEMA_VERSION {
            return Err(serde::de::Error::custom(
                "unsupported scenario schema or version",
            ));
        }
        match wire.kind.as_str() {
            "prefill" if wire.prompt.is_none() && wire.max_new_tokens.is_none() => Self::prefill(
                wire.tokens
                    .ok_or_else(|| serde::de::Error::custom("missing prefill tokens"))?,
            )
            .map_err(serde::de::Error::custom),
            "decode" if wire.tokens.is_none() => {
                let prompt = wire
                    .prompt
                    .ok_or_else(|| serde::de::Error::custom("missing decode prompt"))?;
                let steps = wire
                    .max_new_tokens
                    .and_then(NonZeroU32::new)
                    .ok_or_else(|| serde::de::Error::custom("invalid decode step count"))?;
                Self::decode(prompt, steps).map_err(serde::de::Error::custom)
            }
            "prefill" | "decode" => Err(serde::de::Error::custom(
                "scenario contains fields for another kind",
            )),
            _ => Err(serde::de::Error::custom("unsupported scenario kind")),
        }
    }
}

/// A model-bound scenario that is safe to execute.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseSpec {
    model: ModelSpec,
    scenario: ScenarioSpec,
}

impl CaseSpec {
    /// Binds a scenario to a model and validates cross-object invariants.
    ///
    /// # Errors
    ///
    /// Returns all out-of-vocabulary tokens and context-window violations.
    pub fn new(model: ModelSpec, scenario: ScenarioSpec) -> Result<Self, ValidationErrors> {
        let mut errors = Vec::new();
        for (index, token) in scenario.tokens.iter().copied().enumerate() {
            if token >= model.vocab_size() {
                errors.push(ValidationError::new(
                    format!("tokens[{index}]"),
                    ValidationCode::TokenOutOfVocabulary,
                    format!("token {token} is outside vocabulary {}", model.vocab_size()),
                ));
            }
        }
        let prompt_length = u32::try_from(scenario.tokens.len()).ok();
        match prompt_length {
            None => errors.push(ValidationError::new(
                "tokens",
                ValidationCode::Overflow,
                "prompt length exceeds u32",
            )),
            Some(length) => match scenario.kind {
                ScenarioKind::Prefill if length > model.context_length() => {
                    errors.push(ValidationError::new(
                        "tokens",
                        ValidationCode::ContextExceeded,
                        "prefill exceeds model context length",
                    ));
                }
                ScenarioKind::Decode => {
                    if scenario.max_new_tokens.is_none_or(|steps| {
                        let additional_consumed_positions = steps.get() - 1;
                        length
                            .checked_add(additional_consumed_positions)
                            .is_none_or(|required| required > model.context_length())
                    }) {
                        errors.push(ValidationError::new(
                            "max_new_tokens",
                            ValidationCode::ContextExceeded,
                            "evaluated prompt and continuation inputs exceed model context length",
                        ));
                    }
                }
                ScenarioKind::Prefill => {}
            },
        }
        ValidationErrors::from_vec(errors)?;
        Ok(Self { model, scenario })
    }

    /// Returns the validated model.
    #[must_use]
    pub const fn model(&self) -> &ModelSpec {
        &self.model
    }

    /// Returns the validated scenario.
    #[must_use]
    pub const fn scenario(&self) -> &ScenarioSpec {
        &self.scenario
    }
}

fn validate_nonzero(input: &DenseLlamaGqaV0Input, errors: &mut Vec<ValidationError>) {
    for (path, value) in [
        ("vocab_size", input.vocab_size),
        ("context_length", input.context_length),
        ("layer_count", input.layer_count),
        ("hidden_size", input.hidden_size),
        ("query_head_count", input.query_head_count),
        ("kv_head_count", input.kv_head_count),
        ("intermediate_size", input.intermediate_size),
    ] {
        if value == 0 {
            errors.push(ValidationError::new(
                path,
                ValidationCode::Zero,
                "value must be nonzero",
            ));
        }
    }
}

fn validate_attention(input: &DenseLlamaGqaV0Input, errors: &mut Vec<ValidationError>) {
    if input.query_head_count != 0 {
        if !input.hidden_size.is_multiple_of(input.query_head_count) {
            errors.push(ValidationError::new(
                "hidden_size",
                ValidationCode::NotDivisible,
                "hidden size must divide evenly into query heads",
            ));
        } else if !(input.hidden_size / input.query_head_count).is_multiple_of(2) {
            errors.push(ValidationError::new(
                "head_dim",
                ValidationCode::NotEven,
                "full-head RoPE requires an even head dimension",
            ));
        }
    }
    if input.kv_head_count != 0 {
        if input.kv_head_count > input.query_head_count {
            errors.push(ValidationError::new(
                "kv_head_count",
                ValidationCode::OutOfRange,
                "key/value heads cannot exceed query heads",
            ));
        } else if !input.query_head_count.is_multiple_of(input.kv_head_count) {
            errors.push(ValidationError::new(
                "query_head_count",
                ValidationCode::NotDivisible,
                "query heads must divide evenly into key/value groups",
            ));
        }
    }
}

fn validate_positive_float(path: &str, value: f64, errors: &mut Vec<ValidationError>) {
    if !value.is_finite() {
        errors.push(ValidationError::new(
            path,
            ValidationCode::NonFinite,
            "value must be finite",
        ));
    } else if value <= 0.0 {
        errors.push(ValidationError::new(
            path,
            ValidationCode::OutOfRange,
            "value must be strictly positive",
        ));
    }
}

fn validate_nonempty_tokens(tokens: &[u32]) -> Result<(), ValidationErrors> {
    let errors = if tokens.is_empty() {
        vec![ValidationError::new(
            "tokens",
            ValidationCode::Empty,
            "token sequence must not be empty",
        )]
    } else {
        Vec::new()
    };
    ValidationErrors::from_vec(errors)
}

fn parameter_count(input: &DenseLlamaGqaV0Input) -> Option<u64> {
    let vocab = u64::from(input.vocab_size);
    let hidden = u64::from(input.hidden_size);
    let layers = u64::from(input.layer_count);
    let intermediate = u64::from(input.intermediate_size);
    let kv_width = u64::from(input.kv_head_count)
        .checked_mul(hidden.checked_div(u64::from(input.query_head_count))?)?;

    let embeddings = vocab.checked_mul(hidden)?;
    let attention = hidden
        .checked_mul(hidden)?
        .checked_mul(2)?
        .checked_add(hidden.checked_mul(kv_width)?.checked_mul(2)?)?;
    let mlp = hidden.checked_mul(intermediate)?.checked_mul(3)?;
    let norms = hidden.checked_mul(2)?;
    let blocks = attention
        .checked_add(mlp)?
        .checked_add(norms)?
        .checked_mul(layers)?;
    let output = if input.tied_embeddings { 0 } else { embeddings };
    embeddings
        .checked_add(blocks)?
        .checked_add(hidden)?
        .checked_add(output)
}
