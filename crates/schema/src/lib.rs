//! Versioned domain schemas and content identities for `InferSpec`.

pub mod canonical_json;
mod identity;
mod model;
mod spec_version;

pub use identity::{BlobDigest, FixtureId, IdParseError, ProfileId, RunId};
pub use model::{
    CaseSpec, DenseLlamaGqaV0Input, ModelSpec, ScenarioKind, ScenarioSpec, TensorSpec,
    ValidationCode, ValidationError, ValidationErrors,
};
pub use spec_version::SPEC_VERSION;
