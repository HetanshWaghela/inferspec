//! Versioned domain schemas and content identities for `InferSpec`.

pub mod canonical_json;
mod identity;

pub use identity::{BlobDigest, FixtureId, IdParseError, ProfileId, RunId};
