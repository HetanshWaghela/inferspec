//! Pinned llama.cpp b9986 proof adapter.

mod gguf;
mod native_build;

pub use gguf::{DerivedArtifactEvidence, GgufError, derive_artifact_evidence};
pub use native_build::{NativeBuildEvidence, native_build_evidence};
