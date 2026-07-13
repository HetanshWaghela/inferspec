//! Pinned llama.cpp b9986 proof adapter.

mod gguf;

pub use gguf::{DerivedArtifactEvidence, GgufError, derive_artifact_evidence};
