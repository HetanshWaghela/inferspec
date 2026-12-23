//! Reviewed-executable allowlist and trusted-replay execution entry (WP-06).
//!
//! The allowlist is sealed: it has exactly one constructor,
//! [`ReviewedAdapterAllowlist::reference_scalar_v0`], and one admission method,
//! [`ReviewedAdapterAllowlist::admit`]. [`execute_reviewed`] is the only way to
//! run a reviewed executable over a private fixture copy through the runner.

use std::ffi::OsStr;
use std::path::PathBuf;

use inferspec_fixture::FixtureBundle;
use inferspec_schema::ReviewedExecutableId;
use thiserror::Error;

use crate::{AdapterProgram, RunFailure, RunSuccess, Runner};

/// The closed, sealed reviewed-executable allowlist for trusted replay.
///
/// Construct through [`ReviewedAdapterAllowlist::reference_scalar_v0`]; no
/// other constructor exists. [`ReviewedAdapterAllowlist::admit`] is the only
/// way to resolve an executable against the allowlist, and it is sealed
/// against arbitrary extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReviewedAdapterAllowlist {
    reference_scalar_v0: Option<ReferenceScalarV0Entry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ReferenceScalarV0Entry {
    executable: PathBuf,
    arguments: Vec<std::ffi::OsString>,
}

/// The profile id string carried by the single reviewed entry.
const REFERENCE_SCALAR_V0: &str = "reference.scalar.v0";

impl ReviewedAdapterAllowlist {
    /// Builds the single reviewed entry for the `reference.scalar.v0` profile.
    ///
    /// # Errors
    ///
    /// Returns [`AllowlistMiss`] if `executable` cannot be assembled into a
    /// valid shell-free invocation (it must be absolute).
    pub fn reference_scalar_v0<I, S>(
        executable: PathBuf,
        arguments: I,
    ) -> Result<Self, AllowlistMiss>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let program = AdapterProgram::new(executable, arguments).map_err(|_| AllowlistMiss)?;
        Ok(Self {
            reference_scalar_v0: Some(ReferenceScalarV0Entry {
                executable: program_executable(&program),
                arguments: program_arguments(&program),
            }),
        })
    }

    /// Builds an empty allowlist that admits nothing.
    ///
    /// Used by tests and by replay paths that must report
    /// [`ReviewedExecutionFailure::NotReviewed`] for every executable.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            reference_scalar_v0: None,
        }
    }

    /// Admits `executable` against the allowlist, returning the shell-free
    /// invocation to run. Returns `None` if `executable` is not reviewed.
    #[must_use]
    pub fn admit(&self, executable: &ReviewedExecutableId) -> Option<AdapterProgram> {
        let entry = self.reference_scalar_v0.as_ref()?;
        if executable.profile_id().as_str() != REFERENCE_SCALAR_V0 {
            return None;
        }
        // The allowlist entry is assembled through `AdapterProgram::new` at
        // construction, so rebuilding it is infallible by construction; if it
        // ever fails, the executable is treated as not admitted.
        let Ok(program) = AdapterProgram::new(entry.executable.clone(), entry.arguments.iter())
        else {
            return None;
        };
        if program_executable(&program) != std::path::Path::new(executable.as_str()) {
            return None;
        }
        Some(program)
    }
}

/// The resolved executable is not on the reviewed-executable allowlist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("reviewed executable is not on the allowlist")]
pub struct AllowlistMiss;

/// Failure of [`execute_reviewed`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReviewedExecutionFailure {
    /// The executable is not admitted by the reviewed-executable allowlist.
    #[error("reviewed executable is not on the allowlist")]
    NotReviewed,
    /// The reviewed run failed with a stable runner failure.
    #[error("reviewed run failed: {0}")]
    Run(RunFailure),
}

/// Runs one reviewed executable from `allowlist` over a private copy of
/// `fixture` using `runner` and returns the captured run.
///
/// This is the trusted-replay entry point (WP-06): the executable must be on
/// the sealed reviewed-executable allowlist, and the run reuses the same
/// resource-bounded, hermetic execution path as [`Runner::execute`]. The
/// fixture is re-verified inside the private copy, so a fixture that no longer
/// matches its recorded identity is reported as
/// [`ReviewedExecutionFailure::Run`] with [`RunFailure::Fixture`] rather than
/// as an allowlist miss.
///
/// # Errors
///
/// Returns [`ReviewedExecutionFailure::NotReviewed`] if `executable` is not
/// admitted by `allowlist`, or [`ReviewedExecutionFailure::Run`] for every
/// stable runner failure.
pub fn execute_reviewed(
    runner: &Runner,
    allowlist: &ReviewedAdapterAllowlist,
    executable: &ReviewedExecutableId,
    fixture: &FixtureBundle,
) -> Result<RunSuccess, ReviewedExecutionFailure> {
    let program = allowlist
        .admit(executable)
        .ok_or(ReviewedExecutionFailure::NotReviewed)?;
    runner
        .execute(&program, fixture)
        .map_err(ReviewedExecutionFailure::Run)
}

/// Extracts the executable path from a program (crate-local helper).
fn program_executable(program: &AdapterProgram) -> PathBuf {
    program.executable_path().to_owned()
}

/// Extracts the argument vector from a program (crate-local helper).
fn program_arguments(program: &AdapterProgram) -> Vec<std::ffi::OsString> {
    program.arguments().to_vec()
}
