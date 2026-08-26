//! Campaign driver scaffolding for `InferSpec` (`WP-08a` — the autonomous-safe
//! slice of `WP-08`).
//!
//! This crate builds the **campaign driver scaffolding** that:
//!
//! - constructs a [`inferspec_schema::CampaignManifest`] with
//!   [`inferspec_schema::DenominatorRules`] whose entries bind
//!   [`inferspec_schema::FaultAssignment::CleanControl`] and
//!   [`inferspec_schema::FaultAssignment::Faulted`] for the five preregistered
//!   semantic fault classes, FIXED before execution;
//! - drives [`inferspec_gen::Generator::generate`] + `materialize` to a
//!   [`inferspec_fixture::FixtureStore`];
//! - for each entry, runs the [`inferspec_schema::ComparisonPreparation`]
//!   typestate (`establish_repeatability` → `clear_exact_tie`) and emits ONLY
//!   a [`inferspec_schema::ComparisonOutcome`] of `ExcludedExactTie` or
//!   `PolicyUnavailable { NearTie }` — NEVER a verdict;
//! - records per-case evidence ([`PerCaseResult`]) with the ground-truth
//!   [`inferspec_schema::EarliestObservable`] from
//!   [`inferspec_schema::SemanticFault::earliest_observable()`] as the
//!   reference earliest point; and
//! - is HERMETIC: no real adapter subprocess. The executor is an injected
//!   trait ([`CampaignExecutor`]) with a hermetic test double
//!   ([`HermeticExecutor`]). Production wiring to a real adapter is OUT OF
//!   SCOPE (externally blocked on W3/llama.cpp pause).
//!
//! # What this crate is NOT (hard scope guards)
//!
//! - It invents NO threshold, tolerance, margin, epsilon, or "very low" rate.
//!   The negative-control alert interpretation is deferred: the carrier
//!   records `unresolved` counts but computes no alert threshold and emits no
//!   verdict about whether the negative control "passed".
//! - It builds NO verdict. [`inferspec_schema::ComparisonOutcome`] outcomes are only
//!   `ExcludedExactTie` and `PolicyUnavailable`. The verdict variants are
//!   sealed (no public `AcceptedPolicyId` constructor; the
//!   `ComparisonPreparation` typestate cannot reach them under the
//!   unavailable v0 policy).
//! - It builds NO real-adapter execution path. The executor is an injected
//!   trait with a hermetic double only.
//! - It does NOT execute the provisional `inferspec_gen::FaultKind` fault
//!   perturbations as detection ground truth. The detection/localization
//!   ground truth is the [`inferspec_schema::SemanticFaultKind`] +
//!   [`inferspec_schema::EarliestObservable`] from
//!   `crates/schema/src/fault_ground_truth.rs`.
//!
//! See the work-package prompt and `GATE_A_EXECUTION_PLAN.md` §WP-08 for the
//! governing hierarchy and the preserved scientific invariants.

pub mod case_result;
pub mod driver;
pub mod executor;
pub mod manifest_build;

pub use case_result::{PerCaseResult, PerClassAggregate, earliest_observable_eq};
pub use driver::{CampaignDriver, CampaignOutcome};
pub use executor::{
    CampaignExecError, CampaignExecutor, CaseContext, ExecOutcome, HermeticExecutor,
    HermeticOutcomeSpec,
};
pub use manifest_build::{
    CAMPAIGN_FAULT_KINDS, CampaignIdentities, CampaignPlan, PlanAssignment, PlanBuildError,
    PlanEntry, TARGET_POLICY,
};
