//! Contract tests for the policy-bound comparison-result typestate (WP-07).
//!
//! These are integration tests, so they compile as a *separate crate* that
//! depends on `inferspec-schema` exactly as a downstream consumer would. This
//! is what makes the privacy invariant enforceable: from here, the
//! `AcceptedPolicyId` test-only constructor (`for_tests`) is **not in scope**
//! and there is **no public constructor**, so the verdict-bearing result
//! constructors cannot be reached. If a public constructor were ever added,
//! these tests would still pass, but the companion `compile_fail`-style
//! assertions below document the expected unreachable surface.

use inferspec_schema::{
    AcceptedPolicyId, ComparisonOutcome, ComparisonPreparation, ComparisonResult,
    ComparisonResultBinding, ComparisonWorkloadId, ExactTieCleared, ExactTieSide, ExcludedExactTie,
    ProfileId, StableRepeatability, UnavailableComparisonPolicy,
};
use std::str::FromStr;

const FROZEN_PROFILE_HEX: &str = "66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c";
const WORKLOAD_HEX: &str = "77ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c";

fn frozen_profile() -> ProfileId {
    ProfileId::from_str(FROZEN_PROFILE_HEX).unwrap()
}

fn workload_id() -> ComparisonWorkloadId {
    ComparisonWorkloadId::from_str(WORKLOAD_HEX).unwrap()
}

fn binding() -> ComparisonResultBinding {
    ComparisonResultBinding::new(workload_id(), frozen_profile())
}

fn exact_tie() -> ExcludedExactTie {
    ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3, 7, 9]).unwrap()
}

// ===========================================================================
// 1. Production-reachable terminal branches are constructible downstream.
// ===========================================================================

#[test]
fn excluded_exact_tie_is_production_reachable_downstream() {
    let result = ComparisonResult::excluded_exact_tie(binding(), exact_tie()).unwrap();
    assert!(matches!(
        result.outcome(),
        ComparisonOutcome::ExcludedExactTie(_)
    ));
    let json = result.to_canonical_json().unwrap();
    let restored = ComparisonResult::from_canonical_json(&json).unwrap();
    assert_eq!(result, restored);
}

#[test]
fn policy_unavailable_near_tie_is_production_reachable_downstream() {
    let result =
        ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    let json = result.to_canonical_json().unwrap();
    let restored = ComparisonResult::from_canonical_json(&json).unwrap();
    assert_eq!(result, restored);
}

#[test]
fn policy_unavailable_numeric_comparison_is_production_reachable_downstream() {
    let result = ComparisonResult::policy_unavailable(
        binding(),
        UnavailableComparisonPolicy::NumericComparison,
    );
    let json = result.to_canonical_json().unwrap();
    let restored = ComparisonResult::from_canonical_json(&json).unwrap();
    assert_eq!(result, restored);
}

// ===========================================================================
// 2. The verdict-bearing constructors are UNREACHABLE downstream because
//    `AcceptedPolicyId` has no public constructor.
//
// This is a privacy invariant. `AcceptedPolicyId::for_tests` is private to the
// schema crate and gated on `cfg(test)` there, so it is not visible here. The
// only way a downstream crate could obtain an `AcceptedPolicyId` would be to
// parse one from canonical JSON — but that produces a value only inside the
// schema crate's own `from_canonical_json`; the constructor itself is the gate.
// The assertions below confirm the *type* is visible (so the wire shape is
// stable) but cannot be *constructed* here. This compiles precisely because no
// construction is attempted.
// ===========================================================================

#[test]
fn accepted_policy_id_type_is_visible_but_not_constructible_downstream() {
    // The type is visible (so the wire shape is part of the public ABI), but
    // there is no public constructor. The line below would not compile if we
    // tried to construct one:
    //   let _ = AcceptedPolicyId::???; // no such constructor exists here
    //
    // We instead confirm the accessor exists and is gated: an `AcceptedPolicyId`
    // can only be *observed* through a parsed future-verdict result, never
    // constructed. Parsing a future-verdict shape from canonical JSON is
    // allowed (it round-trips), which proves the wire shape is fixed without
    // granting a construction path.
    let json = br#"{"schema_version":"inferspec.comparison-result.v0","binding":{"workload_id":"77ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c","profile_id":"66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c"},"outcome":{"outcome":"policy_unavailable","policy":"near_tie"}}"#;
    let result = ComparisonResult::from_canonical_json(json).unwrap();
    assert!(matches!(
        result.outcome(),
        ComparisonOutcome::PolicyUnavailable {
            policy: UnavailableComparisonPolicy::NearTie
        }
    ));
    // `AcceptedPolicyId` is nameable (the variant field type is public) but
    // has NO public constructor, and — critically — the verdict tags are
    // REJECTED at parse time in a production build. A downstream crate cannot
    // forge a verdict-bearing ComparisonResult from crafted bytes: the
    // custom `Deserialize` for `ComparisonOutcome` rejects `near_tie_resolved`,
    // `numerical_compared`, and `regime_declared` outside `cfg(test)`. This is
    // the load-bearing WP-07 invariant: a verdict requires the sealed
    // proof-token chain AND an accepted policy identity, never a byte forgery.
    let near_tie_json = format!(
        "{{\"schema_version\":\"inferspec.comparison-result.v0\",\"binding\":{{\"workload_id\":\"{WORKLOAD_HEX}\",\"profile_id\":\"{FROZEN_PROFILE_HEX}\"}},\"outcome\":{{\"outcome\":\"near_tie_resolved\",\"policy\":{{\"profile\":\"{FROZEN_PROFILE_HEX}\"}}}}}}"
    );
    let parse_result = ComparisonResult::from_canonical_json(near_tie_json.as_bytes());
    assert!(
        parse_result.is_err(),
        "a downstream crate must NOT be able to forge a verdict-bearing result \
         from crafted JSON; the verdict tag must be rejected at parse time in \
         a production build (integration test = no cfg(test) on the schema crate)"
    );
    // The `AcceptedPolicyId` type is nameable here (so the wire shape is part
    // of the public ABI for a future successor), but we cannot construct or
    // obtain one in this crate — neither by constructor nor by parsing a
    // verdict. This is the intended, enforceable boundary.
    let _ = std::marker::PhantomData::<AcceptedPolicyId>;
}

// ===========================================================================
// 3. The preparation order is enforced by the type system: each transition
//    consumes the prior proof. The proof tokens are not constructible here
//    (no public constructor), so a downstream caller can only obtain them by
//    calling the transitions in order.
// ===========================================================================

#[test]
fn preparation_transitions_require_ordered_proofs() {
    // Stage 1: only `establish_repeatability` yields `StableRepeatability`.
    let stability: StableRepeatability =
        ComparisonPreparation::establish_repeatability(binding(), true);
    // Stage 2: only `clear_exact_tie` consumes `StableRepeatability`.
    let cleared: ExactTieCleared = match ComparisonPreparation::clear_exact_tie(stability, None) {
        inferspec_schema::ClearExactTieResult::Cleared(p) => p,
        inferspec_schema::ClearExactTieResult::Excluded(_) => panic!("expected cleared"),
    };
    // The unavailable near-tie path terminates and produces no disposition
    // proof; the closed enum records it.
    let policy = ComparisonPreparation::near_tie_unavailable(cleared);
    let terminal = ComparisonResult::policy_unavailable(binding(), policy);
    assert!(matches!(
        terminal.outcome(),
        ComparisonOutcome::PolicyUnavailable {
            policy: UnavailableComparisonPolicy::NearTie
        }
    ));
}

// ===========================================================================
// 4. Canonical RFC-8785 strictness: non-canonical and unknown-field rejection.
// ===========================================================================

#[test]
fn duplicate_keys_are_rejected() {
    // `from_canonical_json` rejects duplicate object keys (a strict canonical
    // form violation enforced by the canonical-JSON parser) even though the
    // duplicated field is otherwise valid.
    let result =
        ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    let canonical = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
    let duplicated = canonical.replace("\"binding\"", "\"schema_version\":\"dup\",\"binding\"");
    assert!(ComparisonResult::from_canonical_json(duplicated.as_bytes()).is_err());
}

#[test]
fn unknown_field_is_rejected() {
    let result =
        ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    let mut json = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
    json = json.replace("\"binding\"", "\"epsilon\":1e-12,\"binding\"");
    assert!(ComparisonResult::from_canonical_json(json.as_bytes()).is_err());
}

// ===========================================================================
// 5. The carrier exposes no verdict/threshold/tolerance/pass/fail language.
// ===========================================================================

#[test]
fn carrier_carries_no_verdict_or_threshold_language() {
    for result in [
        ComparisonResult::excluded_exact_tie(binding(), exact_tie()).unwrap(),
        ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie),
        ComparisonResult::policy_unavailable(
            binding(),
            UnavailableComparisonPolicy::NumericComparison,
        ),
    ] {
        let text = String::from_utf8(result.to_canonical_json().unwrap()).unwrap();
        for forbidden in [
            "threshold",
            "tolerance",
            "margin",
            "\"pass\"",
            "\"fail\"",
            "equivalent",
            "matches",
            "epsilon",
        ] {
            assert!(
                !text.contains(forbidden),
                "carrier must not expose verdict/threshold language {forbidden:?}: {text}"
            );
        }
    }
}

// ===========================================================================
// 6. Identity stability: equal carriers produce identical canonical bytes.
// ===========================================================================

#[test]
fn equal_carriers_produce_identical_canonical_bytes() {
    let a = ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    let b = ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    assert_eq!(
        a.to_canonical_json().unwrap(),
        b.to_canonical_json().unwrap()
    );
}

#[test]
fn different_policies_produce_different_canonical_bytes() {
    let near =
        ComparisonResult::policy_unavailable(binding(), UnavailableComparisonPolicy::NearTie);
    let numeric = ComparisonResult::policy_unavailable(
        binding(),
        UnavailableComparisonPolicy::NumericComparison,
    );
    assert_ne!(
        near.to_canonical_json().unwrap(),
        numeric.to_canonical_json().unwrap()
    );
}

// ===========================================================================
// 7. The exact-tie exclusion validates its closed token-list invariants.
// ===========================================================================

#[test]
fn exact_tie_rejects_empty_and_single_tie_list() {
    assert!(ExcludedExactTie::new(ExactTieSide::Reference, 0, Vec::new()).is_err());
    assert!(ExcludedExactTie::new(ExactTieSide::Reference, 3, vec![3]).is_err());
}

#[test]
fn exact_tie_rejects_non_increasing_tie_list() {
    assert!(ExcludedExactTie::new(ExactTieSide::Candidate, 3, vec![3, 3, 4]).is_err());
    assert!(ExcludedExactTie::new(ExactTieSide::Candidate, 3, vec![3, 5, 4]).is_err());
}

#[test]
fn exact_tie_rejects_winner_not_first() {
    assert!(ExcludedExactTie::new(ExactTieSide::Reference, 5, vec![3, 5]).is_err());
}

// ===========================================================================
// 8. The future verdict shapes are REJECTED at parse time in a downstream
//    build: the verdict tag cannot be forged from bytes. (The round-trip and
//    no-threshold properties are exercised in-crate where cfg(test) admits
//    the verdict tags.)
// ===========================================================================

#[test]
fn regime_verdict_tag_is_rejected_at_parse_time_downstream() {
    let json = format!(
        "{{\"schema_version\":\"inferspec.comparison-result.v0\",\"binding\":{{\"workload_id\":\"{WORKLOAD_HEX}\",\"profile_id\":\"{FROZEN_PROFILE_HEX}\"}},\"outcome\":{{\"outcome\":\"regime_declared\",\"policy\":{{\"profile\":\"{FROZEN_PROFILE_HEX}\"}},\"regime\":\"different_implementation_numerical\"}}}}"
    );
    let result = ComparisonResult::from_canonical_json(json.as_bytes());
    assert!(
        result.is_err(),
        "a downstream crate must NOT be able to forge a regime verdict from \
         crafted JSON; the verdict tag is rejected at parse time in a \
         production build"
    );
}
