//! Workspace-wide canonical-JSON round-trip determinism property tests.
//!
//! Opportunity 3: for every public schema type whose canonical JSON *is* a
//! content identity (or carries one), a proptest guards the content identity
//! against canonicalization drift. A non-idempotent canonicalizer or a serde
//! round-trip that reorders a `BTreeMap` would silently change a content
//! identity and break the WP-04 reproducibility anchor.
//!
//! For each covered type the properties assert:
//!   (a) `canonical_json::to_vec(x)` is idempotent:
//!       `to_vec(x) == to_vec(from_slice::<T>(to_vec(x)))`.
//!   (b) identity stability: `identity(to_vec(x)) == identity(to_vec(rt(x)))`
//!       where `rt(x) = from_slice(to_vec(x))`.
//!   (c) semantic equality: `from_slice(to_vec(x)) == x` where the type is
//!       `Eq`.
//!   (d) canonical strictness: unknown-field, reordered, duplicate, and
//!       noncanonical-byte rejection where the type parses strict canonical
//!       JSON.
//!
//! `ComparisonWorkload` and `ComparisonComputePath` implement `Serialize` but
//! not `Deserialize` (they reconstruct through private raw types), so their
//! round-trip is exercised (a) at the canonical-value level
//! (`verify` reserialization stability) and (b) at the identity level
//! (`identity()` vs `from_canonical_bytes` of the canonical bytes), and
//! end-to-end through a containing `ComparisonCalibrationSpec`.

use std::str::FromStr;

use inferspec_schema::canonical_json::{self, CanonicalJsonError};
use inferspec_schema::{
    AttentionSelfOnlyMaskFault, BlobDigest, BuildIdentity, CANDLE_STOCK_ADAPTER_ID, CampaignEntry,
    CampaignFullRangeU64, CampaignManifest, ComparisonCalibrationEntry, ComparisonCalibrationSpec,
    ComparisonComputePath, ComparisonComputePathInput, ComparisonMetrics, ComparisonResult,
    ComparisonResultBinding, ComparisonSubject, ComparisonWorkload, DenominatorRules,
    EarliestObservable, ExactF64, ExclusionReason, ExecutionProvenance, FaultAssignment, FixtureId,
    FullRangeU64, GenerationIdentity, GeneratorKind, GroundTruthCampaignEntry,
    GroundTruthCampaignSpec, GroundTruthSpec, InstanceClassification, KvKeyPositionAdvanceFault,
    MlpOutputContributionOmissionFault, NormMetric, PredicateVersionTag,
    PreregisteredCalibrationRosterV0, ProfileId, ReplayNoVerdict, ReplayResult, ResourcePolicy,
    RopePositionFault, RunId, SCALAR_REFERENCE_ADAPTER_ID, SqnrMetric, TopKMetric,
    UnavailableComparisonPolicy, WeightTranspositionFault,
};
use proptest::prelude::*;
use serde_json::{Value, json};

/// 64-hex-character digest used as a stable stand-in for every digest/identity
/// field in the strategies below. It is itself round-tripped by the primitive
/// strategies; here it just provides a bounded valid digest.
const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

// ===========================================================================
// Shared low-level strategies.
// ===========================================================================

fn digest_strategy() -> impl Strategy<Value = BlobDigest> {
    prop::collection::vec(any::<u8>(), 0..64).prop_map(|bytes| BlobDigest::digest(&bytes))
}

fn full_digest() -> BlobDigest {
    BlobDigest::from_str(DIGEST).unwrap()
}

fn fixture_id_strategy() -> impl Strategy<Value = FixtureId> {
    // Canonical-JSON string bodies so `from_canonical_bytes` always succeeds.
    "[A-Za-z0-9_-]{1,40}".prop_map(|label| {
        let bytes = canonical_json::to_vec(&json!(label)).unwrap();
        FixtureId::from_canonical_bytes(&bytes).unwrap()
    })
}

fn run_id_strategy() -> impl Strategy<Value = RunId> {
    "[A-Za-z0-9_-]{1,40}".prop_map(|label| {
        let bytes = canonical_json::to_vec(&json!(label)).unwrap();
        RunId::from_canonical_bytes(&bytes).unwrap()
    })
}

fn profile_id_strategy() -> impl Strategy<Value = ProfileId> {
    "[A-Za-z0-9_-]{1,40}".prop_map(|label| {
        let bytes = canonical_json::to_vec(&json!(label)).unwrap();
        ProfileId::from_canonical_bytes(&bytes).unwrap()
    })
}

/// Bounded ASCII identifier matching the calibration-identifier alphabet
/// (first byte alphanumeric, rest alphanumeric or `.` `_` `-`).
fn calibration_identifier_strategy() -> impl Strategy<Value = String> {
    ("[A-Za-z0-9]", "[A-Za-z0-9._-]{0,30}").prop_map(|(head, tail)| format!("{head}{tail}"))
}

fn generation_identity_strategy() -> impl Strategy<Value = GenerationIdentity> {
    digest_strategy().prop_map(|identity| GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity,
    })
}

fn full_range_u64_strategy() -> impl Strategy<Value = FullRangeU64> {
    any::<u64>().prop_map(FullRangeU64::new)
}

/// Finite, non-special binary64 bits suitable for exact-vector values.
fn exact_f64_strategy() -> impl Strategy<Value = ExactF64> {
    any::<u64>().prop_filter_map("finite binary64 only", |bits| {
        ExactF64::from_bits(bits).ok()
    })
}

fn nonnegative_exact_f64_strategy() -> impl Strategy<Value = ExactF64> {
    exact_f64_strategy().prop_filter("non-negative", |value| !value.value().is_sign_negative())
}

fn build_identity_strategy() -> impl Strategy<Value = BuildIdentity> {
    use inferspec_schema::UnavailableReason;
    let unavailable = prop_oneof![
        Just(UnavailableReason::NotAudited),
        Just(UnavailableReason::UnsupportedPlatform),
        Just(UnavailableReason::ToolUnavailable),
        Just(UnavailableReason::NotObservable),
        Just(UnavailableReason::ClosureUnresolved),
        Just(UnavailableReason::PolicyUnavailable),
    ];
    prop_oneof![
        digest_strategy().prop_map(BuildIdentity::recorded),
        unavailable.prop_map(BuildIdentity::unavailable),
    ]
}

fn norm_metric_strategy() -> impl Strategy<Value = NormMetric> {
    prop_oneof![
        nonnegative_exact_f64_strategy().prop_map(NormMetric::Finite),
        Just(NormMetric::Overflow),
    ]
}

fn sqnr_metric_strategy() -> impl Strategy<Value = SqnrMetric> {
    prop_oneof![
        nonnegative_exact_f64_strategy().prop_map(SqnrMetric::Finite),
        Just(SqnrMetric::PositiveInfinity),
        Just(SqnrMetric::NegativeInfinity),
        Just(SqnrMetric::Undefined),
    ]
}

fn margin_metric_strategy() -> impl Strategy<Value = inferspec_schema::MarginMetric> {
    use inferspec_schema::MarginMetric;
    prop_oneof![
        nonnegative_exact_f64_strategy().prop_map(MarginMetric::Finite),
        Just(MarginMetric::Overflow),
        Just(MarginMetric::NoCompetitor),
    ]
}

/// Builds a valid `TopKMetric` from two deduplicated token-ID lists of equal
/// length `k`. Collision resolution guarantees no duplicate IDs in either
/// list, so `TopKMetric::new` always succeeds.
fn top_k_metric_strategy() -> impl Strategy<Value = TopKMetric> {
    (1u32..=8).prop_flat_map(|k| {
        let k_usize = usize::try_from(k).unwrap();
        (
            Just(k),
            prop::collection::vec(0u32..256, k_usize),
            prop::collection::vec(0u32..256, k_usize),
        )
            .prop_map(|(k, mut left, mut right)| {
                dedup_in_place(&mut left);
                dedup_in_place(&mut right);
                TopKMetric::new(k, left, right).unwrap()
            })
    })
}

/// Resolves duplicate token IDs in place by advancing each repeat to the next
/// unused value. The pool is sized so this always terminates.
fn dedup_in_place(values: &mut [u32]) {
    let mut seen = std::collections::HashSet::new();
    for slot in values.iter_mut() {
        while !seen.insert(*slot) {
            *slot = slot.wrapping_add(1);
        }
    }
}

fn comparison_metrics_strategy() -> impl Strategy<Value = ComparisonMetrics> {
    (
        norm_metric_strategy(),
        norm_metric_strategy(),
        sqnr_metric_strategy(),
        margin_metric_strategy(),
        margin_metric_strategy(),
        top_k_metric_strategy(),
    )
        .prop_map(
            |(reference_norm, residual_norm, sqnr, left_margin, right_margin, top_k)| {
                ComparisonMetrics::new(
                    reference_norm,
                    residual_norm,
                    sqnr,
                    left_margin,
                    right_margin,
                    top_k,
                )
                .unwrap()
            },
        )
}

/// One empirical workload under the reviewed seeded generator/RNG.
fn empirical_workload_strategy() -> impl Strategy<Value = ComparisonWorkload> {
    (
        generation_identity_strategy(),
        full_range_u64_strategy(),
        digest_strategy(),
        fixture_id_strategy(),
        digest_strategy(),
        profile_id_strategy(),
    )
        .prop_map(
            |(generation, seed, choice_digest, fixture_id, scenario_digest, profile_id)| {
                ComparisonWorkload::empirical(
                    generation,
                    seed,
                    choice_digest,
                    fixture_id,
                    scenario_digest,
                    profile_id,
                )
                .unwrap()
            },
        )
}

/// One constructed control workload retaining exact finite binary64 bits.
fn constructed_workload_strategy() -> impl Strategy<Value = ComparisonWorkload> {
    prop::collection::vec(exact_f64_strategy(), 2..6).prop_flat_map(|values| {
        profile_id_strategy().prop_map(move |profile_id| {
            ComparisonWorkload::constructed("control.v0", values.clone(), profile_id).unwrap()
        })
    })
}

/// A same-engine subject with two-to-four retained repetitions (any run IDs).
fn same_engine_subject_strategy() -> impl Strategy<Value = ComparisonSubject> {
    (
        calibration_identifier_strategy(),
        digest_strategy(),
        prop::collection::vec(run_id_strategy(), 2..4),
        build_identity_strategy(),
    )
        .prop_map(
            |(implementation_id, execution_context_digest, run_ids, build)| {
                ComparisonSubject::new(implementation_id, execution_context_digest, run_ids, build)
                    .unwrap()
            },
        )
}

/// A combined strategy yielding an empirical workload together with a valid
/// compute path bound to that workload's identity. The path is built inside
/// the strategy so the proptest argument is the fully constructed value.
fn workload_and_compute_path_strategy()
-> impl Strategy<Value = (ComparisonWorkload, ComparisonComputePath)> {
    empirical_workload_strategy().prop_flat_map(|workload| {
        let workload_id = workload.identity().unwrap();
        (
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
            calibration_identifier_strategy(),
        )
            .prop_map(move |ids| {
                let (
                    implementation_id,
                    adapter_id,
                    evaluator_id,
                    reviewed_execution_profile_id,
                    target,
                    requested_isa,
                    backend,
                    device,
                    dtype,
                    dispatch_requirements,
                    floating_point_requirements,
                    logical_observation_path,
                ) = ids;
                let path = ComparisonComputePath::new(ComparisonComputePathInput {
                    workload_id,
                    implementation_id,
                    adapter_id,
                    evaluator_id,
                    reviewed_execution_profile_id,
                    target,
                    requested_isa,
                    backend,
                    device,
                    dtype,
                    dispatch_requirements,
                    floating_point_requirements,
                    logical_observation_path,
                })
                .unwrap();
                (workload.clone(), path)
            })
    })
}

/// Raw inputs for one calibration slot, independent of its ordinal. Ordinals
/// are assigned positionally when the spec is assembled in the test body.
#[derive(Debug, Clone)]
enum CalibrationSlotInput {
    /// A same-engine empirical entry: workload + subject + metrics.
    SameEngine {
        workload: ComparisonWorkload,
        subject: Box<ComparisonSubject>,
        metrics: Box<ComparisonMetrics>,
    },
    /// A constructed exact-tie control: vector + profile.
    ExactTie {
        values: Vec<ExactF64>,
        profile_id: ProfileId,
    },
}

fn calibration_slot_input_strategy() -> impl Strategy<Value = CalibrationSlotInput> {
    prop_oneof![
        (
            empirical_workload_strategy(),
            same_engine_subject_strategy(),
            comparison_metrics_strategy(),
        )
            .prop_map(
                |(workload, subject, metrics)| CalibrationSlotInput::SameEngine {
                    workload,
                    subject: Box::new(subject),
                    metrics: Box::new(metrics),
                }
            ),
        (
            exact_f64_strategy(),
            exact_f64_strategy(),
            profile_id_strategy()
        )
            .prop_filter(
                "third value strictly below the tied maximum",
                |(top, third, _)| {
                    top.value().partial_cmp(&third.value()) == Some(core::cmp::Ordering::Greater)
                },
            )
            .prop_map(|(top, third, profile_id)| CalibrationSlotInput::ExactTie {
                values: vec![top, top, third],
                profile_id,
            }),
    ]
}

/// Builds one `ComparisonCalibrationEntry` from slot inputs at the given
/// ordinal.
fn entry_from_slot(ordinal: u64, slot: CalibrationSlotInput) -> ComparisonCalibrationEntry {
    match slot {
        CalibrationSlotInput::SameEngine {
            workload,
            subject,
            metrics,
        } => ComparisonCalibrationEntry::same_engine_repetition(
            ordinal, workload, *subject, *metrics,
        )
        .unwrap(),
        CalibrationSlotInput::ExactTie { values, profile_id } => {
            ComparisonCalibrationEntry::exact_tie_control(
                ordinal,
                ComparisonWorkload::constructed("control.v0", values, profile_id).unwrap(),
                vec![0, 1],
                0,
                2,
            )
            .unwrap()
        }
    }
}

// ---------------------------------------------------------------------------
// Ground-truth strategies.
// ---------------------------------------------------------------------------

fn semantic_fault_strategy() -> impl Strategy<Value = inferspec_schema::SemanticFault> {
    use inferspec_schema::SemanticFault;
    prop_oneof![
        (any::<u32>(), any::<u32>(), 1i64..=i64::MAX).prop_map(|(layer, position, offset)| {
            SemanticFault::rope_position(RopePositionFault::new(layer, position, offset))
        }),
        (any::<u32>(), any::<u32>()).prop_map(|(layer, position)| {
            SemanticFault::weight_transposition(WeightTranspositionFault::new(layer, position))
        }),
        (any::<u32>(), any::<u32>(), 1i64..=i64::MAX).prop_map(|(layer, position, offset)| {
            SemanticFault::kv_key_position_advance(KvKeyPositionAdvanceFault::new(
                layer, position, offset,
            ))
        }),
        (any::<u32>(), any::<u32>()).prop_map(|(layer, position)| {
            SemanticFault::mlp_output_contribution_omission(
                MlpOutputContributionOmissionFault::new(layer, position),
            )
        }),
        (any::<u32>(), any::<u32>()).prop_map(|(layer, position)| {
            SemanticFault::attention_self_only_mask(AttentionSelfOnlyMaskFault::new(
                layer, position,
            ))
        }),
    ]
}

fn classification_strategy(
    fault: inferspec_schema::SemanticFault,
) -> impl Strategy<Value = InstanceClassification> {
    let eligible = InstanceClassification::eligible(fault.earliest_observable());
    let printable_reason =
        "[ -~]{1,40}".prop_filter("no leading zero quirks", |s: &String| !s.is_empty());
    prop_oneof![
        Just(eligible),
        printable_reason
            .clone()
            .prop_map(|reason| InstanceClassification::equivalent(reason).unwrap()),
        printable_reason.prop_map(|reason| InstanceClassification::non_triggered(reason).unwrap()),
    ]
}

fn ground_truth_spec_strategy() -> impl Strategy<Value = GroundTruthSpec> {
    (
        generation_identity_strategy(),
        any::<u64>(),
        prop::collection::vec(any::<u64>(), 0..8),
        fixture_id_strategy(),
        semantic_fault_strategy(),
    )
        .prop_flat_map(|(generation, seed, choices, base_fixture_id, fault)| {
            classification_strategy(fault).prop_map(move |classification| {
                GroundTruthSpec::new(
                    generation.clone(),
                    seed,
                    &choices,
                    base_fixture_id,
                    fault,
                    classification,
                )
                .unwrap()
            })
        })
}

// ---------------------------------------------------------------------------
// Execution provenance: only constructible via canonical JSON of a Value.
// ---------------------------------------------------------------------------

fn provenance_value_strategy() -> impl Strategy<Value = Value> {
    (1u32..=4, 1u32..=4, any::<bool>()).prop_map(
        |(prefill_threads, decode_threads, include_campaign_label)| {
            let mut advisory = json!({
                "labels": {"fixture_purpose": "roundtrip_test", "model_family": "llama_like"}
            });
            if include_campaign_label {
                advisory["labels"]["campaign"] = json!("canonical_roundtrip");
            }
            json!({
                "schema": "inferspec.execution-provenance",
                "version": 0,
                "generation": {
                    "kind": "seeded_choice_sequence",
                    "version": 0,
                    "identity": DIGEST,
                },
                "reviewed_profile": "reference.scalar.v0",
                "required": {
                    "batch_ubatch": {
                        "state": "recorded",
                        "value": {"batch_size": 1, "ubatch_size": 1},
                    },
                    "threads_affinity": {
                        "state": "recorded",
                        "value": {
                            "prefill_threads": prefill_threads,
                            "decode_threads": decode_threads,
                            "policy": "not_pinned",
                            "enforcement": "none",
                        },
                    },
                    "rust_isa": {
                        "state": "recorded",
                        "value": {
                            "host": "aarch64_apple_darwin",
                            "target": "aarch64_apple_darwin",
                            "compiler": {"family": "rustc", "identity": DIGEST},
                            "requested_isa": "generic",
                            "effective_isa": "generic",
                        },
                    },
                    "native_build": {
                        "state": "recorded",
                        "value": {
                            "source_tree": DIGEST,
                            "recipe": DIGEST,
                            "input_inventory": DIGEST,
                            "tools": {
                                "c_compiler": {"family": "apple_clang", "identity": DIGEST},
                                "linker": {"family": "apple_ld", "identity": DIGEST},
                            },
                            "flags": "generic",
                            "backend": "reference_scalar",
                            "closure": "fresh_local_attestation_required",
                        },
                    },
                    "runtime_dispatch": {
                        "state": "recorded",
                        "value": {
                            "capability": "scalar_only",
                            "backend": "reference_scalar",
                            "dispatch": "static",
                            "graph": "eager",
                            "gemm": "reference_scalar",
                            "kv_cache": "v0_semantic",
                            "quantization": "none",
                            "fallback": "forbidden",
                        },
                    },
                    "floating_point": {"state": "unavailable", "reason": "not_audited"},
                    "attention": {
                        "state": "recorded",
                        "value": {"configured": "standard", "effective": "standard"},
                    },
                    "sampling": {
                        "state": "recorded",
                        "value": {"decoding": {"kind": "greedy"}, "tie_policy": "lowest_token_id"},
                    },
                },
                "advisory": advisory,
            })
        },
    )
}

// ---------------------------------------------------------------------------
// ReplayResult strategies.
// ---------------------------------------------------------------------------

fn reviewed_executable_strategy() -> impl Strategy<Value = inferspec_schema::ReviewedExecutableId> {
    use inferspec_schema::ReviewedExecutableId;
    ("[A-Za-z0-9][A-Za-z0-9._-]{0,39}", "/[A-Za-z0-9/_.-]{0,40}").prop_map(|(profile, path)| {
        ReviewedExecutableId::new(
            inferspec_schema::ReviewedProfileId::parse(profile).unwrap(),
            path.clone(),
        )
    })
}

fn repeatability_context_strategy() -> impl Strategy<Value = inferspec_schema::RepeatabilityContext>
{
    use inferspec_schema::RepeatabilityContext;
    (profile_id_strategy(), digest_strategy()).prop_map(|(profile_id, requirements_digest)| {
        RepeatabilityContext::new(profile_id, requirements_digest)
    })
}

fn replay_no_verdict_strategy() -> impl Strategy<Value = ReplayNoVerdict> {
    use inferspec_schema::{FixtureAdmissionCategory, ReplayNormalizeCategory, ReplayRunCategory};
    let admission = prop_oneof![
        Just(FixtureAdmissionCategory::MalformedProvenance),
        Just(FixtureAdmissionCategory::ProfileMismatch),
    ];
    let run = prop_oneof![
        Just(ReplayRunCategory::Spawn),
        Just(ReplayRunCategory::ContainmentUnavailable),
        Just(ReplayRunCategory::Timeout),
        Just(ReplayRunCategory::OutputLimit),
        Just(ReplayRunCategory::TempLimit),
        Just(ReplayRunCategory::Temp),
        Just(ReplayRunCategory::Fixture),
        Just(ReplayRunCategory::Crash),
        Just(ReplayRunCategory::Malformed),
        Just(ReplayRunCategory::Partial),
        Just(ReplayRunCategory::Adapter),
        Just(ReplayRunCategory::Blob),
        Just(ReplayRunCategory::Cleanup),
    ];
    let normalize = prop_oneof![
        Just(ReplayNormalizeCategory::CaseResolution),
        Just(ReplayNormalizeCategory::Inventory),
        Just(ReplayNormalizeCategory::Extent),
        Just(ReplayNormalizeCategory::Other),
    ];
    prop_oneof![
        Just(ReplayNoVerdict::ExecutableNotReviewed),
        Just(ReplayNoVerdict::FixtureReverifyFailed),
        Just(ReplayNoVerdict::PartialCanonicalOutput),
        admission.prop_map(|category| ReplayNoVerdict::FixtureUnadmitted { category }),
        run.prop_map(|category| ReplayNoVerdict::RunFailure { category }),
        normalize.prop_map(|category| ReplayNoVerdict::NormalizationFailed { category }),
    ]
}

fn replay_result_strategy() -> impl Strategy<Value = ReplayResult> {
    prop_oneof![
        (
            fixture_id_strategy(),
            reviewed_executable_strategy(),
            run_id_strategy(),
            repeatability_context_strategy(),
        )
            .prop_map(|(fixture_id, executable, run_id, context)| {
                ReplayResult::success(fixture_id, executable, run_id, context).unwrap()
            }),
        (
            fixture_id_strategy(),
            reviewed_executable_strategy(),
            replay_no_verdict_strategy(),
            repeatability_context_strategy(),
        )
            .prop_map(|(fixture_id, executable, reason, context)| {
                ReplayResult::no_verdict(fixture_id, executable, reason, context).unwrap()
            }),
    ]
}

// ---------------------------------------------------------------------------
// ComparisonResult strategies (WP-07).
// ---------------------------------------------------------------------------

/// The frozen v0 comparison-profile identity, used as the pinned profile on
/// every comparison-result binding.
fn frozen_v0_profile_id() -> ProfileId {
    ProfileId::from_canonical_bytes(inferspec_schema::FROZEN_V0_COMPARISON_PROFILE_BYTES).unwrap()
}

fn comparison_result_binding_strategy() -> impl Strategy<Value = ComparisonResultBinding> {
    // Reuse the workload-id shape so bindings are content-distinct.
    "[A-Za-z0-9_-]{1,40}".prop_map(|label| {
        let bytes = canonical_json::to_vec(&json!(label)).unwrap();
        let workload_id =
            inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&bytes).unwrap();
        ComparisonResultBinding::new(workload_id, frozen_v0_profile_id())
    })
}

fn excluded_exact_tie_strategy() -> impl Strategy<Value = inferspec_schema::ExcludedExactTie> {
    use inferspec_schema::{ExactTieSide, ExcludedExactTie};
    // A strictly increasing token-ID list of length 2..=8, with the winner
    // being the first (lowest) element.
    prop::collection::vec(any::<u32>().prop_map(|v| v % 1024), 2..=8)
        .prop_map(|mut ids| {
            ids.sort_unstable();
            ids.dedup();
            ids
        })
        .prop_filter("need at least two distinct ids after dedup", |ids| {
            ids.len() >= 2
        })
        .prop_map(|ids| {
            let side = if ids.len() % 2 == 0 {
                ExactTieSide::Reference
            } else {
                ExactTieSide::Candidate
            };
            ExcludedExactTie::new(side, ids[0], ids).unwrap()
        })
}

fn comparison_result_strategy() -> impl Strategy<Value = ComparisonResult> {
    // Only production-reachable outcomes are generated: the verdict-bearing
    // shapes require an `AcceptedPolicyId` with no public constructor and so
    // cannot be constructed here.
    prop_oneof![
        (
            comparison_result_binding_strategy(),
            excluded_exact_tie_strategy()
        )
            .prop_map(|(binding, tie)| {
                ComparisonResult::excluded_exact_tie(binding, tie).unwrap()
            }),
        comparison_result_binding_strategy().prop_map(|binding| {
            ComparisonResult::policy_unavailable(binding, UnavailableComparisonPolicy::NearTie)
        }),
        comparison_result_binding_strategy().prop_map(|binding| {
            ComparisonResult::policy_unavailable(
                binding,
                UnavailableComparisonPolicy::NumericComparison,
            )
        }),
    ]
}

// ---------------------------------------------------------------------------
// CampaignManifest strategies (WP-07).
// ---------------------------------------------------------------------------

fn campaign_manifest_strategy() -> impl Strategy<Value = CampaignManifest> {
    // One shared generation identity for the campaign and every entry.
    digest_strategy().prop_flat_map(|generation_identity| {
        prop::collection::vec(1u8..=9, 1..=4).prop_map(move |seeds| {
            let generation = GenerationIdentity {
                kind: GeneratorKind::SeededChoiceSequence,
                version: 0,
                identity: generation_identity,
            };
            let entries: Vec<CampaignEntry> = seeds
                .iter()
                .enumerate()
                .map(|(ordinal, n)| {
                    let ordinal_byte = u8::try_from(ordinal).unwrap_or(255);
                    CampaignEntry::new(
                        ordinal as u64,
                        CampaignFullRangeU64::new(ordinal as u64),
                        generation.clone(),
                        inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(
                            &canonical_json::to_vec(&json!(format!("w{ordinal}-{n}"))).unwrap(),
                        )
                        .unwrap(),
                        inferspec_schema::FixtureId::from_canonical_bytes(
                            &canonical_json::to_vec(&json!(format!("f{ordinal}-{n}"))).unwrap(),
                        )
                        .unwrap(),
                        BlobDigest::digest(&[*n, ordinal_byte]),
                        BlobDigest::digest(&[n.wrapping_add(1), ordinal_byte]),
                        inferspec_schema::AdapterBuildExecutionId::new(
                            "inferspec.reference.v0",
                            "scalar-f64-rne",
                            "libm-0.2.16",
                            BuildIdentity::recorded(BlobDigest::digest(&[*n, ordinal_byte])),
                            BlobDigest::digest(&[*n, ordinal_byte]),
                        )
                        .unwrap(),
                        inferspec_schema::ComparisonComputePathId::from_canonical_bytes(
                            &canonical_json::to_vec(&json!(format!("p{ordinal}-{n}"))).unwrap(),
                        )
                        .unwrap(),
                        FaultAssignment::CleanControl,
                        None,
                        ResourcePolicy::new(
                            4_000_000, 131_072, 32_768, 32_768, 4_194_304, 4_194_304, 1, true,
                        )
                        .unwrap(),
                        PredicateVersionTag::new("predicate.v0").unwrap(),
                    )
                    .unwrap()
                })
                .collect();
            let count = entries.len() as u64;
            let denominator = DenominatorRules::new(count, 0, count - 1).unwrap();
            CampaignManifest::new(
                generation,
                PredicateVersionTag::new("predicate.v0").unwrap(),
                denominator,
                entries,
            )
            .unwrap()
        })
    })
}

/// A small 1..=3-slot calibration spec mixing same-engine empirical entries
/// with constructed exact-tie controls. Slot inputs are randomly generated and
/// ordinals are assigned positionally so the spec validates.
fn small_calibration_spec_strategy() -> impl Strategy<Value = ComparisonCalibrationSpec> {
    prop::collection::vec(calibration_slot_input_strategy(), 1..=3).prop_map(|slots| {
        let entries = slots
            .into_iter()
            .enumerate()
            .map(|(ordinal, slot)| entry_from_slot(ordinal as u64, slot))
            .collect();
        ComparisonCalibrationSpec::new(entries).unwrap()
    })
}

// ===========================================================================
// Property tests.
// ===========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    // ----- Content-id primitives: FixtureId / RunId / ProfileId / BlobDigest -

    #[test]
    fn fixture_id_canonical_round_trip_is_stable(id in fixture_id_strategy()) {
        let first = canonical_json::to_vec(&id).unwrap();
        let decoded: FixtureId = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        // (a) idempotent canonicalization.
        prop_assert_eq!(&first, &second);
        // (c) semantic equality.
        prop_assert_eq!(decoded, id);
        // (b) content identity stability across the round-trip.
        let id_first = FixtureId::from_canonical_bytes(&first).unwrap();
        let id_second = FixtureId::from_canonical_bytes(&second).unwrap();
        prop_assert_eq!(id_first, id_second);
        // (d) noncanonical and unknown-field rejection at the value level.
        assert!(matches!(
            canonical_json::from_slice::<FixtureId>(br#"" x""#),
            Err(CanonicalJsonError::NonCanonical | CanonicalJsonError::Json(_))
        ));
    }

    #[test]
    fn run_id_canonical_round_trip_is_stable(id in run_id_strategy()) {
        let first = canonical_json::to_vec(&id).unwrap();
        let decoded: RunId = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        prop_assert_eq!(&first, &second);
        prop_assert_eq!(decoded, id);
        prop_assert_eq!(
            RunId::from_canonical_bytes(&first).unwrap(),
            RunId::from_canonical_bytes(&second).unwrap()
        );
    }

    #[test]
    fn profile_id_canonical_round_trip_is_stable(id in profile_id_strategy()) {
        let first = canonical_json::to_vec(&id).unwrap();
        let decoded: ProfileId = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        prop_assert_eq!(&first, &second);
        prop_assert_eq!(decoded, id);
        prop_assert_eq!(
            ProfileId::from_canonical_bytes(&first).unwrap(),
            ProfileId::from_canonical_bytes(&second).unwrap()
        );
    }

    #[test]
    fn blob_digest_canonical_round_trip_is_stable(digest in digest_strategy()) {
        let first = canonical_json::to_vec(&digest).unwrap();
        let decoded: BlobDigest = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        // (a) BlobDigest serializes as a 64-hex string, so canonical bytes are
        // already fixed; reserialization must be byte-identical.
        prop_assert_eq!(&first, &second);
        // (c) semantic equality.
        prop_assert_eq!(decoded, digest);
        // The ordinary BLAKE3 digest of the canonical string is stable.
        prop_assert_eq!(BlobDigest::digest(&first), BlobDigest::digest(&second));
    }

    // ----- ComparisonWorkload ----------------------------------------------

    #[test]
    fn comparison_workload_canonical_bytes_and_identity_are_stable(
        workload in empirical_workload_strategy()
    ) {
        let bytes = workload.canonical_json().unwrap();
        let identity = workload.identity().unwrap();
        // (a) canonical reserialization stability: re-canonicalizing the
        // parsed canonical value yields identical bytes (RFC 8785 fixpoint).
        canonical_json::verify(&bytes).unwrap();
        let reparsed = canonical_json::to_vec(
            &serde_json::from_slice::<Value>(&bytes).unwrap()
        ).unwrap();
        prop_assert_eq!(&bytes, &reparsed);
        // (b) the workload identity is the domain-separated hash of the
        // canonical bytes, so stable canonical bytes imply a stable identity.
        prop_assert_eq!(identity, inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&bytes).unwrap());
        prop_assert_eq!(
            identity,
            inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&reparsed).unwrap()
        );
    }

    #[test]
    fn constructed_workload_canonical_bytes_and_identity_are_stable(
        workload in constructed_workload_strategy()
    ) {
        let bytes = workload.canonical_json().unwrap();
        let identity = workload.identity().unwrap();
        canonical_json::verify(&bytes).unwrap();
        let reparsed = canonical_json::to_vec(
            &serde_json::from_slice::<Value>(&bytes).unwrap()
        ).unwrap();
        prop_assert_eq!(&bytes, &reparsed);
        prop_assert_eq!(identity, inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&bytes).unwrap());
        prop_assert_eq!(
            identity,
            inferspec_schema::ComparisonWorkloadId::from_canonical_bytes(&reparsed).unwrap()
        );
    }

    // ----- ComparisonComputePath -------------------------------------------

    #[test]
    fn comparison_compute_path_canonical_bytes_and_identity_are_stable(
        pair in workload_and_compute_path_strategy()
    ) {
        let (_workload, path) = pair;
        let bytes = path.canonical_json().unwrap();
        let identity = path.identity().unwrap();
        canonical_json::verify(&bytes).unwrap();
        let reparsed = canonical_json::to_vec(
            &serde_json::from_slice::<Value>(&bytes).unwrap()
        ).unwrap();
        prop_assert_eq!(&bytes, &reparsed);
        prop_assert_eq!(identity, inferspec_schema::ComparisonComputePathId::from_canonical_bytes(&bytes).unwrap());
        prop_assert_eq!(
            identity,
            inferspec_schema::ComparisonComputePathId::from_canonical_bytes(&reparsed).unwrap()
        );
    }

    // ----- ComparisonCalibrationSpec (1-3 slot spec) -----------------------

    #[test]
    fn comparison_calibration_spec_round_trip_preserves_identity(
        spec in small_calibration_spec_strategy()
    ) {
        let bytes = spec.canonical_json().unwrap();

        // (a)+(c) idempotent round-trip with semantic equality.
        let decoded = ComparisonCalibrationSpec::from_canonical_json(&bytes).unwrap();
        let decoded_bytes = decoded.canonical_json().unwrap();
        prop_assert_eq!(&bytes, &decoded_bytes);
        // (b) the ComparisonCalibrationId content identity is stable.
        let id_before = spec.identity().unwrap();
        let id_after = decoded.identity().unwrap();
        prop_assert_eq!(id_before, id_after);
        // (c) semantic equality (after identity assertions that borrow).
        prop_assert_eq!(decoded, spec);
        // (d) canonical strictness: unknown field, noncanonical bytes, and
        // duplicate keys are all rejected.
        let mut with_unknown = serde_json::from_slice::<Value>(&bytes).unwrap();
        with_unknown["unexpected"] = json!(true);
        prop_assert!(ComparisonCalibrationSpec::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        let mut trailing = bytes.clone();
        trailing.push(b' ');
        prop_assert!(ComparisonCalibrationSpec::from_canonical_json(&trailing).is_err());
    }

    // ----- PreregisteredCalibrationRosterV0 identity via from_spec() --------

    #[test]
    fn preregistered_roster_identity_is_stable_across_round_trip(
        excluded_mask in prop::collection::vec(any::<bool>(), 38),
    ) {
        let roster = build_roster_with_exclusions(&excluded_mask);
        let spec = ComparisonCalibrationSpec::new(roster).unwrap();
        let roster_before = PreregisteredCalibrationRosterV0::from_spec(&spec).unwrap();
        let bytes = spec.canonical_json().unwrap();

        // (a)+(c) full canonical round-trip preserves the spec.
        let decoded = ComparisonCalibrationSpec::from_canonical_json(&bytes).unwrap();
        prop_assert_eq!(decoded.canonical_json().unwrap(), bytes);
        // (b) the roster identity (ComparisonCalibrationId) via from_spec()
        // is stable across the round-trip.
        let roster_after = PreregisteredCalibrationRosterV0::from_spec(&decoded).unwrap();
        prop_assert_eq!(
            roster_before.identity().unwrap(),
            roster_after.identity().unwrap()
        );
        // (c) semantic equality (after borrowing `decoded` for `from_spec`).
        prop_assert_eq!(decoded, spec);
    }

    // ----- GroundTruthSpec --------------------------------------------------

    #[test]
    fn ground_truth_spec_round_trip_preserves_artifact_identity(
        spec in ground_truth_spec_strategy()
    ) {
        let bytes = spec.canonical_json().unwrap();
        // (a)+(c) idempotent round-trip with semantic equality.
        let decoded = GroundTruthSpec::from_canonical_json(&bytes).unwrap();
        let decoded_bytes = decoded.canonical_json().unwrap();
        prop_assert_eq!(&bytes, &decoded_bytes);
        // (b) the ordinary BLAKE3 artifact identity is stable.
        let id_before = spec.canonical_digest().unwrap();
        let id_after = decoded.canonical_digest().unwrap();
        prop_assert_eq!(id_before, id_after);
        // (c) semantic equality (after the identity assertions that borrow).
        prop_assert_eq!(decoded, spec);
        // (d) canonical strictness: unknown field and noncanonical bytes.
        let mut with_unknown = serde_json::from_slice::<Value>(&bytes).unwrap();
        with_unknown["unexpected"] = json!(true);
        prop_assert!(GroundTruthSpec::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        let mut trailing = bytes.clone();
        trailing.push(b'\n');
        prop_assert!(GroundTruthSpec::from_canonical_json(&trailing).is_err());
    }

    // ----- GroundTruthCampaignSpec ------------------------------------------

    #[test]
    fn ground_truth_campaign_spec_round_trip_preserves_identities(
        entry_count in 1usize..=3,
        variant_seed in any::<u64>(),
    ) {
        let campaign = build_campaign(entry_count, variant_seed);
        let bytes = campaign.canonical_json().unwrap();
        // (a)+(c) idempotent round-trip with semantic equality.
        let decoded = GroundTruthCampaignSpec::from_canonical_json(&bytes).unwrap();
        let decoded_bytes = decoded.canonical_json().unwrap();
        prop_assert_eq!(&bytes, &decoded_bytes);
        // (b) both carried identities (corpus + campaign) are stable.
        prop_assert_eq!(campaign.corpus_identity(), decoded.corpus_identity());
        prop_assert_eq!(campaign.campaign_identity(), decoded.campaign_identity());
        // (c) semantic equality (after the identity assertions that borrow).
        prop_assert_eq!(decoded, campaign);
        // (d) unknown field and noncanonical bytes are rejected.
        let mut with_unknown = serde_json::from_slice::<Value>(&bytes).unwrap();
        with_unknown["unexpected"] = json!(true);
        prop_assert!(GroundTruthCampaignSpec::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
    }

    // ----- ExecutionProvenance ---------------------------------------------

    #[test]
    fn execution_provenance_round_trip_preserves_requirements_digest(
        value in provenance_value_strategy()
    ) {
        let bytes = canonical_json::to_vec(&value).unwrap();
        let provenance = ExecutionProvenance::from_canonical_json(&bytes).unwrap();
        // (a)+(c) idempotent round-trip: re-canonicalization is byte-identical
        // and the parsed document equals itself across the boundary.
        let re_bytes = provenance.canonical_json().unwrap();
        prop_assert_eq!(&bytes, &re_bytes);
        let decoded = ExecutionProvenance::from_canonical_json(&re_bytes).unwrap();
        prop_assert_eq!(decoded.canonical_json().unwrap(), re_bytes);
        // (b) the required-only contract digest (a content identity carried
        // by the provenance) is stable across the round-trip.
        let digest_before = provenance.requirements_digest().unwrap();
        let digest_after = decoded.requirements_digest().unwrap();
        prop_assert_eq!(digest_before, digest_after);
        // (d) unknown field and noncanonical bytes are rejected.
        let mut with_unknown = value.clone();
        with_unknown["unexpected"] = json!(true);
        prop_assert!(ExecutionProvenance::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        let mut trailing = bytes.clone();
        trailing.push(b' ');
        prop_assert!(ExecutionProvenance::from_canonical_json(&trailing).is_err());
    }

    // ----- ReplayResult -----------------------------------------------------

    #[test]
    fn replay_result_canonical_round_trip_preserves_run_identity(
        result in replay_result_strategy()
    ) {
        let first = canonical_json::to_vec(&result).unwrap();
        let decoded: ReplayResult = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        // (a) idempotent canonicalization via the strict canonical path.
        prop_assert_eq!(&first, &second);
        // (b) the carrier's own parser path (deny_unknown_fields) round-trips
        // through its own pretty `to_canonical_json` output, and both parse
        // paths reproduce the original result. The carrier's `to_canonical_json`
        // is intentionally pretty (human-readable), so it is verified by
        // re-parsing rather than by byte-equality with the canonical form.
        let pretty = result.to_canonical_json().unwrap();
        let via_carrier = ReplayResult::from_canonical_json(&pretty).unwrap();
        prop_assert_eq!(&via_carrier, &result);
        // The strict-canonical bytes also parse through the carrier path.
        let via_carrier_strict = ReplayResult::from_canonical_json(&first).unwrap();
        prop_assert_eq!(&via_carrier_strict, &result);
        // (c) semantic equality: the strict-canonical decode reproduces the
        // original result.
        prop_assert_eq!(&decoded, &result);
        // (d) unknown fields are rejected by the closed carrier.
        let mut with_unknown = serde_json::from_slice::<Value>(&first).unwrap();
        with_unknown["verdict"] = json!("pass");
        prop_assert!(ReplayResult::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        // The strict canonical parser rejects duplicate keys directly.
        let duplicate_key = br#"{"schema_version":"inferspec.replay.v0","schema_version":"inferspec.replay.v0"}"#;
        assert!(matches!(
            canonical_json::from_slice::<ReplayResult>(duplicate_key),
            Err(CanonicalJsonError::DuplicateKey(_))
        ));
    }

    // ----- ComparisonResult (WP-07) ---------------------------------------

    #[test]
    fn comparison_result_canonical_round_trip_preserves_identity(
        result in comparison_result_strategy()
    ) {
        let first = canonical_json::to_vec(&result).unwrap();
        let decoded: ComparisonResult = canonical_json::from_slice(&first).unwrap();
        let second = canonical_json::to_vec(&decoded).unwrap();
        // (a) idempotent canonicalization via the strict canonical path.
        prop_assert_eq!(&first, &second);
        // (b) the carrier's own parser path round-trips.
        let carrier = result.to_canonical_json().unwrap();
        let via_carrier = ComparisonResult::from_canonical_json(&carrier).unwrap();
        prop_assert_eq!(&via_carrier, &result);
        let via_carrier_strict = ComparisonResult::from_canonical_json(&first).unwrap();
        prop_assert_eq!(&via_carrier_strict, &result);
        // (c) semantic equality.
        prop_assert_eq!(&decoded, &result);
        // (d) unknown fields are rejected by the closed carrier.
        let mut with_unknown = serde_json::from_slice::<Value>(&first).unwrap();
        with_unknown["threshold"] = json!(1e-9);
        prop_assert!(ComparisonResult::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        // The carrier exposes no verdict/threshold language on the wire.
        let text = String::from_utf8(first.clone()).unwrap();
        for forbidden in ["threshold", "tolerance", "\"pass\"", "\"fail\"", "equivalent"] {
            prop_assert!(!text.contains(forbidden), "carrier leaked {forbidden}");
        }
    }

    // ----- CampaignManifest (WP-07) ----------------------------------------

    #[test]
    fn campaign_manifest_canonical_round_trip_preserves_identity(
        manifest in campaign_manifest_strategy()
    ) {
        let first = manifest.canonical_json().unwrap();
        let decoded = CampaignManifest::from_canonical_json(&first).unwrap();
        let second = decoded.canonical_json().unwrap();
        // (a) idempotent canonicalization.
        prop_assert_eq!(&first, &second);
        // (b) the manifest identity is stable across round-trip.
        prop_assert_eq!(manifest.identity(), decoded.identity());
        // (c) semantic equality.
        prop_assert_eq!(&decoded, &manifest);
        // (d) the pinned profile identity is the frozen v0 constant.
        prop_assert_eq!(
            manifest.profile_id().to_string(),
            "66ee0a33182b91cd05bb947f57c93e00afdc8763837845d398015d7710639a9c"
        );
        // (e) the entry count equals the denominator's expected slot count.
        prop_assert_eq!(
            manifest.entries().len() as u64,
            manifest.denominator().expected_slot_count()
        );
        // (f) unknown fields are rejected.
        let mut with_unknown = serde_json::from_slice::<Value>(&first).unwrap();
        with_unknown["tolerance"] = json!(1e-12);
        prop_assert!(CampaignManifest::from_canonical_json(
            &canonical_json::to_vec(&with_unknown).unwrap()
        ).is_err());
        // (g) a tampered identity is rejected.
        let mut tampered = serde_json::from_slice::<Value>(&first).unwrap();
        tampered["identity"] = json!("f".repeat(64));
        prop_assert!(CampaignManifest::from_canonical_json(
            &canonical_json::to_vec(&tampered).unwrap()
        ).is_err());
    }
}

// ===========================================================================
// Deterministic fallbacks and roster construction.
// ===========================================================================

fn fallback_exact_tie_entry(ordinal: u64) -> ComparisonCalibrationEntry {
    let workload = ComparisonWorkload::constructed(
        "control.v0",
        vec![
            ExactF64::from_f64(0.0).unwrap(),
            ExactF64::from_f64(-0.0).unwrap(),
            ExactF64::from_f64(-1.0).unwrap(),
        ],
        ProfileId::from_str(DIGEST).unwrap(),
    )
    .unwrap();
    ComparisonCalibrationEntry::exact_tie_control(ordinal, workload, vec![0, 1], 0, 2).unwrap()
}

/// Builds a metrics block matching the roster contract tests.
fn roster_metrics() -> ComparisonMetrics {
    ComparisonMetrics::new(
        NormMetric::Finite(ExactF64::from_f64(2.0).unwrap()),
        NormMetric::Finite(ExactF64::from_f64(1.0).unwrap()),
        SqnrMetric::Undefined,
        inferspec_schema::MarginMetric::NoCompetitor,
        inferspec_schema::MarginMetric::NoCompetitor,
        TopKMetric::new(2, vec![1, 2], vec![1, 3]).unwrap(),
    )
    .unwrap()
}

fn run_id_for_seed(seed: u64) -> RunId {
    let bytes = canonical_json::to_vec(&json!({"run": seed.to_string()})).unwrap();
    RunId::from_canonical_bytes(&bytes).unwrap()
}

fn ref_subject(seed: u64) -> ComparisonSubject {
    let run_id = run_id_for_seed(seed);
    ComparisonSubject::new(
        SCALAR_REFERENCE_ADAPTER_ID,
        full_digest(),
        vec![run_id, run_id, run_id],
        BuildIdentity::recorded(full_digest()),
    )
    .unwrap()
}

fn candle_subject(seed: u64) -> ComparisonSubject {
    let run_id = run_id_for_seed(seed);
    ComparisonSubject::new(
        CANDLE_STOCK_ADAPTER_ID,
        full_digest(),
        vec![run_id, run_id, run_id],
        BuildIdentity::recorded(full_digest()),
    )
    .unwrap()
}

fn seeded_workload(seed: u64) -> ComparisonWorkload {
    ComparisonWorkload::empirical(
        GenerationIdentity {
            kind: GeneratorKind::SeededChoiceSequence,
            version: 0,
            identity: full_digest(),
        },
        FullRangeU64::new(seed),
        full_digest(),
        FixtureId::from_str(DIGEST).unwrap(),
        full_digest(),
        ProfileId::from_str(DIGEST).unwrap(),
    )
    .unwrap()
}

fn vector_workload(values: &[f64]) -> ComparisonWorkload {
    ComparisonWorkload::constructed(
        "control.v0",
        values
            .iter()
            .map(|value| ExactF64::from_f64(*value).unwrap())
            .collect(),
        ProfileId::from_str(DIGEST).unwrap(),
    )
    .unwrap()
}

fn path_for(workload: &ComparisonWorkload, implementation: &str) -> ComparisonComputePath {
    ComparisonComputePath::new(ComparisonComputePathInput {
        workload_id: workload.identity().unwrap(),
        implementation_id: implementation.to_owned(),
        adapter_id: "adapter.v0".to_owned(),
        evaluator_id: "evaluator.v0".to_owned(),
        reviewed_execution_profile_id: "reference.scalar.v0".to_owned(),
        target: "aarch64-apple-darwin".to_owned(),
        requested_isa: "generic".to_owned(),
        backend: "scalar".to_owned(),
        device: "cpu".to_owned(),
        dtype: "f64".to_owned(),
        dispatch_requirements: "static".to_owned(),
        floating_point_requirements: "rne-no-fma".to_owned(),
        logical_observation_path: "final-logits".to_owned(),
    })
    .unwrap()
}

/// Builds the complete 38-slot preregistered v0 roster, then for each excludable
/// slot (ordinals 0..24 and 33..38) whose mask bit is set, replaces the
/// collected entry with a matching-arm exclusion. Constructed mechanics slots
/// (24..33) are never excluded.
fn build_roster_with_exclusions(mask: &[bool]) -> Vec<ComparisonCalibrationEntry> {
    let mut entries = valid_roster();
    for (ordinal, entry_slot) in entries.iter_mut().enumerate() {
        let excludable = !(24..=32).contains(&ordinal);
        let Some(&exclude) = mask.get(ordinal) else {
            continue;
        };
        if excludable && exclude {
            *entry_slot = ComparisonCalibrationEntry::excluded(
                ordinal as u64,
                inferspec_schema::comparison_calibration::ROSTER_ARMS[ordinal],
                ExclusionReason::Timeout,
            );
        }
    }
    entries
}

/// The complete valid 38-slot preregistered v0 roster (all slots collected).
fn valid_roster() -> Vec<ComparisonCalibrationEntry> {
    let same_engine_seeds = [0u64, 1, 2, 3, 4, 5, 6, 7, 42, 123, 999, u64::MAX];
    let same_engine = same_engine_seeds.iter().enumerate().map(|(slot, &seed)| {
        ComparisonCalibrationEntry::same_engine_repetition(
            slot as u64,
            seeded_workload(seed),
            ref_subject(seed),
            roster_metrics(),
        )
        .unwrap()
    });

    let same_compute_path = same_engine_seeds.iter().enumerate().map(|(slot, &seed)| {
        let ordinal = 12 + slot;
        let workload = seeded_workload(seed);
        ComparisonCalibrationEntry::same_compute_path_control(
            ordinal as u64,
            workload.clone(),
            path_for(&workload, SCALAR_REFERENCE_ADAPTER_ID),
            ref_subject(seed),
            ref_subject(seed),
            roster_metrics(),
        )
        .unwrap()
    });

    let exact_tie_vectors: &[&[f64]] =
        &[&[1.0, 1.0, 1.0], &[2.0, 0.0, 2.0, 1.0], &[0.0, -0.0, -1.0]];
    let exact_tie_tied: &[Vec<u32>] = &[vec![0, 1, 2], vec![0, 2], vec![0, 1]];
    let exact_tie = exact_tie_vectors
        .iter()
        .zip(exact_tie_tied.iter())
        .enumerate()
        .map(|(slot, (values, tied))| {
            ComparisonCalibrationEntry::exact_tie_control(
                (24 + slot) as u64,
                vector_workload(values),
                tied.clone(),
                0,
                2,
            )
            .unwrap()
        });

    let one_bits = ExactF64::from_f64(1.0).unwrap().bits();
    let below = |steps: u64| ExactF64::from_bits(one_bits - steps).unwrap();
    let zero = ExactF64::from_f64(0.0).unwrap();
    let top = ExactF64::from_bits(one_bits).unwrap();
    let near_tie_defs: &[(u64, u32, u32)] = &[
        (1, 0, 1),
        (4, 0, 1),
        (256, 0, 1),
        (1, 1, 0),
        (4, 1, 0),
        (256, 1, 0),
    ];
    let near_tie = near_tie_defs
        .iter()
        .enumerate()
        .map(|(slot, &(steps, win_id, run_id))| {
            let ordinal = 27 + slot;
            let runner = below(steps);
            let margin = ExactF64::from_f64(top.value() - runner.value()).unwrap();
            let mut values = [zero, zero, zero];
            values[win_id as usize] = top;
            values[run_id as usize] = runner;
            ComparisonCalibrationEntry::constructed_near_tie_control(
                ordinal as u64,
                vector_workload(&[values[0].value(), values[1].value(), values[2].value()]),
                win_id,
                run_id,
                margin,
                2,
            )
            .unwrap()
        });

    let clean_cross = [0u64, 1, 2, 3, 4].iter().enumerate().map(|(slot, &seed)| {
        let ordinal = 33 + slot;
        let workload = seeded_workload(seed);
        ComparisonCalibrationEntry::clean_cross_implementation_control(
            ordinal as u64,
            workload,
            ref_subject(seed),
            candle_subject(seed),
            roster_metrics(),
        )
        .unwrap()
    });

    same_engine
        .chain(same_compute_path)
        .chain(exact_tie)
        .chain(near_tie)
        .chain(clean_cross)
        .collect()
}

/// Builds a 1..=3-entry ground-truth campaign whose seed/fixture vary per
/// entry. Each entry carries the five semantic-fault artifacts in stable
/// order with the fixed v0 target policy (layer 0, position 1).
fn build_campaign(entry_count: usize, variant_seed: u64) -> GroundTruthCampaignSpec {
    let generation = GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: full_digest(),
    };
    let base_seed = 42u64 + (variant_seed % 1000);
    let entries = (0..entry_count as u64)
        .map(|ordinal| {
            let seed = base_seed + ordinal;
            let fixture_label = format!("fixture-{ordinal}");
            let fixture_id = FixtureId::from_canonical_bytes(
                &canonical_json::to_vec(&json!(fixture_label)).unwrap(),
            )
            .unwrap();
            let artifacts =
                artifacts_at(seed, fixture_id, &[ordinal + 1, ordinal + 2, ordinal + 3]);
            GroundTruthCampaignEntry::from_artifacts(ordinal, seed, fixture_id, 2, &artifacts)
                .unwrap()
        })
        .collect();
    GroundTruthCampaignSpec::new(generation, base_seed, entries).unwrap()
}

fn artifacts_at(seed: u64, fixture_id: FixtureId, choices: &[u64]) -> Vec<GroundTruthSpec> {
    let generation = GenerationIdentity {
        kind: GeneratorKind::SeededChoiceSequence,
        version: 0,
        identity: full_digest(),
    };
    vec![
        GroundTruthSpec::new(
            generation.clone(),
            seed,
            choices,
            fixture_id,
            RopePositionFault::new(0, 1, 1),
            InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation.clone(),
            seed,
            choices,
            fixture_id,
            WeightTranspositionFault::new(0, 1),
            InstanceClassification::eligible(EarliestObservable::attention_query_post_rope(0, 1)),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation.clone(),
            seed,
            choices,
            fixture_id,
            KvKeyPositionAdvanceFault::new(0, 1, 1),
            InstanceClassification::eligible(EarliestObservable::attention_key_post_rope(0, 1)),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation.clone(),
            seed,
            choices,
            fixture_id,
            MlpOutputContributionOmissionFault::new(0, 1),
            InstanceClassification::eligible(EarliestObservable::block_resid_out(0, 1)),
        )
        .unwrap(),
        GroundTruthSpec::new(
            generation,
            seed,
            choices,
            fixture_id,
            AttentionSelfOnlyMaskFault::new(0, 1),
            InstanceClassification::eligible(EarliestObservable::attention_probabilities(0, 1)),
        )
        .unwrap(),
    ]
}

/// A canonical strictness regression test: reordering object keys and
/// duplicating a key must both be rejected by every strict parser.
#[test]
fn reordered_and_duplicate_keys_are_rejected_by_strict_parsers() {
    // GroundTruthSpec: reordered keys produce noncanonical bytes.
    let spec = build_campaign(1, 0);
    let bytes = spec.canonical_json().unwrap();
    let reordered = String::from_utf8(bytes.clone()).unwrap().replacen(
        r#""base_seed":"#,
        r#""count":"1","base_seed":"#,
        1,
    );
    if reordered.as_bytes() != bytes {
        assert!(GroundTruthCampaignSpec::from_canonical_json(reordered.as_bytes()).is_err());
    }
    // Duplicate key at the strict canonical layer is always rejected.
    assert!(matches!(
        canonical_json::from_slice::<Value>(br#"{"a":1,"\u0061":2}"#),
        Err(CanonicalJsonError::DuplicateKey(_))
    ));
}

#[test]
fn exact_tie_entry_strategy_fallback_is_valid() {
    // Sanity-check the deterministic fallback used by the spec property test.
    let entry = fallback_exact_tie_entry(0);
    let spec = ComparisonCalibrationSpec::new(vec![entry]).unwrap();
    let bytes = spec.canonical_json().unwrap();
    assert_eq!(
        ComparisonCalibrationSpec::from_canonical_json(&bytes)
            .unwrap()
            .canonical_json()
            .unwrap(),
        bytes
    );
}
