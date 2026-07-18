"""Fail-closed validation for private DV-01 product-research records.

This module is deliberately isolated from InferSpec's normative runtime and scientific
schemas. It validates pseudonymous study records, but it cannot authorize outreach,
prove informed consent, or prove deletion from an external storage system.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping, Optional, Sequence


PROFILE_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "status",
    "sample",
    "decision_policy",
    "operational_rules",
    "controlled_values",
    "ratification",
}
RATIFICATION_KEYS = {
    "approved_at_utc",
    "approved_by",
    "consent_version",
    "consent_sha256",
    "encrypted_storage_system_id",
    "identity_accessors",
    "recruiters",
    "interviewers",
    "role_assessors",
    "early_stop_approver",
    "deletion_verifiers",
    "privacy_safety_verifiers",
    "recording_permitted",
    "recording_accessors",
    "retention_policy_id",
    "retention_deadline",
    "withdrawal_policy_id",
    "withdrawal_deadline",
    "classifiers",
    "resolver",
    "sourcing_channels",
    "nonresponse_cadence_id",
    "recruitment_message_sha256",
    "role_rubric_sha256",
    "legal_privacy_review_id",
    "private_artifact_transfer_id",
    "pilot_evidence_interpretation_approved",
    "controlled_vocabulary_approved",
}
EXPECTED_SAMPLE = {
    "segment_slots": {
        "conversion_publishing_quantization": 3,
        "runtime_backend": 5,
        "self_hosted_platform": 5,
        "serving_isolation_security": 2,
    },
    "maximum_engine_project_cluster_completions": 4,
    "maximum_known_relevant_public_issue_authors": 3,
    "maximum_organization_cluster_completions": 2,
}
EXPECTED_DECISION_POLICY = {
    "included_denominator": 15,
    "continue": {
        "minimum_authorized_cases": 3,
        "minimum_heavy_qualifying": 5,
        "minimum_qualifying": 8,
    },
    "narrow": {
        "dominance_denominator": 4,
        "dominance_numerator": 3,
        "minimum_authorized_cases_in_family": 1,
        "minimum_family_cases": 3,
        "minimum_qualifying": 4,
    },
    "over_four_hours_effort_bands": [
        "over_16_to_40h",
        "over_40h",
        "over_4_to_8h",
        "over_8_to_16h",
    ],
    "precedence": [
        "INSUFFICIENT_EVIDENCE",
        "STOP_BROAD_PRODUCT",
        "CONTINUE",
        "NARROW",
        "INSUFFICIENT_EVIDENCE",
    ],
    "stop": {
        "minimum_qualifying_to_avoid_stop": 4,
        "require_authorized_qualifying_case": True,
        "stop_when_all_requested_value_is_performance_only": True,
    },
}
EXPECTED_OPERATIONAL_RULES = {
    "candidate_events": {
        "nonresponse_cadence": {
            "minimum_contact_attempts": 2,
            "minimum_elapsed_days": 7,
        },
        "event_types": [
            "cluster_cap_skipped",
            "completed",
            "consent_excluded",
            "contacted",
            "declined",
            "nonresponsive",
            "recording_created",
            "replacement_activated",
            "role_excluded",
            "role_qualified",
            "scheduled",
            "withdrawn",
        ],
        "reason_codes": {
            "cluster_cap_skipped": ["frozen_cluster_cap_would_be_exceeded"],
            "completed": ["interview_completed"],
            "consent_excluded": ["required_consent_not_granted"],
            "contacted": ["outreach_sent"],
            "declined": ["candidate_declined"],
            "nonresponsive": ["frozen_cadence_exhausted"],
            "recording_created": ["participant_consented_recording"],
            "replacement_activated": ["predecessor_terminal"],
            "role_excluded": [
                "insufficient_role_evidence",
                "not_current_responsibility",
                "responsibility_outside_frozen_segment",
            ],
            "role_qualified": ["matches_frozen_role_rubric"],
            "scheduled": ["interview_scheduled"],
            "withdrawn": ["participant_withdrew"],
        },
        "replacement_terminal_events": [
            "cluster_cap_skipped",
            "consent_excluded",
            "declined",
            "nonresponsive",
            "role_excluded",
            "withdrawn",
        ],
        "transitions": {
            "cluster_cap_skipped": [],
            "completed": ["withdrawn"],
            "consent_excluded": [],
            "contacted": [
                "contacted",
                "declined",
                "nonresponsive",
                "role_excluded",
                "role_qualified",
                "scheduled",
            ],
            "declined": [],
            "nonresponsive": [],
            "replacement_activated": ["cluster_cap_skipped", "contacted"],
            "role_excluded": [],
            "recording_created": ["completed", "consent_excluded", "withdrawn"],
            "role_qualified": [
                "completed",
                "consent_excluded",
                "recording_created",
            ],
            "scheduled": [
                "declined",
                "nonresponsive",
                "role_excluded",
                "role_qualified",
            ],
            "withdrawn": [],
        },
    },
    "deletion_artifact_classes": [
        "aggregate_input",
        "classification_decisions",
        "classification_packet",
        "classification_resolution",
        "interview_record",
        "notes",
        "recording",
        "role_decision",
    ],
    "early_stop": {
        "consent_process_failure": {
            "minimum_count": 3,
            "trigger_metric": "consent_exclusion_count",
        },
        "privacy_or_safety_stop": {
            "minimum_count": 1,
            "trigger_metric": "verified_privacy_or_safety_event_count",
        },
        "recruitment_frame_infeasible": {
            "minimum_count": 1,
            "trigger_metric": "unfillable_slot_count",
        },
    },
    "witness_methods": ["public_timestamp", "signed_witness"],
}
CONTROLLED_KEYS = {
    "accepted_evidence_categories",
    "affected_boundaries",
    "artifact_sharing_constraint_categories",
    "change_trigger_categories",
    "classification_reason_codes",
    "classifications",
    "confidentiality_levels",
    "date_bands",
    "discovery_channels",
    "early_stop_reason_codes",
    "effort_bands",
    "false_leads_count_bands",
    "missing_prevention_check_categories",
    "observed_outcome_categories",
    "people_involved_bands",
    "pilot_evidence_levels",
    "qualifying_families",
    "remediation_categories",
    "requested_value_categories",
    "role_decisions",
    "role_reason_codes",
    "role_scope_categories",
    "selector_prior_knowledge_categories",
    "sharing_conditions_categories",
    "tools_used_categories",
    "workflow_categories",
}
CORE_CONTROLLED_VALUES = {
    "classifications": ["ambiguous", "nonqualifying", "qualifying"],
    "effort_bands": [
        "0_to_1h",
        "over_16_to_40h",
        "over_1_to_4h",
        "over_40h",
        "over_4_to_8h",
        "over_8_to_16h",
        "unknown",
    ],
    "pilot_evidence_levels": [
        "concrete_case_authorized",
        "concrete_case_no_authority",
        "interest_only",
        "none",
    ],
    "qualifying_families": [
        "conversion_or_representation",
        "runtime_math_or_backend_correctness",
        "state_or_sequence_isolation",
    ],
    "requested_value_categories": [
        "correctness_qualification",
        "earliest_divergence_localization",
        "other",
        "performance_measurement",
        "replayable_reproducer",
    ],
    "role_decisions": ["excluded", "qualified"],
}
ROSTER_HEADER = (
    "candidate_id",
    "slot_id",
    "segment",
    "sourcing_channel",
    "ordered_rank_within_slot",
    "prelisted_at",
    "known_relevant_public_issue_author",
    "organization_cluster_id",
    "engine_project_cluster_id",
    "selector_prior_knowledge",
    "selector_prior_knowledge_attested",
)
INTERVIEW_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "interview_id",
    "candidate_id",
    "segment",
    "role_decision_sha256",
    "administration",
    "consent",
    "incident",
    "exploratory_performance_incident",
    "requested_value_categories",
    "pilot",
    "redaction_review",
}
ADMINISTRATION_KEYS = {
    "interview_date_band",
    "completed_at_utc",
    "interviewer_id",
    "duration_minutes",
    "role_scope_category",
    "release_or_runtime_decision_responsibility",
}
CONSENT_KEYS = {
    "consent_version",
    "consent_sha256",
    "collected_at_utc",
    "collected_before_incident_questions",
    "notes",
    "pseudonymous_private_storage",
    "recording",
    "anonymized_aggregation",
    "follow_up",
    "private_pilot_discussion",
    "direct_quote",
    "withdrawal_right_acknowledged",
    "confidentiality_level",
    "withdrawal_deadline",
    "retention_deadline",
}
INCIDENT_KEYS = {
    "occurred_in_previous_12_months",
    "date_band",
    "change_trigger_category",
    "observed_outcome_category",
    "affected_boundary",
    "qualifying_family_candidate",
    "discovery_channel",
    "current_workflow_category",
    "tools_used_categories",
    "disabled_pinned_rebuilt_or_rolled_back_categories",
    "accepted_evidence_category",
    "missing_prevention_check_category",
    "reproduction_effort_band",
    "localization_effort_band",
    "hands_on_diagnosis_effort_band",
    "elapsed_wait_time_band",
    "machine_execution_time_band",
    "people_involved_band",
    "false_leads_count_band",
    "performance_only",
    "release_or_upgrade_decision_changed",
    "artifact_sharing_constraint_category",
}
EXPLORATORY_KEYS = {
    "reported",
    "change_trigger_category",
    "observed_outcome_category",
    "hands_on_diagnosis_effort_band",
}
PILOT_KEYS = {
    "case_reference_id",
    "historical_case_exists",
    "participant_controls_or_can_authorize_case",
    "case_can_be_shared_publicly",
    "case_can_be_used_privately",
    "concrete_follow_up_committed",
    "evidence_level",
    "sharing_conditions_category",
}
REDACTION_KEYS = {
    "contains_direct_identifier",
    "contains_secret_or_customer_data",
    "safe_for_private_pseudonymous_export",
}
ROLE_DECISION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "candidate_id",
    "interview_id",
    "slot_id",
    "segment",
    "question_1_completed_at",
    "decision_at",
    "incident_questions_started_at",
    "assessor_id",
    "decision",
    "reason_code",
    "role_scope_category",
    "release_or_runtime_decision_responsibility",
}
PACKET_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "interview_id",
    "source_record_sha256",
    "incident",
}
PACKET_INCIDENT_KEYS = {
    "occurred_in_previous_12_months",
    "change_trigger_category",
    "observed_outcome_category",
    "affected_boundary",
    "performance_only",
}
DECISION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "packet_sha256",
    "reviewer_id",
    "decided_at_utc",
    "classification",
    "qualifying_family",
    "reason_code",
}
RESOLUTION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "packet_sha256",
    "reviewer_1_decision_sha256",
    "reviewer_2_decision_sha256",
    "resolved_at_utc",
    "classification",
    "qualifying_family",
    "reason_code",
    "resolver_id",
}
TRIAL_LOCK_KEYS = {
    "schema",
    "schema_version",
    "trial_id",
    "protocol_version",
    "protocol_commit",
    "protocol_sha256",
    "profile_sha256",
    "consent_version",
    "consent_sha256",
    "interview_script_sha256",
    "validator_sha256",
    "schema_bundle_sha256",
    "role_rubric_sha256",
    "aggregation_implementation_sha256",
    "recruitment_message_sha256",
    "cluster_normalization_sha256",
    "nonresponse_cadence_id",
    "created_at_utc",
    "approved_by",
    "approval_attestation_id",
}
RECRUITMENT_LOCK_KEYS = {
    "schema",
    "schema_version",
    "trial_id",
    "protocol_version",
    "trial_lock_sha256",
    "roster_sha256",
    "channel_slot_quotas",
    "cluster_normalization_sha256",
    "created_at_utc",
    "witness",
}
WITNESS_KEYS = {"method", "witness_id", "witnessed_at_utc", "attestation_sha256"}
CANDIDATE_EVENT_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "event_id",
    "event_sequence",
    "previous_event_sha256",
    "candidate_id",
    "event_type",
    "occurred_at_utc",
    "actor_id",
    "reason_code",
    "interview_id",
    "evidence_sha256",
}
EARLY_STOP_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "reason_code",
    "trigger_metric",
    "observed_count",
    "required_count",
    "candidate_event_root_sha256",
    "supporting_evidence_sha256",
    "proposed_at_utc",
    "approved_at_utc",
    "approver_id",
    "outcome_data_not_inspected_attestation",
    "decision",
}
RECORDING_DELETION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "interview_id",
    "transcript_verified_at_utc",
    "deletion_due_at_utc",
    "deleted_at_utc",
    "verified_by",
    "policy_version",
    "recording_store_receipt_sha256",
}
WITHDRAWAL_DELETION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "candidate_id",
    "interview_id",
    "withdrawn_at_utc",
    "deletion_completed_at_utc",
    "deleted_artifact_classes",
    "verified_by",
    "policy_version",
    "external_backup_deletion_attested",
    "previous_aggregate_invalidated",
}
PRIVACY_SAFETY_EVIDENCE_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "finding_id",
    "occurred_at_utc",
    "verified_at_utc",
    "verifier_id",
    "evidence_sha256",
    "verified",
}
PROTOCOL_DEVIATION_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "deviation_id",
    "category",
    "detected_at_utc",
    "detail_sha256",
    "approved_at_utc",
    "approved_by",
    "effect_on_denominator",
    "outcome_data_not_inspected_attestation",
}
CLASSIFICATION_LOCK_KEYS = {
    "schema",
    "schema_version",
    "protocol_version",
    "trial_id",
    "packet_manifest_root_sha256",
    "decision_manifest_root_sha256",
    "resolution_manifest_root_sha256",
    "included_interview_ids_sha256",
    "created_at_utc",
    "created_by",
    "pilot_data_not_joined_attestation",
}

ID_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$")
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationFailure(Exception):
    """One privacy-safe validation failure."""

    def __init__(self, code: str, location: str = "$") -> None:
        self.code = code
        self.location = location
        super().__init__(f"{code} at {location}")


@dataclasses.dataclass(frozen=True)
class FinalClassification:
    """The frozen incident classification joined only during aggregation."""

    classification: str
    qualifying_family: Optional[str]


@dataclasses.dataclass(frozen=True)
class Aggregate:
    """Deterministically derived DV-01 decision inputs and outcome."""

    decision: str
    included_count: int
    outcome_counts_available: bool
    qualifying_count: Optional[int]
    heavy_qualifying_count: Optional[int]
    authorized_case_qualifying_count: Optional[int]
    performance_only_participant_count: Optional[int]
    ambiguous_count: Optional[int]
    family_counts: Optional[Mapping[str, int]]
    dominant_family: Optional[str]


@dataclasses.dataclass(frozen=True)
class CandidateState:
    """The deterministic lifecycle state derived from the append-only event chain."""

    last_event_type: str
    terminal_status: Optional[str]
    interview_id: Optional[str]
    contact_attempt_count: int
    first_contact_at: Optional[dt.datetime]


@dataclasses.dataclass(frozen=True)
class ManifestEntry:
    """One byte-bound private artifact without its contents."""

    relative_path: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class ArtifactManifest:
    """A deterministic private-artifact manifest root and sorted entries."""

    root_sha256: str
    entries: tuple[ManifestEntry, ...]


def _fail(code: str, location: str = "$") -> None:
    raise ValidationFailure(code, location)


def _pairs_without_duplicates(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_json_key")
        result[key] = value
    return result


def _reject_float(_: str) -> Any:
    _fail("floating_point_not_allowed")


def load_json_strict(path: pathlib.Path) -> Any:
    """Load UTF-8 JSON while rejecting BOMs, duplicates, and floating point."""

    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError:
        _fail("json_read_failed")
    if raw.startswith(b"\xef\xbb\xbf"):
        _fail("utf8_bom_not_allowed")
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_pairs_without_duplicates,
            parse_float=_reject_float,
            parse_constant=_reject_float,
        )
    except ValidationFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("invalid_json")


def canonical_json_bytes(value: Any) -> bytes:
    """Encode the integer/string-only DV-01 domain deterministically."""

    _reject_unsupported_json_values(value)
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, UnicodeEncodeError, ValueError):
        _fail("canonical_json_failed")


def sha256_canonical(value: Any) -> str:
    """Return the lowercase SHA-256 digest of deterministic JSON bytes."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _reject_unsupported_json_values(value: Any, location: str = "$") -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        try:
            value.encode("ascii")
        except UnicodeEncodeError:
            _fail("non_ascii_canonical_domain_value", location)
        return
    if isinstance(value, int) and not isinstance(value, bool):
        if abs(value) > 9_007_199_254_740_991:
            _fail("integer_out_of_canonical_range", location)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_unsupported_json_values(item, f"{location}/{index}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                _fail("non_string_object_key", location)
            _reject_unsupported_json_values(item, f"{location}/{key}")
        return
    _fail("unsupported_json_value", location)


def _expect_mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        _fail("expected_object", location)
    return value


def _expect_keys(value: Any, expected: set[str], location: str) -> Mapping[str, Any]:
    mapping = _expect_mapping(value, location)
    actual = set(mapping)
    if actual - expected:
        _fail("unknown_field", location)
    if expected - actual:
        _fail("missing_field", location)
    return mapping


def _expect_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        _fail("expected_nonempty_string", location)
    return value


def _expect_bool(value: Any, location: str) -> bool:
    if not isinstance(value, bool):
        _fail("expected_boolean", location)
    return value


def _expect_int(value: Any, location: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("expected_integer", location)
    if not minimum <= value <= maximum:
        _fail("integer_out_of_range", location)
    return value


def _expect_enum(value: Any, allowed: Iterable[str], location: str) -> str:
    string = _expect_string(value, location)
    if string not in set(allowed):
        _fail("unknown_controlled_value", location)
    return string


def _expect_id(value: Any, location: str) -> str:
    identifier = _expect_string(value, location)
    if len(identifier.encode("utf-8")) > 64 or not ID_RE.fullmatch(identifier):
        _fail("invalid_pseudonymous_id", location)
    return identifier


def _expect_digest(value: Any, location: str) -> str:
    digest = _expect_string(value, location)
    if not DIGEST_RE.fullmatch(digest):
        _fail("invalid_sha256", location)
    return digest


def _parse_timestamp(value: Any, location: str) -> dt.datetime:
    timestamp = _expect_string(value, location)
    if not TIMESTAMP_RE.fullmatch(timestamp):
        _fail("invalid_utc_timestamp", location)
    try:
        return dt.datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=dt.timezone.utc
        )
    except ValueError:
        _fail("invalid_utc_timestamp", location)


def _parse_date(value: Any, location: str) -> dt.date:
    date = _expect_string(value, location)
    if not DATE_RE.fullmatch(date):
        _fail("invalid_date", location)
    try:
        return dt.datetime.strptime(date, "%Y-%m-%d").date()
    except ValueError:
        _fail("invalid_date", location)


def _expect_sorted_unique_strings(
    value: Any, allowed: Iterable[str], location: str, *, nonempty: bool
) -> list[str]:
    if not isinstance(value, list):
        _fail("expected_array", location)
    if nonempty and not value:
        _fail("empty_controlled_set", location)
    strings = [
        _expect_enum(item, allowed, f"{location}/{index}")
        for index, item in enumerate(value)
    ]
    if len(strings) != len(set(strings)):
        _fail("duplicate_controlled_value", location)
    if strings != sorted(strings, key=lambda item: item.encode("utf-8")):
        _fail("noncanonical_controlled_set_order", location)
    return strings


def _contains_pending(value: Any) -> bool:
    if value == "PENDING":
        return True
    if isinstance(value, list):
        return any(_contains_pending(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_pending(item) for item in value.values())
    return False


def _validate_controlled_values(controlled: Any) -> Mapping[str, Any]:
    values = _expect_keys(controlled, CONTROLLED_KEYS, "$/controlled_values")
    for key, expected in CORE_CONTROLLED_VALUES.items():
        if values[key] != expected:
            _fail("governing_controlled_values_changed", f"$/controlled_values/{key}")

    simple_lists = CONTROLLED_KEYS - {
        "classification_reason_codes",
        "role_reason_codes",
        "role_scope_categories",
    }
    for key in simple_lists:
        array = values[key]
        if not isinstance(array, list) or not array:
            _fail("invalid_controlled_vocabulary", f"$/controlled_values/{key}")
        for item in array:
            _expect_string(item, f"$/controlled_values/{key}")
        if len(array) != len(set(array)):
            _fail("duplicate_controlled_value", f"$/controlled_values/{key}")
        if array != sorted(array, key=lambda item: item.encode("utf-8")):
            _fail("noncanonical_controlled_set_order", f"$/controlled_values/{key}")

    classification_reasons = _expect_keys(
        values["classification_reason_codes"],
        set(CORE_CONTROLLED_VALUES["classifications"]),
        "$/controlled_values/classification_reason_codes",
    )
    role_reasons = _expect_keys(
        values["role_reason_codes"],
        set(CORE_CONTROLLED_VALUES["role_decisions"]),
        "$/controlled_values/role_reason_codes",
    )
    role_scopes = _expect_keys(
        values["role_scope_categories"],
        set(EXPECTED_SAMPLE["segment_slots"]),
        "$/controlled_values/role_scope_categories",
    )
    for group_name, group in (
        ("classification_reason_codes", classification_reasons),
        ("role_reason_codes", role_reasons),
        ("role_scope_categories", role_scopes),
    ):
        for key, array in group.items():
            if not isinstance(array, list) or not array:
                _fail(
                    "invalid_controlled_vocabulary",
                    f"$/controlled_values/{group_name}/{key}",
                )
            if array != sorted(set(array), key=lambda item: item.encode("utf-8")):
                _fail(
                    "noncanonical_controlled_set_order",
                    f"$/controlled_values/{group_name}/{key}",
                )
    if _contains_pending(values):
        _fail("pending_controlled_value", "$/controlled_values")
    return values


def ratification_blockers(profile: Mapping[str, Any]) -> list[str]:
    """Return stable field names that block live DV-01 record use."""

    ratification = profile.get("ratification")
    if not isinstance(ratification, dict):
        return ["ratification"]
    blockers = []
    required_scalar = (
        "approved_at_utc",
        "approved_by",
        "consent_version",
        "consent_sha256",
        "encrypted_storage_system_id",
        "retention_policy_id",
        "retention_deadline",
        "withdrawal_policy_id",
        "withdrawal_deadline",
        "resolver",
        "nonresponse_cadence_id",
        "recruitment_message_sha256",
        "role_rubric_sha256",
        "legal_privacy_review_id",
        "private_artifact_transfer_id",
        "early_stop_approver",
    )
    for field in required_scalar:
        if not ratification.get(field):
            blockers.append(f"ratification.{field}")
    for field in (
        "identity_accessors",
        "recruiters",
        "interviewers",
        "role_assessors",
        "deletion_verifiers",
        "privacy_safety_verifiers",
        "classifiers",
        "sourcing_channels",
    ):
        if not ratification.get(field):
            blockers.append(f"ratification.{field}")
    if ratification.get("recording_permitted") is None:
        blockers.append("ratification.recording_permitted")
    if ratification.get("recording_permitted") and not ratification.get(
        "recording_accessors"
    ):
        blockers.append("ratification.recording_accessors")
    for field in (
        "pilot_evidence_interpretation_approved",
        "controlled_vocabulary_approved",
    ):
        if ratification.get(field) is not True:
            blockers.append(f"ratification.{field}")
    if profile.get("status") != "ratified":
        blockers.append("status")
    protocol_version = profile.get("protocol_version")
    if not isinstance(protocol_version, str) or protocol_version.endswith("-draft"):
        blockers.append("protocol_version")
    return sorted(set(blockers), key=lambda item: item.encode("utf-8"))


def validate_policy(profile: Any, *, live: bool) -> None:
    """Validate the machine-readable policy and optionally require ratification."""

    mapping = _expect_keys(profile, PROFILE_KEYS, "$")
    if (
        mapping["schema"] != "inferspec.dv01-protocol-profile"
        or mapping["schema_version"] != 0
    ):
        _fail("unsupported_policy_schema")
    _expect_string(mapping["protocol_version"], "$/protocol_version")
    _expect_enum(mapping["status"], ("draft", "ratified"), "$/status")
    if mapping["sample"] != EXPECTED_SAMPLE:
        _fail("governing_sample_policy_changed", "$/sample")
    if mapping["decision_policy"] != EXPECTED_DECISION_POLICY:
        _fail("governing_decision_policy_changed", "$/decision_policy")
    if mapping["operational_rules"] != EXPECTED_OPERATIONAL_RULES:
        _fail("governing_operational_rules_changed", "$/operational_rules")
    _validate_controlled_values(mapping["controlled_values"])
    ratification = _expect_keys(
        mapping["ratification"], RATIFICATION_KEYS, "$/ratification"
    )

    for field in (
        "identity_accessors",
        "recording_accessors",
        "recruiters",
        "interviewers",
        "role_assessors",
        "deletion_verifiers",
        "privacy_safety_verifiers",
        "classifiers",
        "sourcing_channels",
    ):
        value = ratification[field]
        if not isinstance(value, list):
            _fail("expected_array", f"$/ratification/{field}")
        if len(value) != len(set(value)):
            _fail("duplicate_ratification_value", f"$/ratification/{field}")
        if value != sorted(value, key=lambda item: str(item).encode("utf-8")):
            _fail("noncanonical_ratification_order", f"$/ratification/{field}")
        for item in value:
            _expect_id(item, f"$/ratification/{field}")
    if ratification["recording_permitted"] is not None:
        _expect_bool(
            ratification["recording_permitted"], "$/ratification/recording_permitted"
        )
    for field in (
        "pilot_evidence_interpretation_approved",
        "controlled_vocabulary_approved",
    ):
        _expect_bool(ratification[field], f"$/ratification/{field}")
    for field in ("consent_sha256", "recruitment_message_sha256", "role_rubric_sha256"):
        if ratification[field] is not None:
            _expect_digest(ratification[field], f"$/ratification/{field}")
    if ratification["approved_at_utc"] is not None:
        _parse_timestamp(
            ratification["approved_at_utc"], "$/ratification/approved_at_utc"
        )
    for field in ("withdrawal_deadline", "retention_deadline"):
        if ratification[field] is not None:
            _parse_date(ratification[field], f"$/ratification/{field}")
    scalar_ids = (
        "approved_by",
        "consent_version",
        "encrypted_storage_system_id",
        "retention_policy_id",
        "withdrawal_policy_id",
        "resolver",
        "early_stop_approver",
        "nonresponse_cadence_id",
        "legal_privacy_review_id",
        "private_artifact_transfer_id",
    )
    for field in scalar_ids:
        if ratification[field] is not None:
            _expect_id(ratification[field], f"$/ratification/{field}")

    if live:
        blockers = ratification_blockers(mapping)
        if blockers:
            _fail("policy_not_ratified", f"$/{blockers[0].replace('.', '/')}")
        if _parse_date(
            ratification["retention_deadline"],
            "$/ratification/retention_deadline",
        ) < _parse_date(
            ratification["withdrawal_deadline"],
            "$/ratification/withdrawal_deadline",
        ):
            _fail("ratified_retention_precedes_withdrawal_deadline")
        classifiers = ratification["classifiers"]
        if len(classifiers) != 2:
            _fail("exactly_two_classifiers_required", "$/ratification/classifiers")
        if ratification["resolver"] in classifiers:
            _fail("resolver_must_be_independent", "$/ratification/resolver")
        decision_actors = set(classifiers) | {ratification["resolver"]}
        outcome_aware_actors = (
            set(ratification["identity_accessors"])
            | set(ratification["recruiters"])
            | set(ratification["interviewers"])
            | set(ratification["role_assessors"])
            | set(ratification["recording_accessors"])
            | set(ratification["deletion_verifiers"])
            | set(ratification["privacy_safety_verifiers"])
        )
        if decision_actors & outcome_aware_actors:
            _fail("classifier_must_be_incident_blind", "$/ratification/classifiers")
        if (
            ratification["early_stop_approver"]
            in decision_actors | outcome_aware_actors
        ):
            _fail(
                "early_stop_approver_must_be_independent",
                "$/ratification/early_stop_approver",
            )
        if ratification["early_stop_approver"] in set(
            ratification["privacy_safety_verifiers"]
        ):
            _fail(
                "privacy_verifier_must_be_independent_of_early_stop_approver",
                "$/ratification/privacy_safety_verifiers",
            )
        if (
            ratification["recording_permitted"] is False
            and ratification["recording_accessors"]
        ):
            _fail(
                "recording_accessors_without_recording",
                "$/ratification/recording_accessors",
            )
        if _contains_pending(mapping):
            _fail("pending_value_in_live_policy")


def validate_role_decision(record: Any, profile: Mapping[str, Any]) -> None:
    """Validate the incident-blind role eligibility decision."""

    validate_policy(profile, live=True)
    value = _expect_keys(record, ROLE_DECISION_KEYS, "$")
    if (
        value["schema"] != "inferspec.dv01-role-decision"
        or value["schema_version"] != 0
    ):
        _fail("unsupported_role_decision_schema")
    if value["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    for field in ("trial_id", "candidate_id", "interview_id", "slot_id", "assessor_id"):
        _expect_id(value[field], f"$/{field}")
    if value["assessor_id"] not in profile["ratification"]["role_assessors"]:
        _fail("unauthorized_role_assessor", "$/assessor_id")
    segment = _expect_enum(
        value["segment"], EXPECTED_SAMPLE["segment_slots"], "$/segment"
    )
    controlled = profile["controlled_values"]
    decision = _expect_enum(
        value["decision"], controlled["role_decisions"], "$/decision"
    )
    _expect_enum(
        value["reason_code"], controlled["role_reason_codes"][decision], "$/reason_code"
    )
    _expect_enum(
        value["role_scope_category"],
        controlled["role_scope_categories"][segment],
        "$/role_scope_category",
    )
    responsibility = _expect_bool(
        value["release_or_runtime_decision_responsibility"],
        "$/release_or_runtime_decision_responsibility",
    )
    question_completed = _parse_timestamp(
        value["question_1_completed_at"], "$/question_1_completed_at"
    )
    decided = _parse_timestamp(value["decision_at"], "$/decision_at")
    if decided < question_completed:
        _fail("role_decision_before_question_completed", "$/decision_at")
    incident_started = value["incident_questions_started_at"]
    if decision == "qualified":
        if not responsibility:
            _fail("qualified_role_requires_decision_responsibility")
        if incident_started is not None:
            started = _parse_timestamp(
                incident_started, "$/incident_questions_started_at"
            )
            if decided >= started:
                _fail(
                    "role_decision_not_frozen_before_incident_questions",
                    "$/decision_at",
                )
    else:
        if responsibility:
            _fail("excluded_role_has_decision_responsibility")
        if incident_started is not None:
            _fail("excluded_role_must_not_start_incident_questions")


def validate_interview(record: Any, profile: Mapping[str, Any]) -> None:
    """Validate one included, consent-valid pseudonymous interview record."""

    validate_policy(profile, live=True)
    value = _expect_keys(record, INTERVIEW_KEYS, "$")
    if (
        value["schema"] != "inferspec.dv01-interview-record"
        or value["schema_version"] != 0
    ):
        _fail("unsupported_interview_schema")
    if value["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    for field in ("trial_id", "interview_id", "candidate_id"):
        _expect_id(value[field], f"$/{field}")
    _expect_digest(value["role_decision_sha256"], "$/role_decision_sha256")
    segment = _expect_enum(
        value["segment"], EXPECTED_SAMPLE["segment_slots"], "$/segment"
    )
    controlled = profile["controlled_values"]

    administration = _expect_keys(
        value["administration"], ADMINISTRATION_KEYS, "$/administration"
    )
    _expect_enum(
        administration["interview_date_band"],
        controlled["date_bands"],
        "$/administration/interview_date_band",
    )
    interview_completed = _parse_timestamp(
        administration["completed_at_utc"], "$/administration/completed_at_utc"
    )
    interviewer_id = _expect_id(
        administration["interviewer_id"], "$/administration/interviewer_id"
    )
    if interviewer_id not in profile["ratification"]["interviewers"]:
        _fail("unauthorized_interviewer", "$/administration/interviewer_id")
    _expect_int(
        administration["duration_minutes"], "$/administration/duration_minutes", 1, 480
    )
    _expect_enum(
        administration["role_scope_category"],
        controlled["role_scope_categories"][segment],
        "$/administration/role_scope_category",
    )
    if not _expect_bool(
        administration["release_or_runtime_decision_responsibility"],
        "$/administration/release_or_runtime_decision_responsibility",
    ):
        _fail("included_interview_requires_role_responsibility")

    consent = _expect_keys(value["consent"], CONSENT_KEYS, "$/consent")
    if consent["consent_version"] != profile["ratification"]["consent_version"]:
        _fail("consent_version_mismatch", "$/consent/consent_version")
    _expect_digest(consent["consent_sha256"], "$/consent/consent_sha256")
    if consent["consent_sha256"] != profile["ratification"]["consent_sha256"]:
        _fail("consent_digest_mismatch", "$/consent/consent_sha256")
    consent_collected = _parse_timestamp(
        consent["collected_at_utc"], "$/consent/collected_at_utc"
    )
    if interview_completed < consent_collected:
        _fail("interview_completed_before_consent", "$/administration/completed_at_utc")
    required_consent = (
        "collected_before_incident_questions",
        "notes",
        "pseudonymous_private_storage",
        "anonymized_aggregation",
        "withdrawal_right_acknowledged",
    )
    for field in required_consent:
        if not _expect_bool(consent[field], f"$/consent/{field}"):
            _fail("required_consent_missing", f"$/consent/{field}")
    for field in ("recording", "follow_up", "private_pilot_discussion", "direct_quote"):
        _expect_bool(consent[field], f"$/consent/{field}")
    if consent["recording"] and not profile["ratification"]["recording_permitted"]:
        _fail("recording_not_permitted", "$/consent/recording")
    _expect_enum(
        consent["confidentiality_level"],
        controlled["confidentiality_levels"],
        "$/consent/confidentiality_level",
    )
    withdrawal = _parse_date(
        consent["withdrawal_deadline"], "$/consent/withdrawal_deadline"
    )
    retention = _parse_date(
        consent["retention_deadline"], "$/consent/retention_deadline"
    )
    if retention < withdrawal:
        _fail("retention_precedes_withdrawal_deadline", "$/consent/retention_deadline")
    if consent["withdrawal_deadline"] != profile["ratification"]["withdrawal_deadline"]:
        _fail("withdrawal_deadline_mismatch", "$/consent/withdrawal_deadline")
    if consent["retention_deadline"] != profile["ratification"]["retention_deadline"]:
        _fail("retention_deadline_mismatch", "$/consent/retention_deadline")

    incident = _expect_keys(value["incident"], INCIDENT_KEYS, "$/incident")
    occurred = _expect_bool(
        incident["occurred_in_previous_12_months"],
        "$/incident/occurred_in_previous_12_months",
    )
    date_band = _expect_enum(
        incident["date_band"], controlled["date_bands"], "$/incident/date_band"
    )
    if occurred and date_band in ("none_reported", "older_than_12_months"):
        _fail("incident_time_state_inconsistent", "$/incident/date_band")
    if not occurred and date_band not in (
        "none_reported",
        "older_than_12_months",
        "unknown",
    ):
        _fail("incident_time_state_inconsistent", "$/incident/date_band")
    _expect_enum(
        incident["change_trigger_category"],
        controlled["change_trigger_categories"],
        "$/incident/change_trigger_category",
    )
    outcome = _expect_enum(
        incident["observed_outcome_category"],
        controlled["observed_outcome_categories"],
        "$/incident/observed_outcome_category",
    )
    _expect_enum(
        incident["affected_boundary"],
        controlled["affected_boundaries"],
        "$/incident/affected_boundary",
    )
    _expect_enum(
        incident["qualifying_family_candidate"],
        controlled["qualifying_families"],
        "$/incident/qualifying_family_candidate",
    )
    _expect_enum(
        incident["discovery_channel"],
        controlled["discovery_channels"],
        "$/incident/discovery_channel",
    )
    _expect_enum(
        incident["current_workflow_category"],
        controlled["workflow_categories"],
        "$/incident/current_workflow_category",
    )
    _expect_sorted_unique_strings(
        incident["tools_used_categories"],
        controlled["tools_used_categories"],
        "$/incident/tools_used_categories",
        nonempty=True,
    )
    _expect_sorted_unique_strings(
        incident["disabled_pinned_rebuilt_or_rolled_back_categories"],
        controlled["remediation_categories"],
        "$/incident/disabled_pinned_rebuilt_or_rolled_back_categories",
        nonempty=True,
    )
    _expect_enum(
        incident["accepted_evidence_category"],
        controlled["accepted_evidence_categories"],
        "$/incident/accepted_evidence_category",
    )
    _expect_enum(
        incident["missing_prevention_check_category"],
        controlled["missing_prevention_check_categories"],
        "$/incident/missing_prevention_check_category",
    )
    for field in (
        "reproduction_effort_band",
        "localization_effort_band",
        "hands_on_diagnosis_effort_band",
        "elapsed_wait_time_band",
        "machine_execution_time_band",
    ):
        _expect_enum(incident[field], controlled["effort_bands"], f"$/incident/{field}")
    _expect_enum(
        incident["people_involved_band"],
        controlled["people_involved_bands"],
        "$/incident/people_involved_band",
    )
    _expect_enum(
        incident["false_leads_count_band"],
        controlled["false_leads_count_bands"],
        "$/incident/false_leads_count_band",
    )
    performance_only = _expect_bool(
        incident["performance_only"], "$/incident/performance_only"
    )
    if performance_only != (outcome == "performance_only"):
        _fail("performance_only_state_inconsistent", "$/incident/performance_only")
    _expect_bool(
        incident["release_or_upgrade_decision_changed"],
        "$/incident/release_or_upgrade_decision_changed",
    )
    _expect_enum(
        incident["artifact_sharing_constraint_category"],
        controlled["artifact_sharing_constraint_categories"],
        "$/incident/artifact_sharing_constraint_category",
    )

    exploratory = _expect_keys(
        value["exploratory_performance_incident"],
        EXPLORATORY_KEYS,
        "$/exploratory_performance_incident",
    )
    exploratory_reported = _expect_bool(
        exploratory["reported"], "$/exploratory_performance_incident/reported"
    )
    exploratory_change = _expect_enum(
        exploratory["change_trigger_category"],
        controlled["change_trigger_categories"],
        "$/exploratory_performance_incident/change_trigger_category",
    )
    exploratory_outcome = _expect_enum(
        exploratory["observed_outcome_category"],
        controlled["observed_outcome_categories"],
        "$/exploratory_performance_incident/observed_outcome_category",
    )
    exploratory_effort = _expect_enum(
        exploratory["hands_on_diagnosis_effort_band"],
        controlled["effort_bands"],
        "$/exploratory_performance_incident/hands_on_diagnosis_effort_band",
    )
    if exploratory_reported:
        if (
            exploratory_outcome != "performance_only"
            or exploratory_change == "none_reported"
        ):
            _fail("exploratory_performance_state_inconsistent")
    elif (exploratory_change, exploratory_outcome, exploratory_effort) != (
        "none_reported",
        "none_reported",
        "unknown",
    ):
        _fail("exploratory_performance_state_inconsistent")

    _expect_sorted_unique_strings(
        value["requested_value_categories"],
        controlled["requested_value_categories"],
        "$/requested_value_categories",
        nonempty=True,
    )
    _validate_pilot(value["pilot"], consent, controlled)
    redaction = _expect_keys(
        value["redaction_review"], REDACTION_KEYS, "$/redaction_review"
    )
    if _expect_bool(
        redaction["contains_direct_identifier"],
        "$/redaction_review/contains_direct_identifier",
    ):
        _fail("direct_identifier_present")
    if _expect_bool(
        redaction["contains_secret_or_customer_data"],
        "$/redaction_review/contains_secret_or_customer_data",
    ):
        _fail("secret_or_customer_data_present")
    if not _expect_bool(
        redaction["safe_for_private_pseudonymous_export"],
        "$/redaction_review/safe_for_private_pseudonymous_export",
    ):
        _fail("redaction_review_not_approved")
    if _contains_pending(value):
        _fail("pending_value_in_live_record")


def _validate_pilot(
    pilot_value: Any, consent: Mapping[str, Any], controlled: Mapping[str, Any]
) -> None:
    pilot = _expect_keys(pilot_value, PILOT_KEYS, "$/pilot")
    level = _expect_enum(
        pilot["evidence_level"],
        controlled["pilot_evidence_levels"],
        "$/pilot/evidence_level",
    )
    bool_fields = (
        "historical_case_exists",
        "participant_controls_or_can_authorize_case",
        "case_can_be_shared_publicly",
        "case_can_be_used_privately",
        "concrete_follow_up_committed",
    )
    state = {
        field: _expect_bool(pilot[field], f"$/pilot/{field}") for field in bool_fields
    }
    case_reference = pilot["case_reference_id"]
    if case_reference is not None:
        _expect_id(case_reference, "$/pilot/case_reference_id")
    sharing = _expect_enum(
        pilot["sharing_conditions_category"],
        controlled["sharing_conditions_categories"],
        "$/pilot/sharing_conditions_category",
    )

    if level in ("none", "interest_only"):
        if case_reference is not None or any(state.values()) or sharing != "none":
            _fail("pilot_state_inconsistent")
    elif level == "concrete_case_no_authority":
        if (
            case_reference is None
            or not state["historical_case_exists"]
            or state["participant_controls_or_can_authorize_case"]
            or state["case_can_be_shared_publicly"]
            or state["case_can_be_used_privately"]
            or state["concrete_follow_up_committed"]
            or sharing != "permission_not_obtained"
        ):
            _fail("pilot_state_inconsistent")
    elif level == "concrete_case_authorized":
        if (
            case_reference is None
            or not state["historical_case_exists"]
            or not state["participant_controls_or_can_authorize_case"]
            or not state["case_can_be_used_privately"]
            or not state["concrete_follow_up_committed"]
            or not consent["private_pilot_discussion"]
            or sharing != "approved_private_transfer_required"
        ):
            _fail("pilot_state_inconsistent")


def project_packet(record: Mapping[str, Any]) -> dict[str, Any]:
    """Create the exact pilot-blind packet projection for independent review."""

    incident = record["incident"]
    return {
        "schema": "inferspec.dv01-classification-packet",
        "schema_version": 0,
        "protocol_version": record["protocol_version"],
        "interview_id": record["interview_id"],
        "source_record_sha256": sha256_canonical(record),
        "incident": {
            "occurred_in_previous_12_months": incident[
                "occurred_in_previous_12_months"
            ],
            "change_trigger_category": incident["change_trigger_category"],
            "observed_outcome_category": incident["observed_outcome_category"],
            "affected_boundary": incident["affected_boundary"],
            "performance_only": incident["performance_only"],
        },
    }


def validate_packet(
    packet: Any, source_record: Mapping[str, Any], profile: Mapping[str, Any]
) -> None:
    """Validate a packet and its exact source-record projection."""

    validate_interview(source_record, profile)
    value = _expect_keys(packet, PACKET_KEYS, "$")
    if (
        value["schema"] != "inferspec.dv01-classification-packet"
        or value["schema_version"] != 0
    ):
        _fail("unsupported_packet_schema")
    _expect_keys(value["incident"], PACKET_INCIDENT_KEYS, "$/incident")
    if value != project_packet(source_record):
        _fail("classification_packet_projection_mismatch")


QUALIFYING_OUTCOMES = {
    "conversion_or_representation": {"conversion_mismatch"},
    "runtime_math_or_backend_correctness": {
        "incorrect_output",
        "nonfinite_or_numeric_corruption",
    },
    "state_or_sequence_isolation": {
        "cross_request_contamination",
        "sequence_or_cache_corruption",
        "state_leakage",
    },
}
QUALIFYING_CHANGE_TRIGGERS = {
    "artifact_or_weight_change",
    "compiler_or_kernel_change",
    "configuration_change",
    "conversion_or_quantization_change",
    "driver_or_os_change",
    "hardware_change",
    "multiple_qualifying_changes",
    "runtime_upgrade",
}


def validate_classification_decision(
    decision_value: Any, packet: Mapping[str, Any], profile: Mapping[str, Any]
) -> None:
    """Validate one reviewer decision without access to pilot evidence."""

    validate_policy(profile, live=True)
    decision = _expect_keys(decision_value, DECISION_KEYS, "$")
    if (
        decision["schema"] != "inferspec.dv01-classification-decision"
        or decision["schema_version"] != 0
    ):
        _fail("unsupported_classification_decision_schema")
    if decision["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    _expect_digest(decision["packet_sha256"], "$/packet_sha256")
    if decision["packet_sha256"] != sha256_canonical(packet):
        _fail("packet_digest_mismatch", "$/packet_sha256")
    reviewer = _expect_id(decision["reviewer_id"], "$/reviewer_id")
    if reviewer not in profile["ratification"]["classifiers"]:
        _fail("unauthorized_classifier", "$/reviewer_id")
    controlled = profile["controlled_values"]
    classification = _expect_enum(
        decision["classification"], controlled["classifications"], "$/classification"
    )
    _parse_timestamp(decision["decided_at_utc"], "$/decided_at_utc")
    reason = _expect_enum(
        decision["reason_code"],
        controlled["classification_reason_codes"][classification],
        "$/reason_code",
    )
    family = decision["qualifying_family"]
    if classification == "qualifying":
        family = _expect_enum(
            family, controlled["qualifying_families"], "$/qualifying_family"
        )
        _validate_qualifying_packet(packet, family)
        if reason != "meets_all_qualification_criteria":
            _fail("invalid_qualifying_reason", "$/reason_code")
    elif family is not None:
        _fail("nonqualifying_family_must_be_null", "$/qualifying_family")
    if classification == "nonqualifying":
        _validate_nonqualifying_reason(packet, reason)
    elif classification == "ambiguous":
        _validate_ambiguous_packet(packet, reason, allow_disagreement=False)


def _validate_qualifying_packet(packet: Mapping[str, Any], family: str) -> None:
    incident = packet["incident"]
    if not incident["occurred_in_previous_12_months"]:
        _fail("qualifying_incident_outside_time_window")
    if incident["performance_only"]:
        _fail("performance_only_incident_cannot_qualify")
    if incident["change_trigger_category"] not in QUALIFYING_CHANGE_TRIGGERS:
        _fail("qualifying_incident_missing_change_trigger")
    if incident["affected_boundary"] != family:
        _fail("qualifying_family_boundary_mismatch")
    if incident["observed_outcome_category"] not in QUALIFYING_OUTCOMES[family]:
        _fail("qualifying_family_outcome_mismatch")


def _mechanical_qualifying_families(packet: Mapping[str, Any]) -> list[str]:
    incident = packet["incident"]
    if (
        not incident["occurred_in_previous_12_months"]
        or incident["performance_only"]
        or incident["change_trigger_category"] not in QUALIFYING_CHANGE_TRIGGERS
    ):
        return []
    return [
        family
        for family, outcomes in QUALIFYING_OUTCOMES.items()
        if incident["affected_boundary"] == family
        and incident["observed_outcome_category"] in outcomes
    ]


def _validate_nonqualifying_reason(packet: Mapping[str, Any], reason: str) -> None:
    incident = packet["incident"]
    if _mechanical_qualifying_families(packet):
        _fail("mechanically_qualifying_packet_marked_nonqualifying")
    reason_matches = {
        "outside_12_month_window": not incident["occurred_in_previous_12_months"],
        "performance_only": incident["performance_only"],
        "no_qualifying_change_trigger": incident["change_trigger_category"]
        not in QUALIFYING_CHANGE_TRIGGERS,
        "expected_variation": incident["observed_outcome_category"]
        == "expected_numerical_variation",
        "outcome_outside_initial_wedge": incident["observed_outcome_category"]
        not in QUALIFYING_OUTCOMES.get(incident["affected_boundary"], set()),
    }
    if not reason_matches.get(reason, False):
        _fail("nonqualifying_reason_not_supported", "$/reason_code")


def _validate_ambiguous_packet(
    packet: Mapping[str, Any], reason: str, *, allow_disagreement: bool
) -> None:
    if _mechanical_qualifying_families(packet):
        _fail("mechanically_qualifying_packet_marked_ambiguous")
    if reason == "reviewer_disagreement_unresolved" and not allow_disagreement:
        _fail("individual_reviewer_cannot_assert_disagreement", "$/reason_code")
    incident = packet["incident"]
    indeterminate = (
        incident["occurred_in_previous_12_months"]
        and not incident["performance_only"]
        and (
            incident["change_trigger_category"] in {"other", "unknown"}
            or incident["observed_outcome_category"] in {"other", "unknown"}
            or incident["affected_boundary"] == "unknown"
        )
    )
    if not indeterminate:
        _fail("ambiguous_reason_not_supported", "$/reason_code")


def resolve_classification(
    packet: Mapping[str, Any],
    decision_values: Sequence[Mapping[str, Any]],
    resolution_value: Optional[Mapping[str, Any]],
    profile: Mapping[str, Any],
) -> FinalClassification:
    """Resolve exactly two decisions under the frozen disagreement table."""

    if len(decision_values) != 2:
        _fail("exactly_two_decisions_required")
    decisions = sorted(
        decision_values,
        key=lambda item: str(item.get("reviewer_id", "")).encode("utf-8"),
    )
    for decision in decisions:
        validate_classification_decision(decision, packet, profile)
    if decisions[0]["reviewer_id"] == decisions[1]["reviewer_id"]:
        _fail("reviewers_must_be_distinct")
    first_result = (decisions[0]["classification"], decisions[0]["qualifying_family"])
    second_result = (decisions[1]["classification"], decisions[1]["qualifying_family"])
    if first_result == second_result:
        if resolution_value is not None:
            _fail("agreement_cannot_be_overridden")
        return FinalClassification(*first_result)
    if resolution_value is None:
        _fail("disagreement_requires_resolution")

    resolution = _expect_keys(resolution_value, RESOLUTION_KEYS, "$")
    if (
        resolution["schema"] != "inferspec.dv01-classification-resolution"
        or resolution["schema_version"] != 0
    ):
        _fail("unsupported_classification_resolution_schema")
    if resolution["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    if resolution["packet_sha256"] != sha256_canonical(packet):
        _fail("packet_digest_mismatch", "$/packet_sha256")
    if resolution["reviewer_1_decision_sha256"] != sha256_canonical(decisions[0]):
        _fail("reviewer_decision_digest_mismatch", "$/reviewer_1_decision_sha256")
    if resolution["reviewer_2_decision_sha256"] != sha256_canonical(decisions[1]):
        _fail("reviewer_decision_digest_mismatch", "$/reviewer_2_decision_sha256")
    _parse_timestamp(resolution["resolved_at_utc"], "$/resolved_at_utc")
    resolver = _expect_id(resolution["resolver_id"], "$/resolver_id")
    if resolver != profile["ratification"]["resolver"] or resolver in {
        decisions[0]["reviewer_id"],
        decisions[1]["reviewer_id"],
    }:
        _fail("unauthorized_or_nonindependent_resolver", "$/resolver_id")
    controlled = profile["controlled_values"]
    classification = _expect_enum(
        resolution["classification"], controlled["classifications"], "$/classification"
    )
    reason = _expect_enum(
        resolution["reason_code"],
        controlled["classification_reason_codes"][classification],
        "$/reason_code",
    )
    family = resolution["qualifying_family"]
    if classification == "qualifying":
        family = _expect_enum(
            family, controlled["qualifying_families"], "$/qualifying_family"
        )
        _validate_qualifying_packet(packet, family)
    elif family is not None:
        _fail("nonqualifying_family_must_be_null", "$/qualifying_family")
    if classification == "nonqualifying":
        _validate_nonqualifying_reason(packet, reason)
    elif classification == "ambiguous":
        _validate_ambiguous_packet(packet, reason, allow_disagreement=True)
    return FinalClassification(classification, family)


def validate_roster(
    rows: Sequence[Mapping[str, str]], profile: Mapping[str, Any]
) -> None:
    """Validate the frozen static candidate roster and ordered alternates."""

    validate_policy(profile, live=True)
    if not rows:
        _fail("empty_candidate_roster")
    seen_candidates = set()
    by_slot: dict[str, list[tuple[int, Mapping[str, str]]]] = defaultdict(list)
    channels = set(profile["ratification"]["sourcing_channels"])
    prior_knowledge = profile["controlled_values"][
        "selector_prior_knowledge_categories"
    ]
    for row_number, row in enumerate(rows, start=2):
        location = f"$/{row_number}"
        if set(row) != set(ROSTER_HEADER):
            _fail("candidate_roster_header_mismatch", location)
        candidate = _expect_id(row["candidate_id"], f"{location}/candidate_id")
        if candidate in seen_candidates:
            _fail("duplicate_candidate_id", f"{location}/candidate_id")
        seen_candidates.add(candidate)
        slot = _expect_id(row["slot_id"], f"{location}/slot_id")
        _expect_enum(
            row["segment"], EXPECTED_SAMPLE["segment_slots"], f"{location}/segment"
        )
        if row["sourcing_channel"] not in channels:
            _fail("unratified_sourcing_channel", f"{location}/sourcing_channel")
        try:
            rank = int(row["ordered_rank_within_slot"], 10)
        except (TypeError, ValueError):
            _fail("invalid_candidate_rank", f"{location}/ordered_rank_within_slot")
        if rank < 0 or str(rank) != row["ordered_rank_within_slot"]:
            _fail("invalid_candidate_rank", f"{location}/ordered_rank_within_slot")
        _parse_timestamp(row["prelisted_at"], f"{location}/prelisted_at")
        if row["known_relevant_public_issue_author"] not in ("false", "true"):
            _fail(
                "invalid_csv_boolean", f"{location}/known_relevant_public_issue_author"
            )
        _expect_id(
            row["organization_cluster_id"], f"{location}/organization_cluster_id"
        )
        _expect_id(
            row["engine_project_cluster_id"], f"{location}/engine_project_cluster_id"
        )
        selector_knowledge = _expect_enum(
            row["selector_prior_knowledge"],
            prior_knowledge,
            f"{location}/selector_prior_knowledge",
        )
        if selector_knowledge in {"known_private_incident", "unknown"}:
            _fail(
                "incident_informed_threshold_candidate",
                f"{location}/selector_prior_knowledge",
            )
        if rank == 0 and (row["known_relevant_public_issue_author"] == "true") != (
            selector_knowledge == "known_public_incident"
        ):
            _fail(
                "public_issue_author_knowledge_mismatch",
                f"{location}/selector_prior_knowledge",
            )
        if row["selector_prior_knowledge_attested"] != "true":
            _fail(
                "selector_prior_knowledge_not_attested",
                f"{location}/selector_prior_knowledge_attested",
            )
        by_slot[slot].append((rank, row))

    segment_slot_counts: Counter[str] = Counter()
    if len(by_slot) != EXPECTED_DECISION_POLICY["included_denominator"]:
        _fail("wrong_candidate_slot_count")
    for slot, ranked_rows in by_slot.items():
        del slot
        ranked_rows.sort(key=lambda item: item[0])
        ranks = [rank for rank, _ in ranked_rows]
        if ranks != list(range(len(ranks))):
            _fail("candidate_rank_not_contiguous")
        segments = {row["segment"] for _, row in ranked_rows}
        row_channels = {row["sourcing_channel"] for _, row in ranked_rows}
        if len(segments) != 1:
            _fail("candidate_slot_segment_changed")
        if len(row_channels) != 1:
            _fail("candidate_slot_channel_changed")
        segment_slot_counts[next(iter(segments))] += 1
    if dict(segment_slot_counts) != EXPECTED_SAMPLE["segment_slots"]:
        _fail("candidate_segment_slot_quota_mismatch")
    primary_rows = [row for rows in by_slot.values() for rank, row in rows if rank == 0]
    if (
        sum(row["known_relevant_public_issue_author"] == "true" for row in primary_rows)
        > EXPECTED_SAMPLE["maximum_known_relevant_public_issue_authors"]
    ):
        _fail("public_issue_author_roster_cap_exceeded")


def _roster_projection(row: Mapping[str, str]) -> dict[str, Any]:
    return {
        "candidate_id": row["candidate_id"],
        "slot_id": row["slot_id"],
        "segment": row["segment"],
        "sourcing_channel": row["sourcing_channel"],
        "ordered_rank_within_slot": int(row["ordered_rank_within_slot"], 10),
        "prelisted_at": row["prelisted_at"],
        "known_relevant_public_issue_author": row["known_relevant_public_issue_author"]
        == "true",
        "organization_cluster_id": row["organization_cluster_id"],
        "engine_project_cluster_id": row["engine_project_cluster_id"],
        "selector_prior_knowledge": row["selector_prior_knowledge"],
        "selector_prior_knowledge_attested": row["selector_prior_knowledge_attested"]
        == "true",
    }


def static_roster_digest(rows: Sequence[Mapping[str, str]]) -> str:
    """Digest the canonical static roster independently of CSV row order."""

    projected = [_roster_projection(row) for row in rows]
    projected.sort(
        key=lambda item: (
            item["slot_id"].encode("utf-8"),
            item["ordered_rank_within_slot"],
            item["candidate_id"].encode("utf-8"),
        )
    )
    return sha256_canonical(projected)


def load_roster_csv(path: pathlib.Path) -> list[dict[str, str]]:
    """Load the frozen LF-only RFC 4180 roster with its exact header."""

    try:
        raw = pathlib.Path(path).read_bytes()
    except OSError:
        _fail("candidate_roster_read_failed")
    if raw.startswith(b"\xef\xbb\xbf"):
        _fail("utf8_bom_not_allowed")
    if b"\r" in raw:
        _fail("candidate_roster_must_use_lf")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("candidate_roster_not_utf8")
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if tuple(reader.fieldnames or ()) != ROSTER_HEADER:
            _fail("candidate_roster_header_mismatch")
        rows = list(reader)
    except (csv.Error, TypeError):
        _fail("invalid_candidate_roster_csv")
    if any(None in row for row in rows):
        _fail("candidate_roster_column_count_mismatch")
    return rows


TRIAL_ARTIFACT_DIGEST_FIELDS = {
    "protocol_sha256",
    "consent_sha256",
    "interview_script_sha256",
    "validator_sha256",
    "schema_bundle_sha256",
    "role_rubric_sha256",
    "aggregation_implementation_sha256",
    "recruitment_message_sha256",
    "cluster_normalization_sha256",
}
TRIAL_ARTIFACT_FILES = {
    "protocol_sha256": "protocol.snapshot",
    "consent_sha256": "consent.snapshot",
    "interview_script_sha256": "interview-script.snapshot",
    "validator_sha256": "validator.snapshot",
    "schema_bundle_sha256": "schema-bundle.snapshot",
    "role_rubric_sha256": "role-rubric.snapshot",
    "aggregation_implementation_sha256": "aggregation-implementation.snapshot",
    "recruitment_message_sha256": "recruitment-message.snapshot",
    "cluster_normalization_sha256": "cluster-normalization.snapshot",
}


def validate_trial_lock(
    lock_value: Any,
    profile: Mapping[str, Any],
    *,
    artifacts: Optional[Mapping[str, bytes]] = None,
) -> None:
    """Validate the pre-recruitment lock that binds every approved study artifact."""

    validate_policy(profile, live=True)
    lock = _expect_keys(lock_value, TRIAL_LOCK_KEYS, "$")
    if lock["schema"] != "inferspec.dv01-trial-lock" or lock["schema_version"] != 0:
        _fail("unsupported_trial_lock_schema")
    _expect_id(lock["trial_id"], "$/trial_id")
    if lock["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    commit = _expect_string(lock["protocol_commit"], "$/protocol_commit")
    if not COMMIT_RE.fullmatch(commit):
        _fail("invalid_protocol_commit", "$/protocol_commit")
    for field in (
        "protocol_sha256",
        "profile_sha256",
        "consent_sha256",
        "interview_script_sha256",
        "validator_sha256",
        "schema_bundle_sha256",
        "role_rubric_sha256",
        "aggregation_implementation_sha256",
        "recruitment_message_sha256",
        "cluster_normalization_sha256",
    ):
        _expect_digest(lock[field], f"$/{field}")
    if artifacts is not None:
        if set(artifacts) != TRIAL_ARTIFACT_DIGEST_FIELDS:
            _fail("trial_artifact_set_mismatch")
        for field, payload in artifacts.items():
            if not isinstance(payload, bytes):
                _fail("trial_artifact_expected_bytes", f"$/artifacts/{field}")
            if hashlib.sha256(payload).hexdigest() != lock[field]:
                _fail("trial_artifact_digest_mismatch", f"$/artifacts/{field}")
    if lock["profile_sha256"] != sha256_canonical(profile):
        _fail("profile_digest_mismatch", "$/profile_sha256")
    ratification = profile["ratification"]
    exact_fields = (
        "consent_version",
        "consent_sha256",
        "role_rubric_sha256",
        "recruitment_message_sha256",
        "nonresponse_cadence_id",
        "approved_by",
    )
    for field in exact_fields:
        if lock[field] != ratification[field]:
            _fail("trial_lock_ratification_mismatch", f"$/{field}")
    created = _parse_timestamp(lock["created_at_utc"], "$/created_at_utc")
    approved = _parse_timestamp(
        ratification["approved_at_utc"], "$/profile_approved_at_utc"
    )
    if created < approved:
        _fail("trial_lock_precedes_policy_approval", "$/created_at_utc")
    _expect_id(lock["approval_attestation_id"], "$/approval_attestation_id")


def validate_recruitment_lock(
    lock_value: Any,
    trial_lock: Mapping[str, Any],
    roster: Sequence[Mapping[str, str]],
    profile: Mapping[str, Any],
) -> None:
    """Validate the witnessed, immutable candidate-order and channel allocation lock."""

    validate_trial_lock(trial_lock, profile)
    validate_roster(roster, profile)
    lock = _expect_keys(lock_value, RECRUITMENT_LOCK_KEYS, "$")
    if (
        lock["schema"] != "inferspec.dv01-recruitment-lock"
        or lock["schema_version"] != 0
    ):
        _fail("unsupported_recruitment_lock_schema")
    if lock["trial_id"] != trial_lock["trial_id"]:
        _fail("trial_id_mismatch", "$/trial_id")
    if lock["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    if lock["trial_lock_sha256"] != sha256_canonical(trial_lock):
        _fail("trial_lock_digest_mismatch", "$/trial_lock_sha256")
    if lock["roster_sha256"] != static_roster_digest(roster):
        _fail("candidate_roster_digest_mismatch", "$/roster_sha256")
    _expect_digest(
        lock["cluster_normalization_sha256"], "$/cluster_normalization_sha256"
    )
    if (
        lock["cluster_normalization_sha256"]
        != trial_lock["cluster_normalization_sha256"]
    ):
        _fail("cluster_normalization_digest_mismatch")

    quotas = _expect_mapping(lock["channel_slot_quotas"], "$/channel_slot_quotas")
    expected_channels = set(profile["ratification"]["sourcing_channels"])
    if set(quotas) != expected_channels:
        _fail("channel_quota_key_mismatch", "$/channel_slot_quotas")
    slot_channels = {}
    for row in roster:
        slot_channels.setdefault(row["slot_id"], row["sourcing_channel"])
    expected_quotas = Counter(slot_channels.values())
    for channel in expected_channels:
        expected_count = expected_quotas[channel]
        actual_count = _expect_int(
            quotas[channel],
            f"$/channel_slot_quotas/{channel}",
            0,
            EXPECTED_DECISION_POLICY["included_denominator"],
        )
        if actual_count != expected_count:
            _fail("channel_slot_quota_mismatch", f"$/channel_slot_quotas/{channel}")

    created = _parse_timestamp(lock["created_at_utc"], "$/created_at_utc")
    trial_created = _parse_timestamp(
        trial_lock["created_at_utc"], "$/trial_lock_created_at_utc"
    )
    if created < trial_created:
        _fail("recruitment_lock_precedes_trial_lock", "$/created_at_utc")
    witness = _expect_keys(lock["witness"], WITNESS_KEYS, "$/witness")
    _expect_enum(
        witness["method"],
        profile["operational_rules"]["witness_methods"],
        "$/witness/method",
    )
    witness_id = _expect_id(witness["witness_id"], "$/witness/witness_id")
    if witness_id == trial_lock["approved_by"]:
        _fail("recruitment_witness_not_independent", "$/witness/witness_id")
    witnessed = _parse_timestamp(
        witness["witnessed_at_utc"], "$/witness/witnessed_at_utc"
    )
    if witnessed < created:
        _fail("witness_precedes_recruitment_lock", "$/witness/witnessed_at_utc")
    _expect_digest(witness["attestation_sha256"], "$/witness/attestation_sha256")
    if witness["attestation_sha256"] != sha256_canonical(
        recruitment_witness_payload(lock)
    ):
        _fail(
            "recruitment_witness_attestation_not_bound", "$/witness/attestation_sha256"
        )


def recruitment_witness_payload(lock: Mapping[str, Any]) -> dict[str, Any]:
    """Project the exact recruitment-lock statement witnessed outside this tool."""

    witness = lock["witness"]
    return {
        "schema": "inferspec.dv01-recruitment-witness-payload",
        "schema_version": 0,
        "trial_id": lock["trial_id"],
        "protocol_version": lock["protocol_version"],
        "trial_lock_sha256": lock["trial_lock_sha256"],
        "roster_sha256": lock["roster_sha256"],
        "channel_slot_quotas": lock["channel_slot_quotas"],
        "cluster_normalization_sha256": lock["cluster_normalization_sha256"],
        "recruitment_lock_created_at_utc": lock["created_at_utc"],
        "witness_method": witness["method"],
        "witness_id": witness["witness_id"],
        "witnessed_at_utc": witness["witnessed_at_utc"],
    }


def recording_creation_evidence_digest(
    trial_id: str,
    candidate_id: str,
    interview_id: str,
    profile: Mapping[str, Any],
) -> str:
    """Bind the retained lifecycle fact that a recording was created."""

    return sha256_canonical(
        {
            "schema": "inferspec.dv01-recording-created-evidence",
            "schema_version": 0,
            "protocol_version": profile["protocol_version"],
            "trial_id": trial_id,
            "candidate_id": candidate_id,
            "interview_id": interview_id,
            "consent_version": profile["ratification"]["consent_version"],
            "consent_sha256": profile["ratification"]["consent_sha256"],
            "recording": True,
        }
    )


def consent_exclusion_evidence_digest(
    trial_id: str,
    candidate_id: str,
    interview_id: str,
    profile: Mapping[str, Any],
) -> str:
    """Bind a privacy-minimal required-consent exclusion to one candidate and trial."""

    return sha256_canonical(
        {
            "schema": "inferspec.dv01-consent-exclusion-evidence",
            "schema_version": 0,
            "protocol_version": profile["protocol_version"],
            "trial_id": trial_id,
            "candidate_id": candidate_id,
            "interview_id": interview_id,
            "consent_version": profile["ratification"]["consent_version"],
            "consent_sha256": profile["ratification"]["consent_sha256"],
            "required_consent_granted": False,
        }
    )


def validate_candidate_events(
    event_values: Sequence[Mapping[str, Any]],
    roster: Sequence[Mapping[str, str]],
    recruitment_lock: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> Mapping[str, CandidateState]:
    """Validate the global hash-chained recruitment lifecycle and derive current states."""

    validate_roster(roster, profile)
    if recruitment_lock["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/recruitment_lock/protocol_version")
    if recruitment_lock["roster_sha256"] != static_roster_digest(roster):
        _fail("candidate_roster_digest_mismatch", "$/recruitment_lock/roster_sha256")
    witness_time = _parse_timestamp(
        recruitment_lock["witness"]["witnessed_at_utc"],
        "$/recruitment_lock/witness/witnessed_at_utc",
    )
    roster_by_candidate = {row["candidate_id"]: row for row in roster}
    roster_by_slot_rank = {
        (row["slot_id"], int(row["ordered_rank_within_slot"], 10)): row
        for row in roster
    }
    operational = profile["operational_rules"]["candidate_events"]
    transitions = operational["transitions"]
    terminal_for_replacement = set(operational["replacement_terminal_events"])
    evidence_required = {
        "completed",
        "consent_excluded",
        "recording_created",
        "role_excluded",
        "role_qualified",
        "withdrawn",
    }
    interview_required = evidence_required
    seen_event_ids = set()
    states: dict[str, CandidateState] = {}
    previous_event: Optional[Mapping[str, Any]] = None
    previous_time: Optional[dt.datetime] = None

    for sequence, event_value in enumerate(event_values):
        location = f"$/{sequence}"
        event = _expect_keys(event_value, CANDIDATE_EVENT_KEYS, location)
        if (
            event["schema"] != "inferspec.dv01-candidate-event"
            or event["schema_version"] != 0
        ):
            _fail("unsupported_candidate_event_schema", location)
        if event["protocol_version"] != profile["protocol_version"]:
            _fail("protocol_version_mismatch", f"{location}/protocol_version")
        if event["trial_id"] != recruitment_lock["trial_id"]:
            _fail("trial_id_mismatch", f"{location}/trial_id")
        event_id = _expect_id(event["event_id"], f"{location}/event_id")
        if event_id in seen_event_ids:
            _fail("duplicate_candidate_event_id", f"{location}/event_id")
        seen_event_ids.add(event_id)
        if event["event_sequence"] != sequence:
            _fail("candidate_event_sequence_gap", f"{location}/event_sequence")
        expected_previous = (
            None if previous_event is None else sha256_canonical(previous_event)
        )
        if event["previous_event_sha256"] != expected_previous:
            _fail(
                "candidate_event_hash_chain_broken", f"{location}/previous_event_sha256"
            )
        candidate_id = _expect_id(event["candidate_id"], f"{location}/candidate_id")
        if candidate_id not in roster_by_candidate:
            _fail("candidate_event_not_in_roster", f"{location}/candidate_id")
        event_type = _expect_enum(
            event["event_type"], operational["event_types"], f"{location}/event_type"
        )
        _expect_enum(
            event["reason_code"],
            operational["reason_codes"][event_type],
            f"{location}/reason_code",
        )
        occurred = _parse_timestamp(
            event["occurred_at_utc"], f"{location}/occurred_at_utc"
        )
        if occurred < witness_time:
            _fail(
                "candidate_event_precedes_recruitment_witness",
                f"{location}/occurred_at_utc",
            )
        if previous_time is not None and occurred < previous_time:
            _fail("candidate_event_time_regressed", f"{location}/occurred_at_utc")
        actor_id = _expect_id(event["actor_id"], f"{location}/actor_id")
        ratification = profile["ratification"]
        actor_groups = {
            "cluster_cap_skipped": set(ratification["recruiters"]),
            "contacted": set(ratification["recruiters"]),
            "declined": set(ratification["recruiters"]),
            "nonresponsive": set(ratification["recruiters"]),
            "recording_created": set(ratification["interviewers"]),
            "replacement_activated": set(ratification["recruiters"]),
            "scheduled": set(ratification["recruiters"])
            | set(ratification["interviewers"]),
            "role_excluded": set(ratification["role_assessors"]),
            "role_qualified": set(ratification["role_assessors"]),
            "consent_excluded": set(ratification["role_assessors"])
            | set(ratification["interviewers"]),
            "completed": set(ratification["interviewers"]),
            "withdrawn": set(ratification["identity_accessors"])
            | set(ratification["interviewers"]),
        }
        if actor_id not in actor_groups[event_type]:
            _fail("unauthorized_candidate_event_actor", f"{location}/actor_id")
        interview_id = event["interview_id"]
        evidence_digest = event["evidence_sha256"]
        if event_type in interview_required:
            _expect_id(interview_id, f"{location}/interview_id")
        elif interview_id is not None:
            _fail("unexpected_candidate_event_interview", f"{location}/interview_id")
        if event_type in evidence_required:
            _expect_digest(evidence_digest, f"{location}/evidence_sha256")
        elif evidence_digest is not None:
            _fail("unexpected_candidate_event_evidence", f"{location}/evidence_sha256")
        if event_type == "recording_created" and evidence_digest != (
            recording_creation_evidence_digest(
                event["trial_id"], candidate_id, interview_id, profile
            )
        ):
            _fail("recording_creation_evidence_digest_mismatch")
        if event_type == "consent_excluded" and evidence_digest != (
            consent_exclusion_evidence_digest(
                event["trial_id"], candidate_id, interview_id, profile
            )
        ):
            _fail("consent_exclusion_evidence_digest_mismatch")

        roster_row = roster_by_candidate[candidate_id]
        rank = int(roster_row["ordered_rank_within_slot"], 10)
        current = states.get(candidate_id)
        if current is None:
            allowed_initial = (
                {"cluster_cap_skipped", "contacted"}
                if rank == 0
                else {"replacement_activated"}
            )
            if event_type not in allowed_initial:
                _fail("invalid_initial_candidate_event", f"{location}/event_type")
            if rank > 0:
                predecessor = roster_by_slot_rank[(roster_row["slot_id"], rank - 1)]
                predecessor_state = states.get(predecessor["candidate_id"])
                if (
                    predecessor_state is None
                    or predecessor_state.terminal_status not in terminal_for_replacement
                ):
                    _fail(
                        "replacement_predecessor_not_terminal",
                        f"{location}/candidate_id",
                    )
        elif event_type not in transitions[current.last_event_type]:
            _fail("invalid_candidate_event_transition", f"{location}/event_type")
        if (
            current is not None
            and current.interview_id is not None
            and interview_id
            not in (
                None,
                current.interview_id,
            )
        ):
            _fail("candidate_interview_id_changed", f"{location}/interview_id")

        if event_type == "cluster_cap_skipped":
            completed_rows = [
                roster_by_candidate[completed_candidate]
                for completed_candidate, state in states.items()
                if state.terminal_status == "completed"
            ]
            organization_count = sum(
                row["organization_cluster_id"] == roster_row["organization_cluster_id"]
                for row in completed_rows
            )
            project_count = sum(
                row["engine_project_cluster_id"]
                == roster_row["engine_project_cluster_id"]
                for row in completed_rows
            )
            if (
                organization_count
                < profile["sample"]["maximum_organization_cluster_completions"]
                and project_count
                < profile["sample"]["maximum_engine_project_cluster_completions"]
            ):
                _fail("cluster_cap_skip_not_earned", f"{location}/event_type")

        previous_contact_count = (
            current.contact_attempt_count if current is not None else 0
        )
        first_contact_at = current.first_contact_at if current is not None else None
        contact_attempt_count = previous_contact_count
        if event_type == "contacted":
            contact_attempt_count += 1
            if first_contact_at is None:
                first_contact_at = occurred
        if event_type == "nonresponsive":
            cadence = operational["nonresponse_cadence"]
            if (
                contact_attempt_count < cadence["minimum_contact_attempts"]
                or first_contact_at is None
                or occurred - first_contact_at
                < dt.timedelta(days=cadence["minimum_elapsed_days"])
            ):
                _fail("nonresponse_cadence_not_exhausted", f"{location}/event_type")

        terminal = event_type if not transitions[event_type] else None
        if event_type == "completed":
            terminal = "completed"
        states[candidate_id] = CandidateState(
            last_event_type=event_type,
            terminal_status=terminal,
            interview_id=interview_id
            if interview_id is not None
            else (current.interview_id if current is not None else None),
            contact_attempt_count=contact_attempt_count,
            first_contact_at=first_contact_at,
        )
        previous_event = event
        previous_time = occurred

    _validate_completed_sample_caps(states, roster_by_candidate, profile)
    return states


def _validate_completed_sample_caps(
    states: Mapping[str, CandidateState],
    roster_by_candidate: Mapping[str, Mapping[str, str]],
    profile: Mapping[str, Any],
) -> None:
    completed = [
        candidate
        for candidate, state in states.items()
        if state.terminal_status == "completed"
    ]
    rows = [roster_by_candidate[candidate] for candidate in completed]
    if len({row["slot_id"] for row in rows}) != len(rows):
        _fail("multiple_completed_candidates_in_slot")
    sample = profile["sample"]
    if (
        sum(row["known_relevant_public_issue_author"] == "true" for row in rows)
        > sample["maximum_known_relevant_public_issue_authors"]
    ):
        _fail("public_issue_author_completion_cap_exceeded")
    organization_counts = Counter(row["organization_cluster_id"] for row in rows)
    if (
        organization_counts
        and max(organization_counts.values())
        > sample["maximum_organization_cluster_completions"]
    ):
        _fail("organization_completion_cap_exceeded")
    project_counts = Counter(row["engine_project_cluster_id"] for row in rows)
    if (
        project_counts
        and max(project_counts.values())
        > sample["maximum_engine_project_cluster_completions"]
    ):
        _fail("engine_project_completion_cap_exceeded")


def candidate_event_root(event_values: Sequence[Mapping[str, Any]]) -> str:
    """Bind the complete ordered candidate-event chain."""

    return sha256_canonical(list(event_values))


def validate_early_stop(
    record_value: Any,
    event_values: Sequence[Mapping[str, Any]],
    roster: Sequence[Mapping[str, str]],
    recruitment_lock: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    verified_privacy_or_safety_evidence: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validate an outcome-blind operational stop that can only yield insufficient evidence."""

    validate_policy(profile, live=True)
    record = _expect_keys(record_value, EARLY_STOP_KEYS, "$")
    if record["schema"] != "inferspec.dv01-early-stop" or record["schema_version"] != 0:
        _fail("unsupported_early_stop_schema")
    if record["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    if record["trial_id"] != recruitment_lock["trial_id"]:
        _fail("trial_id_mismatch", "$/trial_id")
    states = validate_candidate_events(event_values, roster, recruitment_lock, profile)
    proposed = _parse_timestamp(record["proposed_at_utc"], "$/proposed_at_utc")
    witness_time = _parse_timestamp(
        recruitment_lock["witness"]["witnessed_at_utc"],
        "$/recruitment_lock/witness/witnessed_at_utc",
    )
    if proposed < witness_time:
        _fail("early_stop_proposal_precedes_recruitment_witness")
    if event_values and proposed < _parse_timestamp(
        event_values[-1]["occurred_at_utc"], "$/candidate_events/-1/occurred_at_utc"
    ):
        _fail("early_stop_proposal_precedes_trigger_events")
    reason = _expect_enum(
        record["reason_code"],
        profile["controlled_values"]["early_stop_reason_codes"],
        "$/reason_code",
    )
    rule = profile["operational_rules"]["early_stop"][reason]
    if record["trigger_metric"] != rule["trigger_metric"]:
        _fail("early_stop_trigger_metric_mismatch", "$/trigger_metric")
    observed = _expect_int(record["observed_count"], "$/observed_count", 0, 1_000_000)
    required = _expect_int(record["required_count"], "$/required_count", 1, 1_000_000)
    if required != rule["minimum_count"]:
        _fail("early_stop_numeric_trigger_not_met")
    supporting_evidence = record["supporting_evidence_sha256"]
    if reason == "consent_process_failure":
        derived_count = sum(
            event["event_type"] == "consent_excluded" for event in event_values
        )
        if supporting_evidence is not None:
            _fail("unexpected_early_stop_supporting_evidence")
    elif reason == "recruitment_frame_infeasible":
        roster_by_slot: dict[str, list[str]] = defaultdict(list)
        for row in roster:
            roster_by_slot[row["slot_id"]].append(row["candidate_id"])
        terminal_for_replacement = set(
            profile["operational_rules"]["candidate_events"][
                "replacement_terminal_events"
            ]
        )
        derived_count = sum(
            all(
                candidate in states
                and states[candidate].terminal_status in terminal_for_replacement
                for candidate in candidates
            )
            and not any(
                candidate in states and states[candidate].terminal_status == "completed"
                for candidate in candidates
            )
            for candidates in roster_by_slot.values()
        )
        if supporting_evidence is not None:
            _fail("unexpected_early_stop_supporting_evidence")
    else:
        if verified_privacy_or_safety_evidence is None:
            _fail("verified_privacy_or_safety_evidence_required")
        evidence = _expect_keys(
            verified_privacy_or_safety_evidence,
            PRIVACY_SAFETY_EVIDENCE_KEYS,
            "$/privacy_or_safety_evidence",
        )
        if (
            evidence["schema"] != "inferspec.dv01-privacy-safety-evidence"
            or evidence["schema_version"] != 0
        ):
            _fail("unsupported_privacy_or_safety_evidence_schema")
        if evidence["protocol_version"] != profile["protocol_version"]:
            _fail("protocol_version_mismatch", "$/privacy_or_safety_evidence")
        _expect_id(evidence["finding_id"], "$/privacy_or_safety_evidence/finding_id")
        verifier = _expect_id(
            evidence["verifier_id"], "$/privacy_or_safety_evidence/verifier_id"
        )
        if verifier not in profile["ratification"]["privacy_safety_verifiers"]:
            _fail("unauthorized_privacy_or_safety_verifier")
        occurred = _parse_timestamp(
            evidence["occurred_at_utc"],
            "$/privacy_or_safety_evidence/occurred_at_utc",
        )
        verified = _parse_timestamp(
            evidence["verified_at_utc"],
            "$/privacy_or_safety_evidence/verified_at_utc",
        )
        if verified < occurred:
            _fail("privacy_or_safety_verification_precedes_event")
        if proposed < verified:
            _fail("early_stop_proposal_precedes_privacy_or_safety_verification")
        _expect_digest(
            evidence["evidence_sha256"],
            "$/privacy_or_safety_evidence/evidence_sha256",
        )
        evidence_digest = sha256_canonical(verified_privacy_or_safety_evidence)
        if supporting_evidence != evidence_digest:
            _fail("privacy_or_safety_evidence_digest_mismatch")
        if evidence["trial_id"] != record["trial_id"]:
            _fail("trial_id_mismatch", "$/privacy_or_safety_evidence/trial_id")
        if evidence["verified"] is not True:
            _fail("privacy_or_safety_evidence_not_verified")
        derived_count = 1
    if observed != derived_count or observed < required:
        _fail("early_stop_numeric_trigger_not_met")
    if record["candidate_event_root_sha256"] != candidate_event_root(event_values):
        _fail("candidate_event_root_mismatch", "$/candidate_event_root_sha256")
    approved = _parse_timestamp(record["approved_at_utc"], "$/approved_at_utc")
    if approved < proposed:
        _fail("early_stop_approval_precedes_proposal", "$/approved_at_utc")
    approver = _expect_id(record["approver_id"], "$/approver_id")
    if approver != profile["ratification"]["early_stop_approver"]:
        _fail("unauthorized_early_stop_approver", "$/approver_id")
    if not _expect_bool(
        record["outcome_data_not_inspected_attestation"],
        "$/outcome_data_not_inspected_attestation",
    ):
        _fail("early_stop_approver_not_blind")
    if record["decision"] != "INSUFFICIENT_EVIDENCE":
        _fail("early_stop_cannot_produce_substantive_decision", "$/decision")


def validate_recording_deletion_receipt(
    record_value: Any, profile: Mapping[str, Any]
) -> None:
    """Validate the seven-day recording-deletion receipt and approved access identity."""

    validate_policy(profile, live=True)
    if not profile["ratification"]["recording_permitted"]:
        _fail("recording_receipt_when_recording_not_permitted")
    record = _expect_keys(record_value, RECORDING_DELETION_KEYS, "$")
    if (
        record["schema"] != "inferspec.dv01-recording-deletion-receipt"
        or record["schema_version"] != 0
    ):
        _fail("unsupported_recording_deletion_schema")
    if record["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    for field in ("trial_id", "interview_id", "verified_by"):
        _expect_id(record[field], f"$/{field}")
    if record["verified_by"] not in profile["ratification"]["deletion_verifiers"]:
        _fail("recording_deletion_verifier_not_authorized", "$/verified_by")
    if record["policy_version"] != profile["ratification"]["retention_policy_id"]:
        _fail("retention_policy_mismatch", "$/policy_version")
    transcript = _parse_timestamp(
        record["transcript_verified_at_utc"], "$/transcript_verified_at_utc"
    )
    due = _parse_timestamp(record["deletion_due_at_utc"], "$/deletion_due_at_utc")
    deleted = _parse_timestamp(record["deleted_at_utc"], "$/deleted_at_utc")
    if due < transcript or due - transcript > dt.timedelta(days=7):
        _fail("recording_deletion_deadline_exceeds_policy", "$/deletion_due_at_utc")
    if deleted > due:
        _fail("recording_deleted_after_deadline", "$/deleted_at_utc")
    if deleted < transcript:
        _fail("recording_deleted_before_transcript_verification", "$/deleted_at_utc")
    _expect_digest(
        record["recording_store_receipt_sha256"], "$/recording_store_receipt_sha256"
    )


def validate_withdrawal_deletion_receipt(
    record_value: Any,
    profile: Mapping[str, Any],
    *,
    recording_was_created: bool,
) -> None:
    """Validate evidence deletion after withdrawal without claiming backup erasure proof."""

    validate_policy(profile, live=True)
    record = _expect_keys(record_value, WITHDRAWAL_DELETION_KEYS, "$")
    if (
        record["schema"] != "inferspec.dv01-withdrawal-deletion-receipt"
        or record["schema_version"] != 0
    ):
        _fail("unsupported_withdrawal_deletion_schema")
    if record["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    for field in ("trial_id", "candidate_id", "interview_id", "verified_by"):
        _expect_id(record[field], f"$/{field}")
    if record["verified_by"] not in profile["ratification"]["deletion_verifiers"]:
        _fail("withdrawal_deletion_verifier_not_authorized", "$/verified_by")
    if record["policy_version"] != profile["ratification"]["withdrawal_policy_id"]:
        _fail("withdrawal_policy_mismatch", "$/policy_version")
    withdrawn = _parse_timestamp(record["withdrawn_at_utc"], "$/withdrawn_at_utc")
    deleted = _parse_timestamp(
        record["deletion_completed_at_utc"], "$/deletion_completed_at_utc"
    )
    if deleted < withdrawn:
        _fail("deletion_precedes_withdrawal", "$/deletion_completed_at_utc")
    classes = _expect_sorted_unique_strings(
        record["deleted_artifact_classes"],
        profile["operational_rules"]["deletion_artifact_classes"],
        "$/deleted_artifact_classes",
        nonempty=True,
    )
    required = {
        "aggregate_input",
        "classification_decisions",
        "classification_packet",
        "classification_resolution",
        "interview_record",
        "notes",
        "role_decision",
    }
    if recording_was_created:
        required.add("recording")
    if not required.issubset(classes):
        _fail("withdrawal_deletion_artifact_missing", "$/deleted_artifact_classes")
    for field in (
        "external_backup_deletion_attested",
        "previous_aggregate_invalidated",
    ):
        if not _expect_bool(record[field], f"$/{field}"):
            _fail("withdrawal_deletion_attestation_missing", f"$/{field}")


def validate_protocol_deviation(
    record_value: Any, trial_id: str, profile: Mapping[str, Any]
) -> None:
    """Validate a privacy-safe deviation that always makes the denominator unreliable."""

    validate_policy(profile, live=True)
    record = _expect_keys(record_value, PROTOCOL_DEVIATION_KEYS, "$")
    if (
        record["schema"] != "inferspec.dv01-protocol-deviation"
        or record["schema_version"] != 0
    ):
        _fail("unsupported_protocol_deviation_schema")
    if record["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    if record["trial_id"] != trial_id:
        _fail("trial_id_mismatch", "$/trial_id")
    _expect_id(record["deviation_id"], "$/deviation_id")
    _expect_enum(
        record["category"],
        ("data_integrity", "operational_process", "privacy_or_safety"),
        "$/category",
    )
    detected = _parse_timestamp(record["detected_at_utc"], "$/detected_at_utc")
    approved = _parse_timestamp(record["approved_at_utc"], "$/approved_at_utc")
    if approved < detected:
        _fail("deviation_approval_precedes_detection")
    _expect_digest(record["detail_sha256"], "$/detail_sha256")
    if record["approved_by"] != profile["ratification"]["approved_by"]:
        _fail("unauthorized_deviation_approver", "$/approved_by")
    if record["effect_on_denominator"] != "unreliable":
        _fail("protocol_deviation_must_invalidate_denominator")
    if record["outcome_data_not_inspected_attestation"] is not True:
        _fail("protocol_deviation_not_outcome_blind")


def validate_classification_lock(
    lock_value: Any,
    included_interview_ids: Sequence[str],
    profile: Mapping[str, Any],
    *,
    packets: Mapping[str, Any],
    decisions: Mapping[str, Any],
    resolutions: Mapping[str, Any],
) -> None:
    """Validate the pilot-blind lock over packets, decisions, and resolutions."""

    validate_policy(profile, live=True)
    lock = _expect_keys(lock_value, CLASSIFICATION_LOCK_KEYS, "$")
    if (
        lock["schema"] != "inferspec.dv01-classification-lock"
        or lock["schema_version"] != 0
    ):
        _fail("unsupported_classification_lock_schema")
    if lock["protocol_version"] != profile["protocol_version"]:
        _fail("protocol_version_mismatch", "$/protocol_version")
    _expect_id(lock["trial_id"], "$/trial_id")
    for field in (
        "packet_manifest_root_sha256",
        "decision_manifest_root_sha256",
        "resolution_manifest_root_sha256",
        "included_interview_ids_sha256",
    ):
        _expect_digest(lock[field], f"$/{field}")
    expected_roots = {
        "packet_manifest_root_sha256": object_manifest_root(packets),
        "decision_manifest_root_sha256": object_manifest_root(decisions),
        "resolution_manifest_root_sha256": object_manifest_root(resolutions),
    }
    for field, expected in expected_roots.items():
        if lock[field] != expected:
            _fail("classification_manifest_root_mismatch", f"$/{field}")
    ids = [
        _expect_id(value, "$/included_interview_ids")
        for value in included_interview_ids
    ]
    if len(ids) != EXPECTED_DECISION_POLICY["included_denominator"] or len(ids) != len(
        set(ids)
    ):
        _fail("classification_lock_denominator_mismatch")
    sorted_ids = sorted(ids, key=lambda item: item.encode("utf-8"))
    if lock["included_interview_ids_sha256"] != sha256_canonical(sorted_ids):
        _fail("classification_interview_set_digest_mismatch")
    _parse_timestamp(lock["created_at_utc"], "$/created_at_utc")
    created_by = _expect_id(lock["created_by"], "$/created_by")
    if created_by != profile["ratification"]["resolver"]:
        _fail("classification_lock_creator_not_frozen_resolver", "$/created_by")
    if not _expect_bool(
        lock["pilot_data_not_joined_attestation"],
        "$/pilot_data_not_joined_attestation",
    ):
        _fail("classification_lock_not_pilot_blind")


def object_manifest_root(named_objects: Mapping[str, Any]) -> str:
    """Bind a complete, explicitly named set of canonical JSON objects."""

    if not isinstance(named_objects, Mapping):
        _fail("object_manifest_expected_mapping")
    lines = []
    for name, value in named_objects.items():
        if not isinstance(name, str) or not name or "\n" in name or "\r" in name:
            _fail("invalid_object_manifest_name")
        try:
            encoded_name = name.encode("ascii")
        except UnicodeEncodeError:
            _fail("non_ascii_object_manifest_name")
        digest = sha256_canonical(value)
        lines.append((encoded_name, f"{digest}  {name}\n".encode("ascii")))
    lines.sort(key=lambda item: item[0])
    return hashlib.sha256(b"".join(line for _, line in lines)).hexdigest()


def _validate_role_lifecycle_artifacts(
    role_decisions: Mapping[str, Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    states: Mapping[str, CandidateState],
    roster_by_candidate: Mapping[str, Mapping[str, str]],
    trial_id: str,
    profile: Mapping[str, Any],
) -> Mapping[str, Mapping[str, Any]]:
    """Bind every retained role outcome to its frozen decision and lifecycle event."""

    expected_by_interview: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for event in events:
        if event["event_type"] not in {"role_excluded", "role_qualified"}:
            continue
        candidate_id = event["candidate_id"]
        if states[candidate_id].terminal_status == "withdrawn":
            continue
        interview_id = event["interview_id"]
        if interview_id in expected_by_interview:
            _fail("duplicate_role_interview_id")
        expected_by_interview[interview_id] = (candidate_id, event)
    if set(role_decisions) != set(expected_by_interview):
        _fail("role_decision_set_mismatch")

    by_candidate: dict[str, Mapping[str, Any]] = {}
    for interview_id, (candidate_id, event) in expected_by_interview.items():
        role = role_decisions[interview_id]
        row = roster_by_candidate[candidate_id]
        validate_role_decision(role, profile)
        if (
            role["trial_id"] != trial_id
            or role["candidate_id"] != candidate_id
            or role["interview_id"] != interview_id
            or role["slot_id"] != row["slot_id"]
            or role["segment"] != row["segment"]
        ):
            _fail("role_decision_join_mismatch")
        expected_decision = (
            "qualified" if event["event_type"] == "role_qualified" else "excluded"
        )
        if role["decision"] != expected_decision:
            _fail("role_event_decision_mismatch")
        if (
            states[candidate_id].terminal_status == "consent_excluded"
            and role["incident_questions_started_at"] is not None
        ):
            _fail("consent_excluded_after_incident_questions_started")
        if event["reason_code"] != role["reason_code"]:
            _fail("role_event_reason_mismatch")
        if event["actor_id"] != role["assessor_id"]:
            _fail("role_event_assessor_mismatch")
        if event["evidence_sha256"] != sha256_canonical(role):
            _fail("role_event_evidence_digest_mismatch")
        if _parse_timestamp(
            event["occurred_at_utc"], "$/role_event/occurred_at_utc"
        ) < _parse_timestamp(role["decision_at"], "$/role_decision/decision_at"):
            _fail("role_event_precedes_role_decision")
        by_candidate[candidate_id] = role
    return by_candidate


def _validate_recording_lifecycle_artifacts(
    recording_receipts: Mapping[str, Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    trial_id: str,
    profile: Mapping[str, Any],
) -> None:
    """Bind every recording deletion receipt to exactly one creation event."""

    events_by_interview: dict[str, Mapping[str, Any]] = {}
    for event in events:
        if event["event_type"] != "recording_created":
            continue
        interview_id = event["interview_id"]
        if interview_id in events_by_interview:
            _fail("duplicate_recording_interview_id")
        events_by_interview[interview_id] = event
    if set(recording_receipts) != set(events_by_interview):
        _fail("recording_receipt_set_mismatch")
    for interview_id, receipt in recording_receipts.items():
        validate_recording_deletion_receipt(receipt, profile)
        if receipt["trial_id"] != trial_id or receipt["interview_id"] != interview_id:
            _fail("recording_receipt_join_mismatch")
        if _parse_timestamp(
            receipt["transcript_verified_at_utc"],
            "$/recording_receipt/transcript_verified_at_utc",
        ) < _parse_timestamp(
            events_by_interview[interview_id]["occurred_at_utc"],
            "$/recording_event/occurred_at_utc",
        ):
            _fail("transcript_verification_precedes_recording_creation")


def validate_study_bundle(
    *,
    profile: Mapping[str, Any],
    trial_artifacts: Mapping[str, bytes],
    trial_lock: Mapping[str, Any],
    recruitment_lock: Mapping[str, Any],
    roster: Sequence[Mapping[str, str]],
    events: Sequence[Mapping[str, Any]],
    role_decisions: Mapping[str, Mapping[str, Any]],
    interviews: Mapping[str, Mapping[str, Any]],
    packets: Mapping[str, Mapping[str, Any]],
    decisions: Mapping[str, Sequence[Mapping[str, Any]]],
    resolutions: Mapping[str, Mapping[str, Any]],
    classification_lock: Mapping[str, Any],
    recording_receipts: Mapping[str, Mapping[str, Any]],
    withdrawal_receipts: Mapping[str, Mapping[str, Any]],
    protocol_deviations: Mapping[str, Mapping[str, Any]],
) -> Aggregate:
    """Validate every decision-bearing DV-01 join, then derive the aggregate."""

    validate_trial_lock(trial_lock, profile, artifacts=trial_artifacts)
    validate_recruitment_lock(recruitment_lock, trial_lock, roster, profile)
    if protocol_deviations:
        _fail("protocol_deviation_blocks_substantive_decision")
    states = validate_candidate_events(events, roster, recruitment_lock, profile)
    trial_id = trial_lock["trial_id"]
    completed_candidates = {
        candidate_id: state
        for candidate_id, state in states.items()
        if state.terminal_status == "completed"
    }
    roster_by_candidate = {row["candidate_id"]: row for row in roster}
    events_by_candidate_type: dict[tuple[str, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    for event in events:
        events_by_candidate_type[(event["candidate_id"], event["event_type"])].append(
            event
        )
    roles_by_candidate = _validate_role_lifecycle_artifacts(
        role_decisions,
        events,
        states,
        roster_by_candidate,
        trial_id,
        profile,
    )
    included_interview_ids = {
        state.interview_id for state in completed_candidates.values()
    }
    if None in included_interview_ids:
        _fail("completed_candidate_missing_interview_id")
    expected_ids = set(included_interview_ids)
    if len(expected_ids) != EXPECTED_DECISION_POLICY["included_denominator"]:
        _fail("study_bundle_incomplete_denominator")
    for name, collection in (
        ("interviews", interviews),
        ("packets", packets),
        ("decisions", decisions),
    ):
        if set(collection) != expected_ids:
            _fail("study_bundle_artifact_set_mismatch", f"$/{name}")
    if not set(resolutions).issubset(expected_ids):
        _fail("study_bundle_artifact_set_mismatch", "$/resolutions")

    finals: dict[str, FinalClassification] = {}
    flattened_decisions: dict[str, Mapping[str, Any]] = {}
    latest_classification_time = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    for candidate_id, state in completed_candidates.items():
        interview_id = state.interview_id
        if interview_id is None:
            _fail("completed_candidate_missing_interview_id")
        row = roster_by_candidate[candidate_id]
        role = roles_by_candidate.get(candidate_id)
        if role is None:
            _fail("completed_candidate_missing_role_decision")
        interview = interviews[interview_id]
        packet = packets[interview_id]
        for artifact, artifact_name in (
            (role, "role_decision"),
            (interview, "interview"),
        ):
            if artifact["trial_id"] != trial_id:
                _fail("trial_id_mismatch", f"$/{artifact_name}/trial_id")
            if artifact["candidate_id"] != candidate_id:
                _fail("candidate_id_join_mismatch", f"$/{artifact_name}/candidate_id")
            if artifact["interview_id"] != interview_id:
                _fail("interview_id_join_mismatch", f"$/{artifact_name}/interview_id")
            if artifact["segment"] != row["segment"]:
                _fail("segment_join_mismatch", f"$/{artifact_name}/segment")
        if role["slot_id"] != row["slot_id"]:
            _fail("slot_id_join_mismatch", "$/role_decision/slot_id")
        validate_role_decision(role, profile)
        validate_interview(interview, profile)
        if interview["role_decision_sha256"] != sha256_canonical(role):
            _fail("role_decision_digest_join_mismatch")
        if (
            interview["administration"]["role_scope_category"]
            != role["role_scope_category"]
            or interview["administration"]["release_or_runtime_decision_responsibility"]
            != role["release_or_runtime_decision_responsibility"]
        ):
            _fail("role_decision_interview_mismatch")

        recording_events = events_by_candidate_type[(candidate_id, "recording_created")]
        completion_events = events_by_candidate_type[(candidate_id, "completed")]
        if len(completion_events) != 1:
            _fail("lifecycle_evidence_event_count_mismatch")
        if (
            bool(recording_events) != interview["consent"]["recording"]
            or len(recording_events) > 1
        ):
            _fail("recording_lifecycle_fact_mismatch")
        if completion_events[0]["evidence_sha256"] != sha256_canonical(interview):
            _fail("completion_event_evidence_digest_mismatch")
        if _parse_timestamp(
            interview["consent"]["collected_at_utc"],
            "$/interview/consent/collected_at_utc",
        ) > _parse_timestamp(
            role["incident_questions_started_at"],
            "$/role_decision/incident_questions_started_at",
        ):
            _fail("consent_collected_after_incident_questions_started")
        if _parse_timestamp(
            completion_events[0]["occurred_at_utc"],
            "$/completion_event/occurred_at_utc",
        ) < _parse_timestamp(
            interview["administration"]["completed_at_utc"],
            "$/interview/administration/completed_at_utc",
        ):
            _fail("completion_event_precedes_interview_completion")

        validate_packet(packet, interview, profile)
        interview_decisions = decisions[interview_id]
        for decision in interview_decisions:
            reviewer_id = _expect_id(decision.get("reviewer_id"), "$/reviewer_id")
            manifest_name = f"{interview_id}/{reviewer_id}"
            if manifest_name in flattened_decisions:
                _fail("duplicate_classification_manifest_name")
            flattened_decisions[manifest_name] = decision
            decided_at = _parse_timestamp(
                decision.get("decided_at_utc"), "$/decided_at_utc"
            )
            completed_at = _parse_timestamp(
                completion_events[0]["occurred_at_utc"],
                "$/completion_event/occurred_at_utc",
            )
            if decided_at < completed_at:
                _fail("classification_precedes_interview_completion")
            latest_classification_time = max(latest_classification_time, decided_at)
        resolution = resolutions.get(interview_id)
        final = resolve_classification(packet, interview_decisions, resolution, profile)
        if resolution is not None:
            resolved_at = _parse_timestamp(
                resolution["resolved_at_utc"], "$/resolved_at_utc"
            )
            if resolved_at < max(
                _parse_timestamp(item["decided_at_utc"], "$/decided_at_utc")
                for item in interview_decisions
            ):
                _fail("resolution_precedes_reviewer_decision")
            latest_classification_time = max(latest_classification_time, resolved_at)
        finals[interview_id] = final

    validate_classification_lock(
        classification_lock,
        sorted(expected_ids, key=lambda item: item.encode("utf-8")),
        profile,
        packets=packets,
        decisions=flattened_decisions,
        resolutions=resolutions,
    )
    if classification_lock["trial_id"] != trial_id:
        _fail("trial_id_mismatch", "$/classification_lock/trial_id")
    if (
        _parse_timestamp(
            classification_lock["created_at_utc"],
            "$/classification_lock/created_at_utc",
        )
        < latest_classification_time
    ):
        _fail("classification_lock_precedes_classification")

    _validate_recording_lifecycle_artifacts(
        recording_receipts, events, trial_id, profile
    )

    withdrawn_candidates = {
        candidate_id
        for candidate_id, state in states.items()
        if state.terminal_status == "withdrawn"
    }
    if set(withdrawal_receipts) != withdrawn_candidates:
        _fail("withdrawal_receipt_set_mismatch")
    for candidate_id, receipt in withdrawal_receipts.items():
        withdrawal_events = events_by_candidate_type[(candidate_id, "withdrawn")]
        if len(withdrawal_events) != 1:
            _fail("withdrawal_event_count_mismatch")
        validate_withdrawal_deletion_receipt(
            receipt,
            profile,
            recording_was_created=bool(
                events_by_candidate_type[(candidate_id, "recording_created")]
            ),
        )
        event = withdrawal_events[0]
        if (
            receipt["trial_id"] != trial_id
            or receipt["candidate_id"] != candidate_id
            or receipt["interview_id"] != event["interview_id"]
            or receipt["withdrawn_at_utc"] != event["occurred_at_utc"]
            or event["evidence_sha256"] != sha256_canonical(receipt)
        ):
            _fail("withdrawal_receipt_join_mismatch")
        if receipt["interview_id"] in expected_ids:
            _fail("withdrawn_artifact_survived")

    return _evaluate_derived(
        list(interviews.values()), finals, profile, denominator_reliable=True
    )


def validate_early_stop_study_bundle(
    *,
    profile: Mapping[str, Any],
    trial_artifacts: Mapping[str, bytes],
    trial_lock: Mapping[str, Any],
    recruitment_lock: Mapping[str, Any],
    roster: Sequence[Mapping[str, str]],
    events: Sequence[Mapping[str, Any]],
    role_decisions: Mapping[str, Mapping[str, Any]],
    interviews: Mapping[str, Mapping[str, Any]],
    early_stop: Mapping[str, Any],
    privacy_safety_evidence: Optional[Mapping[str, Any]],
    recording_receipts: Mapping[str, Mapping[str, Any]],
    withdrawal_receipts: Mapping[str, Mapping[str, Any]],
    protocol_deviations: Mapping[str, Mapping[str, Any]],
) -> Aggregate:
    """Validate an outcome-blind early-stop trial and return only insufficient evidence."""

    validate_trial_lock(trial_lock, profile, artifacts=trial_artifacts)
    validate_recruitment_lock(recruitment_lock, trial_lock, roster, profile)
    if (early_stop.get("reason_code") == "privacy_or_safety_stop") != (
        privacy_safety_evidence is not None
    ):
        _fail("privacy_or_safety_evidence_inventory_mismatch")
    states = validate_candidate_events(events, roster, recruitment_lock, profile)
    validate_early_stop(
        early_stop,
        events,
        roster,
        recruitment_lock,
        profile,
        verified_privacy_or_safety_evidence=privacy_safety_evidence,
    )
    trial_id = trial_lock["trial_id"]
    for deviation_id, deviation in protocol_deviations.items():
        if deviation.get("deviation_id") != deviation_id:
            _fail("study_filename_identity_mismatch")
        validate_protocol_deviation(deviation, trial_id, profile)

    roster_by_candidate = {row["candidate_id"]: row for row in roster}
    events_by_candidate_type: dict[tuple[str, str], list[Mapping[str, Any]]] = (
        defaultdict(list)
    )
    for event in events:
        events_by_candidate_type[(event["candidate_id"], event["event_type"])].append(
            event
        )
    withdrawn_candidates = {
        candidate_id
        for candidate_id, state in states.items()
        if state.terminal_status == "withdrawn"
    }
    roles_by_candidate = _validate_role_lifecycle_artifacts(
        role_decisions,
        events,
        states,
        roster_by_candidate,
        trial_id,
        profile,
    )
    completed_candidates = {
        candidate_id
        for candidate_id, state in states.items()
        if state.terminal_status == "completed"
    }
    completed_interview_ids = {
        states[candidate_id].interview_id for candidate_id in completed_candidates
    }
    if None in completed_interview_ids or set(interviews) != completed_interview_ids:
        _fail("early_stop_interview_set_mismatch")

    for candidate_id in completed_candidates:
        state = states[candidate_id]
        interview_id = state.interview_id
        if interview_id is None:
            _fail("completed_candidate_missing_interview_id")
        interview = interviews[interview_id]
        role = roles_by_candidate.get(candidate_id)
        if role is None:
            _fail("completed_candidate_missing_role_decision")
        row = roster_by_candidate[candidate_id]
        validate_interview(interview, profile)
        if (
            interview["trial_id"] != trial_id
            or interview["candidate_id"] != candidate_id
            or interview["interview_id"] != interview_id
            or interview["segment"] != row["segment"]
            or interview["role_decision_sha256"] != sha256_canonical(role)
        ):
            _fail("early_stop_interview_join_mismatch")
        completion_events = events_by_candidate_type[(candidate_id, "completed")]
        recording_events = events_by_candidate_type[(candidate_id, "recording_created")]
        if len(completion_events) != 1 or completion_events[0][
            "evidence_sha256"
        ] != sha256_canonical(interview):
            _fail("completion_event_evidence_digest_mismatch")
        if (
            bool(recording_events) != interview["consent"]["recording"]
            or len(recording_events) > 1
        ):
            _fail("recording_lifecycle_fact_mismatch")
        if _parse_timestamp(
            interview["consent"]["collected_at_utc"],
            "$/interview/consent/collected_at_utc",
        ) > _parse_timestamp(
            role["incident_questions_started_at"],
            "$/role_decision/incident_questions_started_at",
        ):
            _fail("consent_collected_after_incident_questions_started")
        if _parse_timestamp(
            completion_events[0]["occurred_at_utc"],
            "$/completion_event/occurred_at_utc",
        ) < _parse_timestamp(
            interview["administration"]["completed_at_utc"],
            "$/interview/administration/completed_at_utc",
        ):
            _fail("completion_event_precedes_interview_completion")

    _validate_recording_lifecycle_artifacts(
        recording_receipts, events, trial_id, profile
    )

    if set(withdrawal_receipts) != withdrawn_candidates:
        _fail("withdrawal_receipt_set_mismatch")
    for candidate_id, receipt in withdrawal_receipts.items():
        withdrawal_events = events_by_candidate_type[(candidate_id, "withdrawn")]
        if len(withdrawal_events) != 1:
            _fail("withdrawal_event_count_mismatch")
        recording_was_created = bool(
            events_by_candidate_type[(candidate_id, "recording_created")]
        )
        validate_withdrawal_deletion_receipt(
            receipt, profile, recording_was_created=recording_was_created
        )
        event = withdrawal_events[0]
        if (
            receipt["trial_id"] != trial_id
            or receipt["candidate_id"] != candidate_id
            or receipt["interview_id"] != event["interview_id"]
            or receipt["withdrawn_at_utc"] != event["occurred_at_utc"]
            or event["evidence_sha256"] != sha256_canonical(receipt)
        ):
            _fail("withdrawal_receipt_join_mismatch")

    return Aggregate(
        decision="INSUFFICIENT_EVIDENCE",
        included_count=len(completed_candidates),
        outcome_counts_available=False,
        qualifying_count=None,
        heavy_qualifying_count=None,
        authorized_case_qualifying_count=None,
        performance_only_participant_count=None,
        ambiguous_count=None,
        family_counts=None,
        dominant_family=None,
    )


FULL_STUDY_DIRECTORY_ENTRIES = {
    "trial-lock.json",
    "recruitment-lock.json",
    "classification-lock.json",
    "candidate-ledger.csv",
    "candidate-events.jsonl",
    "trial-artifacts",
    "role-decisions",
    "interviews",
    "packets",
    "decisions",
    "resolutions",
    "recording-deletion-receipts",
    "withdrawal-deletion-receipts",
    "protocol-deviations",
}
EARLY_STOP_STUDY_DIRECTORY_ENTRIES = {
    "trial-lock.json",
    "recruitment-lock.json",
    "early-stop.json",
    "candidate-ledger.csv",
    "candidate-events.jsonl",
    "trial-artifacts",
    "role-decisions",
    "interviews",
    "recording-deletion-receipts",
    "withdrawal-deletion-receipts",
    "protocol-deviations",
}
EARLY_STOP_PRIVACY_STUDY_DIRECTORY_ENTRIES = EARLY_STOP_STUDY_DIRECTORY_ENTRIES | {
    "privacy-safety-evidence.json"
}


def _safe_directory_entries(directory: pathlib.Path) -> list[pathlib.Path]:
    try:
        if directory.is_symlink() or not directory.is_dir():
            _fail("study_path_not_directory")
        entries = list(directory.iterdir())
    except OSError:
        _fail("study_directory_read_failed")
    if any(entry.is_symlink() for entry in entries):
        _fail("study_directory_symlink_not_allowed")
    return entries


def _load_json_directory(
    directory: pathlib.Path, *, internal_key: Optional[str]
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for path in _safe_directory_entries(directory):
        if not path.is_file() or path.suffix != ".json":
            _fail("unexpected_study_directory_entry")
        key = path.stem
        _expect_id(key, "$/study_filename")
        value = _expect_mapping(load_json_strict(path), "$/study_artifact")
        if internal_key is not None and value.get(internal_key) != key:
            _fail("study_filename_identity_mismatch")
        if key in result:
            _fail("duplicate_study_artifact_identity")
        result[key] = value
    return result


def _load_candidate_event_file(path: pathlib.Path) -> list[Mapping[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError:
        _fail("candidate_event_read_failed")
    if not raw or b"\r" in raw or not raw.endswith(b"\n"):
        _fail("candidate_event_file_encoding")
    lines = raw[:-1].split(b"\n")
    if any(not line for line in lines):
        _fail("invalid_jsonl_record")
    return [
        _expect_mapping(_load_json_line_strict(line), f"$/{index}")
        for index, line in enumerate(lines)
    ]


def validate_study_directory(
    directory: pathlib.Path, profile: Mapping[str, Any]
) -> Aggregate:
    """Load the exact private trial layout and run the decision-bearing validator."""

    validate_policy(profile, live=True)
    directory = pathlib.Path(directory)
    entries = _safe_directory_entries(directory)
    entry_names = {entry.name for entry in entries}
    if entry_names in (
        EARLY_STOP_STUDY_DIRECTORY_ENTRIES,
        EARLY_STOP_PRIVACY_STUDY_DIRECTORY_ENTRIES,
    ):
        return _validate_early_stop_study_directory(
            directory,
            profile,
            has_privacy_evidence="privacy-safety-evidence.json" in entry_names,
        )
    if entry_names != FULL_STUDY_DIRECTORY_ENTRIES:
        _fail("study_directory_inventory_mismatch")
    trial_lock = _expect_mapping(
        load_json_strict(directory / "trial-lock.json"), "$/trial-lock"
    )
    recruitment_lock = _expect_mapping(
        load_json_strict(directory / "recruitment-lock.json"), "$/recruitment-lock"
    )
    classification_lock = _expect_mapping(
        load_json_strict(directory / "classification-lock.json"),
        "$/classification-lock",
    )
    roster = load_roster_csv(directory / "candidate-ledger.csv")
    events = _load_candidate_event_file(directory / "candidate-events.jsonl")

    artifact_directory = directory / "trial-artifacts"
    artifact_entries = _safe_directory_entries(artifact_directory)
    if {entry.name for entry in artifact_entries} != set(TRIAL_ARTIFACT_FILES.values()):
        _fail("trial_artifact_file_set_mismatch")
    trial_artifacts = {}
    for field, filename in TRIAL_ARTIFACT_FILES.items():
        path = artifact_directory / filename
        try:
            if not path.is_file():
                _fail("trial_artifact_not_regular_file")
            trial_artifacts[field] = path.read_bytes()
        except OSError:
            _fail("trial_artifact_read_failed")

    role_decisions = _load_json_directory(
        directory / "role-decisions", internal_key="interview_id"
    )
    interviews = _load_json_directory(
        directory / "interviews", internal_key="interview_id"
    )
    packets = _load_json_directory(directory / "packets", internal_key="interview_id")
    resolutions = _load_json_directory(directory / "resolutions", internal_key=None)
    recording_receipts = _load_json_directory(
        directory / "recording-deletion-receipts", internal_key="interview_id"
    )
    withdrawal_receipts = _load_json_directory(
        directory / "withdrawal-deletion-receipts", internal_key="candidate_id"
    )
    protocol_deviations = _load_json_directory(
        directory / "protocol-deviations", internal_key="deviation_id"
    )

    decisions: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for path in _safe_directory_entries(directory / "decisions"):
        if not path.is_file() or path.suffix != ".json":
            _fail("unexpected_study_directory_entry")
        parts = path.stem.split("--")
        if len(parts) != 2:
            _fail("invalid_decision_filename")
        interview_id = _expect_id(parts[0], "$/decision_filename/interview_id")
        reviewer_id = _expect_id(parts[1], "$/decision_filename/reviewer_id")
        decision = _expect_mapping(load_json_strict(path), "$/decision")
        if decision.get("reviewer_id") != reviewer_id:
            _fail("study_filename_identity_mismatch")
        decisions[interview_id].append(decision)

    return validate_study_bundle(
        profile=profile,
        trial_artifacts=trial_artifacts,
        trial_lock=trial_lock,
        recruitment_lock=recruitment_lock,
        roster=roster,
        events=events,
        role_decisions=role_decisions,
        interviews=interviews,
        packets=packets,
        decisions=decisions,
        resolutions=resolutions,
        classification_lock=classification_lock,
        recording_receipts=recording_receipts,
        withdrawal_receipts=withdrawal_receipts,
        protocol_deviations=protocol_deviations,
    )


def _validate_early_stop_study_directory(
    directory: pathlib.Path,
    profile: Mapping[str, Any],
    *,
    has_privacy_evidence: bool,
) -> Aggregate:
    trial_lock = _expect_mapping(
        load_json_strict(directory / "trial-lock.json"), "$/trial-lock"
    )
    recruitment_lock = _expect_mapping(
        load_json_strict(directory / "recruitment-lock.json"), "$/recruitment-lock"
    )
    early_stop = _expect_mapping(
        load_json_strict(directory / "early-stop.json"), "$/early-stop"
    )
    privacy_safety_evidence = (
        _expect_mapping(
            load_json_strict(directory / "privacy-safety-evidence.json"),
            "$/privacy-safety-evidence",
        )
        if has_privacy_evidence
        else None
    )
    roster = load_roster_csv(directory / "candidate-ledger.csv")
    events = _load_candidate_event_file(directory / "candidate-events.jsonl")

    artifact_directory = directory / "trial-artifacts"
    artifact_entries = _safe_directory_entries(artifact_directory)
    if {entry.name for entry in artifact_entries} != set(TRIAL_ARTIFACT_FILES.values()):
        _fail("trial_artifact_file_set_mismatch")
    trial_artifacts = {}
    for field, filename in TRIAL_ARTIFACT_FILES.items():
        path = artifact_directory / filename
        try:
            if not path.is_file():
                _fail("trial_artifact_not_regular_file")
            trial_artifacts[field] = path.read_bytes()
        except OSError:
            _fail("trial_artifact_read_failed")

    return validate_early_stop_study_bundle(
        profile=profile,
        trial_artifacts=trial_artifacts,
        trial_lock=trial_lock,
        recruitment_lock=recruitment_lock,
        roster=roster,
        events=events,
        role_decisions=_load_json_directory(
            directory / "role-decisions", internal_key="interview_id"
        ),
        interviews=_load_json_directory(
            directory / "interviews", internal_key="interview_id"
        ),
        early_stop=early_stop,
        privacy_safety_evidence=privacy_safety_evidence,
        recording_receipts=_load_json_directory(
            directory / "recording-deletion-receipts", internal_key="interview_id"
        ),
        withdrawal_receipts=_load_json_directory(
            directory / "withdrawal-deletion-receipts", internal_key="candidate_id"
        ),
        protocol_deviations=_load_json_directory(
            directory / "protocol-deviations", internal_key="deviation_id"
        ),
    )


def _load_json_line_strict(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_pairs_without_duplicates,
            parse_float=_reject_float,
            parse_constant=_reject_float,
        )
    except ValidationFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError):
        _fail("invalid_jsonl_record")


def _canonical_artifact_bytes(path: pathlib.Path) -> bytes:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        _fail("utf8_bom_not_allowed")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return canonical_json_bytes(load_json_strict(path))
    if suffix == ".jsonl":
        if b"\r" in raw:
            _fail("jsonl_must_use_lf")
        lines = raw.splitlines()
        if not lines or any(not line for line in lines):
            _fail("invalid_jsonl_record")
        return (
            b"\n".join(
                canonical_json_bytes(_load_json_line_strict(line)) for line in lines
            )
            + b"\n"
        )
    if suffix == ".csv" and b"\r" in raw:
        _fail("candidate_roster_must_use_lf")
    return raw


def build_artifact_manifest(
    base_directory: pathlib.Path, relative_paths: Sequence[str]
) -> ArtifactManifest:
    """Bind an explicit allowlist of private files without walking or exposing contents."""

    base = pathlib.Path(base_directory).resolve()
    if len(relative_paths) != len(set(relative_paths)):
        _fail("duplicate_manifest_path")
    entries = []
    for relative in relative_paths:
        if not isinstance(relative, str) or not relative:
            _fail("invalid_manifest_path")
        try:
            relative.encode("ascii")
        except UnicodeEncodeError:
            _fail("non_ascii_manifest_path")
        pure = pathlib.PurePosixPath(relative)
        if (
            pure.is_absolute()
            or pure.as_posix() != relative
            or any(part in ("", ".", "..") for part in pure.parts)
        ):
            _fail("invalid_manifest_path")
        path = base.joinpath(*pure.parts)
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(base)
        except (OSError, ValueError):
            _fail("manifest_path_outside_base")
        parent_chain = [path] + list(path.parents)
        if (
            any(
                component.is_symlink()
                for component in parent_chain
                if component != base
            )
            or not resolved.is_file()
        ):
            _fail("manifest_path_not_regular_file")
        try:
            payload = _canonical_artifact_bytes(resolved)
        except OSError:
            _fail("manifest_artifact_read_failed")
        entries.append(
            ManifestEntry(
                relative_path=pure.as_posix(),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    entries.sort(key=lambda entry: entry.relative_path.encode("utf-8"))
    manifest_bytes = b"".join(
        f"{entry.sha256}  {entry.relative_path}\n".encode("ascii") for entry in entries
    )
    return ArtifactManifest(
        root_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        entries=tuple(entries),
    )


def build_validated_study_manifest(
    directory: pathlib.Path, aggregate: Aggregate
) -> ArtifactManifest:
    """Bind the exact validated directory inventory and derived private aggregate."""

    directory = pathlib.Path(directory)
    top_entries = _safe_directory_entries(directory)
    if {entry.name for entry in top_entries} not in (
        FULL_STUDY_DIRECTORY_ENTRIES,
        EARLY_STOP_STUDY_DIRECTORY_ENTRIES,
        EARLY_STOP_PRIVACY_STUDY_DIRECTORY_ENTRIES,
    ):
        _fail("study_directory_inventory_mismatch")
    relative_paths = []
    for top_entry in top_entries:
        if top_entry.is_file():
            relative_paths.append(top_entry.name)
            continue
        for child in _safe_directory_entries(top_entry):
            if not child.is_file():
                _fail("unexpected_nested_study_directory")
            relative_paths.append(f"{top_entry.name}/{child.name}")
    artifact_manifest = build_artifact_manifest(directory, relative_paths)
    entries = list(artifact_manifest.entries)
    entries.append(
        ManifestEntry(
            relative_path="aggregate/private-aggregate.json",
            sha256=hashlib.sha256(
                canonical_json_bytes(dataclasses.asdict(aggregate))
            ).hexdigest(),
        )
    )
    entries.sort(key=lambda entry: entry.relative_path.encode("utf-8"))
    manifest_bytes = b"".join(
        f"{entry.sha256}  {entry.relative_path}\n".encode("ascii") for entry in entries
    )
    return ArtifactManifest(
        root_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        entries=tuple(entries),
    )


def validate_template_shapes(template_directory: pathlib.Path) -> None:
    """Keep checked-in draft shapes synchronized without treating them as live records."""

    directory = pathlib.Path(template_directory)
    shapes = {
        "dv01-trial-lock.json": (TRIAL_LOCK_KEYS, {}),
        "dv01-recruitment-lock.json": (
            RECRUITMENT_LOCK_KEYS,
            {"witness": WITNESS_KEYS},
        ),
        "dv01-role-decision.json": (ROLE_DECISION_KEYS, {}),
        "dv01-interview-record.json": (
            INTERVIEW_KEYS,
            {
                "administration": ADMINISTRATION_KEYS,
                "consent": CONSENT_KEYS,
                "incident": INCIDENT_KEYS,
                "exploratory_performance_incident": EXPLORATORY_KEYS,
                "pilot": PILOT_KEYS,
                "redaction_review": REDACTION_KEYS,
            },
        ),
        "dv01-classification-packet.json": (
            PACKET_KEYS,
            {"incident": PACKET_INCIDENT_KEYS},
        ),
        "dv01-classification-decision.json": (DECISION_KEYS, {}),
        "dv01-classification-resolution.json": (RESOLUTION_KEYS, {}),
        "dv01-classification-lock.json": (CLASSIFICATION_LOCK_KEYS, {}),
        "dv01-early-stop.json": (EARLY_STOP_KEYS, {}),
        "dv01-recording-deletion-receipt.json": (RECORDING_DELETION_KEYS, {}),
        "dv01-withdrawal-deletion-receipt.json": (WITHDRAWAL_DELETION_KEYS, {}),
        "dv01-privacy-safety-evidence.json": (PRIVACY_SAFETY_EVIDENCE_KEYS, {}),
        "dv01-protocol-deviation.json": (PROTOCOL_DEVIATION_KEYS, {}),
    }
    for filename, (top_keys, nested) in shapes.items():
        value = load_json_strict(directory / filename)
        mapping = _expect_keys(value, top_keys, f"$/{filename}")
        for field, keys in nested.items():
            _expect_keys(mapping[field], keys, f"$/{filename}/{field}")

    roster_header = load_roster_csv(directory / "dv01-candidate-ledger.csv")
    if len(roster_header) != 1:
        _fail("candidate_roster_template_row_count")
    event_raw = (directory / "dv01-candidate-events.jsonl").read_bytes()
    if b"\r" in event_raw or event_raw.count(b"\n") != 1:
        _fail("candidate_event_template_encoding")
    event = _load_json_line_strict(event_raw.rstrip(b"\n"))
    _expect_keys(event, CANDIDATE_EVENT_KEYS, "$/dv01-candidate-events.jsonl")
    report = (directory / "dv01-evidence-report.md").read_text(encoding="utf-8")
    required_report_fields = (
        "Trial-lock digest",
        "Recruitment-lock digest",
        "Classification-lock digest",
        "Denominator reliable",
        "Early-stop reason and numeric trigger",
        "Maximum completed organization-cluster size",
        "Maximum completed engine/project-cluster size",
    )
    if any(field not in report for field in required_report_fields):
        _fail("evidence_report_template_missing_field")


def decide_counts(
    *,
    included_count: int,
    denominator_reliable: bool,
    qualifying_count: int,
    heavy_qualifying_count: int,
    authorized_case_qualifying_count: int,
    all_requested_value_is_performance_only: bool,
    family_counts: Mapping[str, int],
    family_authorized_counts: Mapping[str, int],
    profile: Mapping[str, Any],
) -> str:
    """Apply the exhaustive integer-only decision table to already derived counts."""

    validate_policy(profile, live=True)
    for location, value in (
        ("included_count", included_count),
        ("qualifying_count", qualifying_count),
        ("heavy_qualifying_count", heavy_qualifying_count),
        ("authorized_case_qualifying_count", authorized_case_qualifying_count),
    ):
        _expect_int(
            value, f"$/{location}", 0, EXPECTED_DECISION_POLICY["included_denominator"]
        )
    _expect_bool(denominator_reliable, "$/denominator_reliable")
    _expect_bool(
        all_requested_value_is_performance_only,
        "$/all_requested_value_is_performance_only",
    )
    if heavy_qualifying_count > qualifying_count:
        _fail("heavy_count_not_subset_of_qualifying")
    if authorized_case_qualifying_count > qualifying_count:
        _fail("authorized_count_not_subset_of_qualifying")
    families = set(profile["controlled_values"]["qualifying_families"])
    if set(family_counts) != families or set(family_authorized_counts) != families:
        _fail("family_count_keys_mismatch")
    for family in families:
        _expect_int(
            family_counts[family],
            f"$/family_counts/{family}",
            0,
            EXPECTED_DECISION_POLICY["included_denominator"],
        )
        _expect_int(
            family_authorized_counts[family],
            f"$/family_authorized_counts/{family}",
            0,
            EXPECTED_DECISION_POLICY["included_denominator"],
        )
        if family_authorized_counts[family] > family_counts[family]:
            _fail("family_authorized_not_subset")
    if sum(family_counts.values()) != qualifying_count:
        _fail("family_counts_do_not_sum_to_qualifying")
    if sum(family_authorized_counts.values()) != authorized_case_qualifying_count:
        _fail("family_authorized_counts_do_not_sum")

    if (
        not denominator_reliable
        or included_count != EXPECTED_DECISION_POLICY["included_denominator"]
    ):
        return "INSUFFICIENT_EVIDENCE"
    stop = profile["decision_policy"]["stop"]
    continuation = profile["decision_policy"]["continue"]
    narrow = profile["decision_policy"]["narrow"]
    if (
        qualifying_count < stop["minimum_qualifying_to_avoid_stop"]
        or authorized_case_qualifying_count == 0
        or all_requested_value_is_performance_only
    ):
        return "STOP_BROAD_PRODUCT"
    if (
        qualifying_count >= continuation["minimum_qualifying"]
        and heavy_qualifying_count >= continuation["minimum_heavy_qualifying"]
        and authorized_case_qualifying_count >= continuation["minimum_authorized_cases"]
    ):
        return "CONTINUE"
    for family in sorted(families, key=lambda item: item.encode("utf-8")):
        if (
            qualifying_count >= narrow["minimum_qualifying"]
            and family_counts[family] >= narrow["minimum_family_cases"]
            and narrow["dominance_denominator"] * family_counts[family]
            >= narrow["dominance_numerator"] * qualifying_count
            and family_authorized_counts[family]
            >= narrow["minimum_authorized_cases_in_family"]
        ):
            return "NARROW"
    return "INSUFFICIENT_EVIDENCE"


def _evaluate_derived(
    records: Sequence[Mapping[str, Any]],
    final_classifications: Mapping[str, FinalClassification],
    profile: Mapping[str, Any],
    *,
    denominator_reliable: bool,
) -> Aggregate:
    """Aggregate classifications already derived by ``validate_study_bundle``."""

    validate_policy(profile, live=True)
    seen_interviews = set()
    seen_candidates = set()
    segment_counts: Counter[str] = Counter()
    for record in records:
        validate_interview(record, profile)
        interview_id = record["interview_id"]
        if interview_id in seen_interviews:
            _fail("duplicate_interview_id")
        seen_interviews.add(interview_id)
        candidate_id = record["candidate_id"]
        if candidate_id in seen_candidates:
            _fail("duplicate_candidate_id")
        seen_candidates.add(candidate_id)
        segment_counts[record["segment"]] += 1

    included_count = len(records)
    if set(final_classifications) != seen_interviews:
        _fail("classification_denominator_mismatch")
    for segment, count in segment_counts.items():
        if count > EXPECTED_SAMPLE["segment_slots"][segment]:
            _fail("included_segment_quota_exceeded")
    if (
        included_count == EXPECTED_DECISION_POLICY["included_denominator"]
        and dict(segment_counts) != EXPECTED_SAMPLE["segment_slots"]
    ):
        _fail("included_segment_quota_mismatch")

    qualifying_count = 0
    heavy_count = 0
    authorized_count = 0
    ambiguous_count = 0
    performance_count = 0
    family_counts: Counter[str] = Counter()
    family_authorized: Counter[str] = Counter()
    performance_only_requests = True
    over_four = set(profile["decision_policy"]["over_four_hours_effort_bands"])
    families = set(profile["controlled_values"]["qualifying_families"])
    classifications = set(profile["controlled_values"]["classifications"])

    for record in records:
        final = final_classifications[record["interview_id"]]
        if final.classification not in classifications:
            _fail("unknown_final_classification")
        if final.classification == "qualifying":
            if final.qualifying_family not in families:
                _fail("qualifying_final_missing_family")
            _validate_qualifying_packet(project_packet(record), final.qualifying_family)
            qualifying_count += 1
            family_counts[final.qualifying_family] += 1
            if record["incident"]["hands_on_diagnosis_effort_band"] in over_four:
                heavy_count += 1
            if record["pilot"]["evidence_level"] == "concrete_case_authorized":
                authorized_count += 1
                family_authorized[final.qualifying_family] += 1
        else:
            if final.qualifying_family is not None:
                _fail("nonqualifying_final_has_family")
            if final.classification == "ambiguous":
                ambiguous_count += 1
        if (
            record["incident"]["performance_only"]
            or record["exploratory_performance_incident"]["reported"]
        ):
            performance_count += 1
        if record["requested_value_categories"] != ["performance_measurement"]:
            performance_only_requests = False

    dominant_family = None
    if family_counts:
        dominant_family = min(
            family_counts,
            key=lambda family: (-family_counts[family], family.encode("utf-8")),
        )

    all_families = profile["controlled_values"]["qualifying_families"]
    complete_family_counts = {family: family_counts[family] for family in all_families}
    complete_family_authorized = {
        family: family_authorized[family] for family in all_families
    }
    decision = decide_counts(
        included_count=included_count,
        denominator_reliable=denominator_reliable,
        qualifying_count=qualifying_count,
        heavy_qualifying_count=heavy_count,
        authorized_case_qualifying_count=authorized_count,
        all_requested_value_is_performance_only=performance_only_requests,
        family_counts=complete_family_counts,
        family_authorized_counts=complete_family_authorized,
        profile=profile,
    )

    return Aggregate(
        decision=decision,
        included_count=included_count,
        outcome_counts_available=True,
        qualifying_count=qualifying_count,
        heavy_qualifying_count=heavy_count,
        authorized_case_qualifying_count=authorized_count,
        performance_only_participant_count=performance_count,
        ambiguous_count=ambiguous_count,
        family_counts=dict(
            sorted(family_counts.items(), key=lambda item: item[0].encode("utf-8"))
        ),
        dominant_family=dominant_family,
    )


def _command_check_policy(args: argparse.Namespace) -> int:
    profile = load_json_strict(args.policy)
    validate_policy(profile, live=args.live)
    print("DV01_POLICY_VALID")
    return 0


def _command_ratification_status(args: argparse.Namespace) -> int:
    profile = load_json_strict(args.policy)
    validate_policy(profile, live=False)
    blockers = ratification_blockers(profile)
    if blockers:
        for blocker in blockers:
            print(blocker)
        return 2
    print("DV01_RATIFIED")
    return 0


def _command_validate_roster(args: argparse.Namespace) -> int:
    profile = load_json_strict(args.policy)
    rows = load_roster_csv(args.roster)
    validate_roster(rows, profile)
    print(f"DV01_ROSTER_VALID sha256:{static_roster_digest(rows)}")
    return 0


def _command_validate_interview(args: argparse.Namespace) -> int:
    profile = load_json_strict(args.policy)
    record = load_json_strict(args.record)
    validate_interview(record, profile)
    print("DV01_INTERVIEW_VALID")
    return 0


def _command_check_templates(args: argparse.Namespace) -> int:
    validate_template_shapes(args.template_directory)
    print("DV01_TEMPLATES_VALID")
    return 0


def _command_validate_trial(args: argparse.Namespace) -> int:
    profile = load_json_strict(args.policy)
    aggregate = validate_study_directory(args.trial_directory, profile)
    manifest = build_validated_study_manifest(args.trial_directory, aggregate)
    output = {
        "aggregate": dataclasses.asdict(aggregate),
        "private_manifest_root_sha256": manifest.root_sha256,
    }
    print(json.dumps(output, sort_keys=True, separators=(",", ":")))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the offline DV-01 validation command line."""

    parser = argparse.ArgumentParser(
        description="Validate private DV-01 research records offline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check-policy", help="check policy structure")
    check.add_argument("policy", type=pathlib.Path)
    check.add_argument(
        "--live", action="store_true", help="require every human ratification input"
    )
    check.set_defaults(function=_command_check_policy)

    status = subparsers.add_parser(
        "ratification-status", help="list stable blocking field names"
    )
    status.add_argument("policy", type=pathlib.Path)
    status.set_defaults(function=_command_ratification_status)

    roster = subparsers.add_parser(
        "validate-roster", help="validate a frozen candidate roster"
    )
    roster.add_argument("policy", type=pathlib.Path)
    roster.add_argument("roster", type=pathlib.Path)
    roster.set_defaults(function=_command_validate_roster)

    interview = subparsers.add_parser(
        "validate-interview", help="validate one included interview"
    )
    interview.add_argument("policy", type=pathlib.Path)
    interview.add_argument("record", type=pathlib.Path)
    interview.set_defaults(function=_command_validate_interview)

    templates = subparsers.add_parser(
        "check-templates", help="check every checked-in draft shape"
    )
    templates.add_argument("template_directory", type=pathlib.Path)
    templates.set_defaults(function=_command_check_templates)

    trial = subparsers.add_parser(
        "validate-trial", help="validate and aggregate one complete private trial"
    )
    trial.add_argument("policy", type=pathlib.Path)
    trial.add_argument("trial_directory", type=pathlib.Path)
    trial.set_defaults(function=_command_validate_trial)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the offline validator with privacy-safe diagnostics."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except ValidationFailure as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
