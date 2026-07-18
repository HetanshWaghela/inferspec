"""Acceptance coverage for the fail-closed DV-01 research validator."""

from __future__ import annotations

import copy
import csv
import datetime as dt
import hashlib
import json
import pathlib
import tempfile
import unittest
from typing import Optional

import dv01_validator as dv01


ROOT = pathlib.Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policy" / "dv01-v0-draft.json"

SEGMENTS = (
    [("runtime_backend", "runtime_backend_implementation_or_release")] * 5
    + [("self_hosted_platform", "self_hosted_inference_platform_operation_or_release")]
    * 5
    + [
        (
            "conversion_publishing_quantization",
            "conversion_publishing_or_quantization_release",
        )
    ]
    * 3
    + [("serving_isolation_security", "serving_isolation_or_security_qualification")]
    * 2
)


def ratified_policy() -> dict:
    policy = dv01.load_json_strict(POLICY_PATH)
    policy["status"] = "ratified"
    policy["protocol_version"] = "dv01-v1"
    policy["ratification"] = {
        "approved_at_utc": "2026-07-18T00:00:00Z",
        "approved_by": "ARCHITECT-01",
        "consent_version": "CONSENT-01",
        "consent_sha256": hashlib.sha256(b"consent").hexdigest(),
        "encrypted_storage_system_id": "STORAGE-01",
        "identity_accessors": ["ARCHITECT-01"],
        "recruiters": ["RECRUITER-01"],
        "interviewers": ["INTERVIEWER-01"],
        "role_assessors": ["INTERVIEWER-01"],
        "early_stop_approver": "APPROVER-01",
        "deletion_verifiers": ["ARCHITECT-01"],
        "privacy_safety_verifiers": ["PRIVACY-VERIFIER-01"],
        "recording_permitted": False,
        "recording_accessors": [],
        "retention_deadline": "2027-01-18",
        "retention_policy_id": "RETENTION-01",
        "withdrawal_deadline": "2026-08-18",
        "withdrawal_policy_id": "WITHDRAWAL-01",
        "classifiers": ["REVIEWER-01", "REVIEWER-02"],
        "resolver": "RESOLVER-01",
        "sourcing_channels": ["CHANNEL-A", "CHANNEL-B"],
        "nonresponse_cadence_id": "CADENCE-01",
        "recruitment_message_sha256": hashlib.sha256(
            b"recruitment-message"
        ).hexdigest(),
        "role_rubric_sha256": hashlib.sha256(b"role-rubric").hexdigest(),
        "legal_privacy_review_id": "PRIVACY-01",
        "private_artifact_transfer_id": "TRANSFER-01",
        "pilot_evidence_interpretation_approved": True,
        "controlled_vocabulary_approved": True,
    }
    return policy


def valid_interview(policy: dict, index: int = 1) -> dict:
    segment, role_scope = SEGMENTS[index - 1]
    return {
        "schema": "inferspec.dv01-interview-record",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "trial_id": "TRIAL-01",
        "interview_id": f"INTERVIEW-{index:02d}",
        "candidate_id": f"CANDIDATE-{index:02d}",
        "segment": segment,
        "role_decision_sha256": "d" * 64,
        "administration": {
            "interview_date_band": "within_0_to_3_months",
            "completed_at_utc": "2026-07-18T10:45:00Z",
            "interviewer_id": "INTERVIEWER-01",
            "duration_minutes": 45,
            "role_scope_category": role_scope,
            "release_or_runtime_decision_responsibility": True,
        },
        "consent": {
            "consent_version": policy["ratification"]["consent_version"],
            "consent_sha256": policy["ratification"]["consent_sha256"],
            "collected_at_utc": "2026-07-18T09:59:00Z",
            "collected_before_incident_questions": True,
            "notes": True,
            "pseudonymous_private_storage": True,
            "recording": False,
            "anonymized_aggregation": True,
            "follow_up": False,
            "private_pilot_discussion": True,
            "direct_quote": False,
            "withdrawal_right_acknowledged": True,
            "confidentiality_level": "confidential_anonymized",
            "withdrawal_deadline": "2026-08-18",
            "retention_deadline": "2027-01-18",
        },
        "incident": {
            "occurred_in_previous_12_months": True,
            "date_band": "within_0_to_3_months",
            "change_trigger_category": "runtime_upgrade",
            "observed_outcome_category": "incorrect_output",
            "affected_boundary": "runtime_math_or_backend_correctness",
            "qualifying_family_candidate": "runtime_math_or_backend_correctness",
            "discovery_channel": "release_qualification_check",
            "current_workflow_category": "manual_reproduction_and_localization",
            "tools_used_categories": ["engine_native_tests", "local_scripts"],
            "disabled_pinned_rebuilt_or_rolled_back_categories": ["pinned_version"],
            "accepted_evidence_category": "deterministic_minimal_reproducer",
            "missing_prevention_check_category": "cross_version_correctness_check",
            "reproduction_effort_band": "over_1_to_4h",
            "localization_effort_band": "over_4_to_8h",
            "hands_on_diagnosis_effort_band": "over_4_to_8h",
            "elapsed_wait_time_band": "over_1_to_4h",
            "machine_execution_time_band": "0_to_1h",
            "people_involved_band": "one",
            "false_leads_count_band": "one_to_two",
            "performance_only": False,
            "release_or_upgrade_decision_changed": True,
            "artifact_sharing_constraint_category": "private_redacted_only",
        },
        "exploratory_performance_incident": {
            "reported": False,
            "change_trigger_category": "none_reported",
            "observed_outcome_category": "none_reported",
            "hands_on_diagnosis_effort_band": "unknown",
        },
        "requested_value_categories": ["correctness_qualification"],
        "pilot": {
            "case_reference_id": f"CASE-{index:02d}",
            "historical_case_exists": True,
            "participant_controls_or_can_authorize_case": True,
            "case_can_be_shared_publicly": False,
            "case_can_be_used_privately": True,
            "concrete_follow_up_committed": True,
            "evidence_level": "concrete_case_authorized",
            "sharing_conditions_category": "approved_private_transfer_required",
        },
        "redaction_review": {
            "contains_direct_identifier": False,
            "contains_secret_or_customer_data": False,
            "safe_for_private_pseudonymous_export": True,
        },
    }


def valid_role_decision(policy: dict, index: int = 1) -> dict:
    segment, role_scope = SEGMENTS[index - 1]
    slot_prefix = {
        "runtime_backend": "RB",
        "self_hosted_platform": "SP",
        "conversion_publishing_quantization": "CPQ",
        "serving_isolation_security": "SIS",
    }[segment]
    segment_start = {"RB": 0, "SP": 5, "CPQ": 10, "SIS": 13}[slot_prefix]
    return {
        "schema": "inferspec.dv01-role-decision",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "trial_id": "TRIAL-01",
        "candidate_id": f"CANDIDATE-{index:02d}",
        "interview_id": f"INTERVIEW-{index:02d}",
        "slot_id": f"{slot_prefix}-{index - segment_start:02d}",
        "segment": segment,
        "question_1_completed_at": "2026-07-18T10:00:00Z",
        "decision_at": "2026-07-18T10:01:00Z",
        "incident_questions_started_at": "2026-07-18T10:02:00Z",
        "assessor_id": "INTERVIEWER-01",
        "decision": "qualified",
        "reason_code": "matches_frozen_role_rubric",
        "role_scope_category": role_scope,
        "release_or_runtime_decision_responsibility": True,
    }


def qualifying_decision(policy: dict, packet: dict, reviewer: str) -> dict:
    return {
        "schema": "inferspec.dv01-classification-decision",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "packet_sha256": dv01.sha256_canonical(packet),
        "reviewer_id": reviewer,
        "decided_at_utc": "2026-07-18T12:00:00Z",
        "classification": "qualifying",
        "qualifying_family": "runtime_math_or_backend_correctness",
        "reason_code": "meets_all_qualification_criteria",
    }


def valid_roster(policy: dict) -> list[dict[str, str]]:
    rows = []
    segment_slots = (
        ("runtime_backend", "RB", 5),
        ("self_hosted_platform", "SP", 5),
        ("conversion_publishing_quantization", "CPQ", 3),
        ("serving_isolation_security", "SIS", 2),
    )
    candidate_number = 0
    for segment, prefix, count in segment_slots:
        for slot_number in range(1, count + 1):
            candidate_number += 1
            rows.append(
                {
                    "candidate_id": f"CANDIDATE-{candidate_number:02d}",
                    "slot_id": f"{prefix}-{slot_number:02d}",
                    "segment": segment,
                    "sourcing_channel": policy["ratification"]["sourcing_channels"][
                        candidate_number % 2
                    ],
                    "ordered_rank_within_slot": "0",
                    "prelisted_at": "2026-07-18T00:00:00Z",
                    "known_relevant_public_issue_author": "false",
                    "organization_cluster_id": f"ORG-{(candidate_number - 1) // 2 + 1:02d}",
                    "engine_project_cluster_id": f"PROJECT-{(candidate_number - 1) // 4 + 1:02d}",
                    "selector_prior_knowledge": "none",
                    "selector_prior_knowledge_attested": "true",
                }
            )
    return rows


def valid_trial_artifacts() -> dict[str, bytes]:
    return {
        "protocol_sha256": b"protocol",
        "consent_sha256": b"consent",
        "interview_script_sha256": b"interview-script",
        "validator_sha256": b"validator",
        "schema_bundle_sha256": b"schema-bundle",
        "role_rubric_sha256": b"role-rubric",
        "aggregation_implementation_sha256": b"aggregation-implementation",
        "recruitment_message_sha256": b"recruitment-message",
        "cluster_normalization_sha256": b"cluster-normalization",
    }


def valid_trial_lock(policy: dict) -> dict:
    artifacts = valid_trial_artifacts()
    return {
        "schema": "inferspec.dv01-trial-lock",
        "schema_version": 0,
        "trial_id": "TRIAL-01",
        "protocol_version": policy["protocol_version"],
        "protocol_commit": "1" * 40,
        "protocol_sha256": hashlib.sha256(artifacts["protocol_sha256"]).hexdigest(),
        "profile_sha256": dv01.sha256_canonical(policy),
        "consent_version": policy["ratification"]["consent_version"],
        "consent_sha256": policy["ratification"]["consent_sha256"],
        "interview_script_sha256": hashlib.sha256(
            artifacts["interview_script_sha256"]
        ).hexdigest(),
        "validator_sha256": hashlib.sha256(artifacts["validator_sha256"]).hexdigest(),
        "schema_bundle_sha256": hashlib.sha256(
            artifacts["schema_bundle_sha256"]
        ).hexdigest(),
        "role_rubric_sha256": policy["ratification"]["role_rubric_sha256"],
        "aggregation_implementation_sha256": hashlib.sha256(
            artifacts["aggregation_implementation_sha256"]
        ).hexdigest(),
        "recruitment_message_sha256": policy["ratification"][
            "recruitment_message_sha256"
        ],
        "cluster_normalization_sha256": hashlib.sha256(
            artifacts["cluster_normalization_sha256"]
        ).hexdigest(),
        "nonresponse_cadence_id": policy["ratification"]["nonresponse_cadence_id"],
        "created_at_utc": "2026-07-18T01:00:00Z",
        "approved_by": policy["ratification"]["approved_by"],
        "approval_attestation_id": "ATTESTATION-01",
    }


def valid_recruitment_lock(
    policy: dict, roster: list[dict[str, str]], trial_lock: dict
) -> dict:
    lock = {
        "schema": "inferspec.dv01-recruitment-lock",
        "schema_version": 0,
        "trial_id": trial_lock["trial_id"],
        "protocol_version": policy["protocol_version"],
        "trial_lock_sha256": dv01.sha256_canonical(trial_lock),
        "roster_sha256": dv01.static_roster_digest(roster),
        "channel_slot_quotas": {"CHANNEL-A": 7, "CHANNEL-B": 8},
        "cluster_normalization_sha256": trial_lock["cluster_normalization_sha256"],
        "created_at_utc": "2026-07-18T02:00:00Z",
        "witness": {
            "method": "signed_witness",
            "witness_id": "WITNESS-01",
            "witnessed_at_utc": "2026-07-18T02:01:00Z",
            "attestation_sha256": "8" * 64,
        },
    }
    lock["witness"]["attestation_sha256"] = dv01.sha256_canonical(
        dv01.recruitment_witness_payload(lock)
    )
    return lock


def consent_exclusion_digest(policy: dict, candidate_id: str, interview_id: str) -> str:
    return dv01.sha256_canonical(
        {
            "schema": "inferspec.dv01-consent-exclusion-evidence",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "candidate_id": candidate_id,
            "interview_id": interview_id,
            "consent_version": policy["ratification"]["consent_version"],
            "consent_sha256": policy["ratification"]["consent_sha256"],
            "required_consent_granted": False,
        }
    )


def candidate_event(
    policy: dict,
    sequence: int,
    event_type: str,
    previous: Optional[dict],
    *,
    candidate_id: str = "CANDIDATE-01",
    reason_code: Optional[str] = None,
    evidence_sha256: Optional[str] = None,
    occurred_at_utc: Optional[str] = None,
    interview_id: Optional[str] = None,
) -> dict:
    default_reasons = {
        "cluster_cap_skipped": "frozen_cluster_cap_would_be_exceeded",
        "contacted": "outreach_sent",
        "nonresponsive": "frozen_cadence_exhausted",
        "recording_created": "participant_consented_recording",
        "role_excluded": "insufficient_role_evidence",
        "scheduled": "interview_scheduled",
        "role_qualified": "matches_frozen_role_rubric",
        "completed": "interview_completed",
        "consent_excluded": "required_consent_not_granted",
        "withdrawn": "participant_withdrew",
    }
    actor_by_event = {
        "cluster_cap_skipped": "RECRUITER-01",
        "contacted": "RECRUITER-01",
        "nonresponsive": "RECRUITER-01",
        "recording_created": "INTERVIEWER-01",
        "role_excluded": "INTERVIEWER-01",
        "scheduled": "RECRUITER-01",
        "role_qualified": "INTERVIEWER-01",
        "completed": "INTERVIEWER-01",
        "consent_excluded": "INTERVIEWER-01",
        "withdrawn": "INTERVIEWER-01",
    }
    if occurred_at_utc is None:
        occurred = dt.datetime(
            2026, 7, 18, 2, 2, tzinfo=dt.timezone.utc
        ) + dt.timedelta(minutes=sequence)
        occurred_at_utc = occurred.strftime("%Y-%m-%dT%H:%M:%SZ")
    if interview_id is None and event_type in {
        "role_qualified",
        "completed",
        "consent_excluded",
        "recording_created",
        "role_excluded",
        "withdrawn",
    }:
        interview_id = f"INTERVIEW-{int(candidate_id.rsplit('-', 1)[1]):02d}"
    return {
        "schema": "inferspec.dv01-candidate-event",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "trial_id": "TRIAL-01",
        "event_id": f"EVENT-{sequence:02d}",
        "event_sequence": sequence,
        "previous_event_sha256": None
        if previous is None
        else dv01.sha256_canonical(previous),
        "candidate_id": candidate_id,
        "event_type": event_type,
        "occurred_at_utc": occurred_at_utc,
        "actor_id": actor_by_event[event_type],
        "reason_code": reason_code or default_reasons[event_type],
        "interview_id": interview_id,
        "evidence_sha256": evidence_sha256,
    }


def valid_study_bundle(policy: dict) -> dict:
    roster = valid_roster(policy)
    trial_lock = valid_trial_lock(policy)
    recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
    events = []
    role_decisions = {}
    interviews = {}
    packets = {}
    decisions = {}
    resolutions = {}
    for index in range(1, 16):
        interview_id = f"INTERVIEW-{index:02d}"
        candidate_id = f"CANDIDATE-{index:02d}"
        role = valid_role_decision(policy, index)
        interview = valid_interview(policy, index)
        interview["role_decision_sha256"] = dv01.sha256_canonical(role)
        packet = dv01.project_packet(interview)
        role_decisions[interview_id] = role
        interviews[interview_id] = interview
        packets[interview_id] = packet
        decisions[interview_id] = [
            qualifying_decision(policy, packet, "REVIEWER-01"),
            qualifying_decision(policy, packet, "REVIEWER-02"),
        ]
        for event_type, evidence in (
            ("contacted", None),
            ("role_qualified", dv01.sha256_canonical(role)),
            ("completed", dv01.sha256_canonical(interview)),
        ):
            occurred = dt.datetime(
                2026, 7, 18, 11, 0, tzinfo=dt.timezone.utc
            ) + dt.timedelta(minutes=len(events))
            events.append(
                candidate_event(
                    policy,
                    len(events),
                    event_type,
                    events[-1] if events else None,
                    candidate_id=candidate_id,
                    evidence_sha256=evidence,
                    occurred_at_utc=occurred.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    interview_id=interview_id
                    if event_type in {"role_qualified", "completed"}
                    else None,
                )
            )
    classification_lock = {
        "schema": "inferspec.dv01-classification-lock",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "trial_id": "TRIAL-01",
        "packet_manifest_root_sha256": dv01.object_manifest_root(packets),
        "decision_manifest_root_sha256": dv01.object_manifest_root(
            {
                f"{interview_id}/{decision['reviewer_id']}": decision
                for interview_id, interview_decisions in decisions.items()
                for decision in interview_decisions
            }
        ),
        "resolution_manifest_root_sha256": dv01.object_manifest_root(resolutions),
        "included_interview_ids_sha256": dv01.sha256_canonical(sorted(interviews)),
        "created_at_utc": "2026-07-18T13:00:00Z",
        "created_by": "RESOLVER-01",
        "pilot_data_not_joined_attestation": True,
    }
    return {
        "profile": policy,
        "trial_artifacts": valid_trial_artifacts(),
        "trial_lock": trial_lock,
        "recruitment_lock": recruitment_lock,
        "roster": roster,
        "events": events,
        "role_decisions": role_decisions,
        "interviews": interviews,
        "packets": packets,
        "decisions": decisions,
        "resolutions": resolutions,
        "classification_lock": classification_lock,
        "recording_receipts": {},
        "withdrawal_receipts": {},
        "protocol_deviations": {},
    }


def valid_early_stop_bundle(policy: dict) -> dict:
    roster = valid_roster(policy)
    trial_lock = valid_trial_lock(policy)
    recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
    events = []
    role_decisions = {}
    for index in range(1, 4):
        candidate_id = f"CANDIDATE-{index:02d}"
        interview_id = f"INTERVIEW-{index:02d}"
        role = valid_role_decision(policy, index)
        role["incident_questions_started_at"] = None
        role_decisions[interview_id] = role
        for event_type, evidence in (
            ("contacted", None),
            ("role_qualified", dv01.sha256_canonical(role)),
            (
                "consent_excluded",
                consent_exclusion_digest(policy, candidate_id, interview_id),
            ),
        ):
            occurred = dt.datetime(
                2026, 7, 18, 11, 0, tzinfo=dt.timezone.utc
            ) + dt.timedelta(minutes=len(events))
            events.append(
                candidate_event(
                    policy,
                    len(events),
                    event_type,
                    events[-1] if events else None,
                    candidate_id=candidate_id,
                    evidence_sha256=evidence,
                    occurred_at_utc=occurred.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    interview_id=interview_id
                    if event_type in {"role_qualified", "consent_excluded"}
                    else None,
                )
            )
    early_stop = {
        "schema": "inferspec.dv01-early-stop",
        "schema_version": 0,
        "protocol_version": policy["protocol_version"],
        "trial_id": "TRIAL-01",
        "reason_code": "consent_process_failure",
        "trigger_metric": "consent_exclusion_count",
        "observed_count": 3,
        "required_count": 3,
        "candidate_event_root_sha256": dv01.candidate_event_root(events),
        "supporting_evidence_sha256": None,
        "proposed_at_utc": "2026-07-18T12:00:00Z",
        "approved_at_utc": "2026-07-18T12:01:00Z",
        "approver_id": "APPROVER-01",
        "outcome_data_not_inspected_attestation": True,
        "decision": "INSUFFICIENT_EVIDENCE",
    }
    return {
        "profile": policy,
        "trial_artifacts": valid_trial_artifacts(),
        "trial_lock": trial_lock,
        "recruitment_lock": recruitment_lock,
        "roster": roster,
        "events": events,
        "role_decisions": role_decisions,
        "interviews": {},
        "early_stop": early_stop,
        "privacy_safety_evidence": None,
        "recording_receipts": {},
        "withdrawal_receipts": {},
        "protocol_deviations": {},
    }


def write_study_directory(directory: pathlib.Path, bundle: dict) -> None:
    def write_json(path: pathlib.Path, value: object) -> None:
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    write_json(directory / "trial-lock.json", bundle["trial_lock"])
    write_json(directory / "recruitment-lock.json", bundle["recruitment_lock"])
    is_early_stop = "early_stop" in bundle
    if is_early_stop:
        write_json(directory / "early-stop.json", bundle["early_stop"])
        if bundle["privacy_safety_evidence"] is not None:
            write_json(
                directory / "privacy-safety-evidence.json",
                bundle["privacy_safety_evidence"],
            )
    else:
        write_json(
            directory / "classification-lock.json", bundle["classification_lock"]
        )
    with (directory / "candidate-ledger.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=dv01.ROSTER_HEADER, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(bundle["roster"])
    (directory / "candidate-events.jsonl").write_text(
        "".join(
            json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
            for event in bundle["events"]
        ),
        encoding="utf-8",
    )
    artifact_directory = directory / "trial-artifacts"
    artifact_directory.mkdir()
    for field, filename in dv01.TRIAL_ARTIFACT_FILES.items():
        (artifact_directory / filename).write_bytes(bundle["trial_artifacts"][field])
    for name in (
        "role-decisions",
        "interviews",
        "recording-deletion-receipts",
        "withdrawal-deletion-receipts",
        "protocol-deviations",
    ):
        (directory / name).mkdir()
    if not is_early_stop:
        for name in ("packets", "decisions", "resolutions"):
            (directory / name).mkdir()
    for interview_id, value in bundle["role_decisions"].items():
        write_json(directory / "role-decisions" / f"{interview_id}.json", value)
    for interview_id, value in bundle["interviews"].items():
        write_json(directory / "interviews" / f"{interview_id}.json", value)
    if not is_early_stop:
        for interview_id, value in bundle["packets"].items():
            write_json(directory / "packets" / f"{interview_id}.json", value)
        for interview_id, values in bundle["decisions"].items():
            for value in values:
                write_json(
                    directory
                    / "decisions"
                    / f"{interview_id}--{value['reviewer_id']}.json",
                    value,
                )
        for interview_id, value in bundle["resolutions"].items():
            write_json(directory / "resolutions" / f"{interview_id}.json", value)
    for interview_id, value in bundle["recording_receipts"].items():
        write_json(
            directory / "recording-deletion-receipts" / f"{interview_id}.json",
            value,
        )
    for candidate_id, value in bundle["withdrawal_receipts"].items():
        write_json(
            directory / "withdrawal-deletion-receipts" / f"{candidate_id}.json",
            value,
        )
    for deviation_id, value in bundle["protocol_deviations"].items():
        write_json(directory / "protocol-deviations" / f"{deviation_id}.json", value)


class PolicyTests(unittest.TestCase):
    def test_draft_is_structurally_valid_but_live_use_is_blocked(self) -> None:
        draft = dv01.load_json_strict(POLICY_PATH)
        dv01.validate_policy(draft, live=False)
        blockers = dv01.ratification_blockers(draft)
        self.assertIn("ratification.encrypted_storage_system_id", blockers)
        self.assertIn("ratification.consent_sha256", blockers)
        self.assertIn("ratification.classifiers", blockers)
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_policy(draft, live=True)

    def test_normative_threshold_mutation_fails_closed(self) -> None:
        policy = ratified_policy()
        policy["decision_policy"]["continue"]["minimum_qualifying"] = 7
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_policy(policy, live=True)

        policy = ratified_policy()
        policy["ratification"]["classifiers"][0] = "ARCHITECT-01"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_policy(policy, live=True)


class StrictInputTests(unittest.TestCase):
    def test_all_checked_in_templates_match_the_validator_shapes(self) -> None:
        dv01.validate_template_shapes(ROOT / "templates")

    def test_duplicate_json_key_is_rejected_without_echoing_value(self) -> None:
        secret = "synthetic-secret-never-print"
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "duplicate.json"
            path.write_text(
                f'{{"schema":"{secret}","schema":"second"}}', encoding="utf-8"
            )
            with self.assertRaises(dv01.ValidationFailure) as caught:
                dv01.load_json_strict(path)
        self.assertNotIn(secret, str(caught.exception))

    def test_unknown_and_missing_fields_are_rejected(self) -> None:
        policy = ratified_policy()
        record = valid_interview(policy)
        record["unexpected"] = "synthetic-secret-never-print"
        with self.assertRaises(dv01.ValidationFailure) as caught:
            dv01.validate_interview(record, policy)
        self.assertNotIn("synthetic-secret-never-print", str(caught.exception))
        record = valid_interview(policy)
        del record["pilot"]
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)


class RoleAndConsentTests(unittest.TestCase):
    def test_role_decision_is_frozen_before_incident_questions(self) -> None:
        policy = ratified_policy()
        decision = valid_role_decision(policy)
        dv01.validate_role_decision(decision, policy)
        decision["decision_at"] = "2026-07-18T10:03:00Z"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_role_decision(decision, policy)

        decision = valid_role_decision(policy)
        decision["assessor_id"] = "UNFROZEN-ASSESSOR"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_role_decision(decision, policy)

        record = valid_interview(policy)
        record["administration"]["interviewer_id"] = "UNFROZEN-INTERVIEWER"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)

    def test_every_required_consent_is_fail_closed_and_optional_consent_is_optional(
        self,
    ) -> None:
        policy = ratified_policy()
        required = (
            "collected_before_incident_questions",
            "notes",
            "pseudonymous_private_storage",
            "anonymized_aggregation",
            "withdrawal_right_acknowledged",
        )
        for field in required:
            with self.subTest(field=field):
                record = valid_interview(policy)
                record["consent"][field] = False
                with self.assertRaises(dv01.ValidationFailure):
                    dv01.validate_interview(record, policy)

        record = valid_interview(policy)
        record["consent"]["recording"] = False
        record["consent"]["follow_up"] = False
        record["consent"]["direct_quote"] = False
        dv01.validate_interview(record, policy)

        record = valid_interview(policy)
        record["consent"]["withdrawal_deadline"] = "2098-01-01"
        record["consent"]["retention_deadline"] = "2099-01-01"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)

        bundle = valid_study_bundle(policy)
        bundle["interviews"]["INTERVIEW-01"]["consent"]["collected_at_utc"] = (
            "2026-07-18T10:03:00Z"
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**bundle)

    def test_identifier_and_redaction_controls_reject_private_data(self) -> None:
        policy = ratified_policy()
        record = valid_interview(policy)
        record["candidate_id"] = "person@example.com"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)
        record = valid_interview(policy)
        record["redaction_review"]["contains_secret_or_customer_data"] = True
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)


class PilotAndClassificationTests(unittest.TestCase):
    def test_authorized_case_truth_table_is_enforced(self) -> None:
        policy = ratified_policy()
        for field in (
            "historical_case_exists",
            "participant_controls_or_can_authorize_case",
            "case_can_be_used_privately",
            "concrete_follow_up_committed",
        ):
            with self.subTest(field=field):
                record = valid_interview(policy)
                record["pilot"][field] = False
                with self.assertRaises(dv01.ValidationFailure):
                    dv01.validate_interview(record, policy)

        record = valid_interview(policy)
        record["consent"]["private_pilot_discussion"] = False
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_interview(record, policy)

    def test_packet_is_an_exact_pilot_blind_projection(self) -> None:
        policy = ratified_policy()
        record = valid_interview(policy)
        packet = dv01.project_packet(record)
        dv01.validate_packet(packet, record, policy)
        encoded = json.dumps(packet, sort_keys=True)
        for forbidden in (
            "candidate_id",
            "consent",
            "pilot",
            "requested_value_categories",
            "recording",
            "qualifying_family_candidate",
        ):
            self.assertNotIn(forbidden, encoded)
        tampered = copy.deepcopy(packet)
        tampered["incident"]["performance_only"] = True
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_packet(tampered, record, policy)

    def test_resolution_is_deterministic_and_cannot_override_agreement(self) -> None:
        policy = ratified_policy()
        record = valid_interview(policy)
        packet = dv01.project_packet(record)
        first = qualifying_decision(policy, packet, "REVIEWER-01")
        second = qualifying_decision(policy, packet, "REVIEWER-02")
        final = dv01.resolve_classification(packet, [first, second], None, policy)
        self.assertEqual(final.classification, "qualifying")
        with self.assertRaises(dv01.ValidationFailure):
            dv01.resolve_classification(packet, [first, second], {}, policy)

        ambiguous_record = valid_interview(policy)
        ambiguous_record["incident"]["observed_outcome_category"] = "other"
        packet = dv01.project_packet(ambiguous_record)
        first = qualifying_decision(policy, packet, "REVIEWER-01")
        first["classification"] = "ambiguous"
        first["qualifying_family"] = None
        first["reason_code"] = "insufficient_incident_evidence"
        second = qualifying_decision(policy, packet, "REVIEWER-02")
        second["classification"] = "nonqualifying"
        second["qualifying_family"] = None
        second["reason_code"] = "outcome_outside_initial_wedge"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.resolve_classification(packet, [first, second], None, policy)

        resolution = {
            "schema": "inferspec.dv01-classification-resolution",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "packet_sha256": dv01.sha256_canonical(packet),
            "reviewer_1_decision_sha256": dv01.sha256_canonical(first),
            "reviewer_2_decision_sha256": dv01.sha256_canonical(second),
            "resolved_at_utc": "2026-07-18T12:30:00Z",
            "classification": "ambiguous",
            "qualifying_family": None,
            "reason_code": "reviewer_disagreement_unresolved",
            "resolver_id": "RESOLVER-01",
        }
        final = dv01.resolve_classification(packet, [first, second], resolution, policy)
        self.assertEqual(final.classification, "ambiguous")

    def test_qualifying_classification_requires_packet_criteria_and_family(
        self,
    ) -> None:
        policy = ratified_policy()
        record = valid_interview(policy)
        record["incident"]["performance_only"] = True
        record["incident"]["observed_outcome_category"] = "performance_only"
        packet = dv01.project_packet(record)
        decision = qualifying_decision(policy, packet, "REVIEWER-01")
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_classification_decision(decision, packet, policy)

    def test_nonqualifying_reason_must_match_a_failed_packet_predicate(self) -> None:
        policy = ratified_policy()
        packet = dv01.project_packet(valid_interview(policy))
        decision = qualifying_decision(policy, packet, "REVIEWER-01")
        decision["classification"] = "nonqualifying"
        decision["qualifying_family"] = None
        decision["reason_code"] = "outside_12_month_window"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_classification_decision(decision, packet, policy)

        expected_variation = valid_interview(policy)
        expected_variation["incident"]["observed_outcome_category"] = (
            "expected_numerical_variation"
        )
        packet = dv01.project_packet(expected_variation)
        decision = qualifying_decision(policy, packet, "REVIEWER-01")
        decision["classification"] = "nonqualifying"
        decision["qualifying_family"] = None
        decision["reason_code"] = "expected_variation"
        dv01.validate_classification_decision(decision, packet, policy)

        clear_outside = valid_interview(policy)
        clear_outside["incident"]["occurred_in_previous_12_months"] = False
        clear_outside["incident"]["date_band"] = "older_than_12_months"
        packet = dv01.project_packet(clear_outside)
        decision = qualifying_decision(policy, packet, "REVIEWER-01")
        decision["classification"] = "ambiguous"
        decision["qualifying_family"] = None
        decision["reason_code"] = "insufficient_incident_evidence"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_classification_decision(decision, packet, policy)


class RosterTests(unittest.TestCase):
    def test_exact_slot_quotas_and_static_digest_are_order_independent(self) -> None:
        policy = ratified_policy()
        rows = valid_roster(policy)
        dv01.validate_roster(rows, policy)
        self.assertEqual(
            dv01.static_roster_digest(rows),
            dv01.static_roster_digest(list(reversed(rows))),
        )

    def test_rank_gaps_duplicate_candidates_and_identifier_leaks_fail(self) -> None:
        policy = ratified_policy()
        rows = valid_roster(policy)
        alternate = copy.deepcopy(rows[0])
        alternate["candidate_id"] = "CANDIDATE-99"
        alternate["ordered_rank_within_slot"] = "2"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_roster(rows + [alternate], policy)

        rows = valid_roster(policy)
        rows[1]["candidate_id"] = rows[0]["candidate_id"]
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_roster(rows, policy)

    def test_incident_informed_threshold_roster_is_rejected(self) -> None:
        policy = ratified_policy()
        for prior_knowledge in ("known_private_incident", "unknown"):
            rows = valid_roster(policy)
            rows[0]["selector_prior_knowledge"] = prior_knowledge
            with self.subTest(prior_knowledge=prior_knowledge):
                with self.assertRaises(dv01.ValidationFailure):
                    dv01.validate_roster(rows, policy)

        rows = valid_roster(policy)
        alternate = copy.deepcopy(rows[0])
        alternate["candidate_id"] = "CANDIDATE-99"
        alternate["ordered_rank_within_slot"] = "1"
        alternate["selector_prior_knowledge"] = "known_private_incident"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_roster(rows + [alternate], policy)


class LockAndEventTests(unittest.TestCase):
    def test_trial_and_recruitment_locks_bind_policy_roster_and_independent_witness(
        self,
    ) -> None:
        policy = ratified_policy()
        roster = valid_roster(policy)
        trial_lock = valid_trial_lock(policy)
        dv01.validate_trial_lock(trial_lock, policy)
        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        dv01.validate_recruitment_lock(recruitment_lock, trial_lock, roster, policy)

        changed_roster = copy.deepcopy(roster)
        changed_roster[0]["selector_prior_knowledge"] = "known_public_incident"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_recruitment_lock(
                recruitment_lock, trial_lock, changed_roster, policy
            )

        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        recruitment_lock["witness"]["witnessed_at_utc"] = "2026-07-18T01:59:00Z"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_recruitment_lock(recruitment_lock, trial_lock, roster, policy)

        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        recruitment_lock["witness"]["attestation_sha256"] = "0" * 64
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_recruitment_lock(recruitment_lock, trial_lock, roster, policy)

        bundle = valid_study_bundle(policy)
        bundle["recruitment_lock"]["cluster_normalization_sha256"] = "a" * 64
        bundle["recruitment_lock"]["witness"]["attestation_sha256"] = (
            dv01.sha256_canonical(
                dv01.recruitment_witness_payload(bundle["recruitment_lock"])
            )
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**bundle)

        bundle = valid_study_bundle(policy)
        bundle["profile"]["ratification"]["recruitment_message_sha256"] = "a" * 64
        bundle["trial_lock"]["profile_sha256"] = dv01.sha256_canonical(
            bundle["profile"]
        )
        bundle["recruitment_lock"]["trial_lock_sha256"] = dv01.sha256_canonical(
            bundle["trial_lock"]
        )
        bundle["recruitment_lock"]["witness"]["attestation_sha256"] = (
            dv01.sha256_canonical(
                dv01.recruitment_witness_payload(bundle["recruitment_lock"])
            )
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**bundle)

    def test_candidate_events_are_append_only_and_role_is_frozen_before_completion(
        self,
    ) -> None:
        policy = ratified_policy()
        roster = valid_roster(policy)
        trial_lock = valid_trial_lock(policy)
        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        events = []
        for event_type, evidence in (
            ("contacted", None),
            ("scheduled", None),
            ("role_qualified", "d" * 64),
            ("completed", "e" * 64),
        ):
            events.append(
                candidate_event(
                    policy,
                    len(events),
                    event_type,
                    events[-1] if events else None,
                    evidence_sha256=evidence,
                )
            )
        state = dv01.validate_candidate_events(events, roster, recruitment_lock, policy)
        self.assertEqual(state["CANDIDATE-01"].terminal_status, "completed")

        tampered = copy.deepcopy(events)
        tampered[1]["previous_event_sha256"] = "f" * 64
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_candidate_events(tampered, roster, recruitment_lock, policy)

        missing_role = [events[0], events[1]]
        missing_role.append(
            candidate_event(
                policy, 2, "completed", missing_role[-1], evidence_sha256="e" * 64
            )
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_candidate_events(
                missing_role, roster, recruitment_lock, policy
            )

    def test_cluster_skip_and_nonresponse_are_derived_from_frozen_state(self) -> None:
        policy = ratified_policy()
        roster = valid_roster(policy)
        trial_lock = valid_trial_lock(policy)
        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        unearned_skip = [candidate_event(policy, 0, "cluster_cap_skipped", None)]
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_candidate_events(
                unearned_skip, roster, recruitment_lock, policy
            )

        events = [candidate_event(policy, 0, "contacted", None)]
        events.append(
            candidate_event(
                policy,
                1,
                "nonresponsive",
                events[-1],
                reason_code="frozen_cadence_exhausted",
            )
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_candidate_events(events, roster, recruitment_lock, policy)

        events = []
        for sequence, (event_type, occurred) in enumerate(
            (
                ("contacted", "2026-07-18T03:00:00Z"),
                ("contacted", "2026-07-25T03:00:00Z"),
                ("nonresponsive", "2026-07-25T03:01:00Z"),
            )
        ):
            events.append(
                candidate_event(
                    policy,
                    sequence,
                    event_type,
                    events[-1] if events else None,
                    occurred_at_utc=occurred,
                )
            )
        state = dv01.validate_candidate_events(events, roster, recruitment_lock, policy)
        self.assertEqual(state["CANDIDATE-01"].terminal_status, "nonresponsive")

    def test_early_stop_has_exact_numeric_trigger_and_only_insufficient_outcome(
        self,
    ) -> None:
        policy = ratified_policy()
        roster = valid_roster(policy)
        trial_lock = valid_trial_lock(policy)
        recruitment_lock = valid_recruitment_lock(policy, roster, trial_lock)
        events = []
        for index in range(1, 4):
            candidate_id = f"CANDIDATE-{index:02d}"
            interview_id = f"INTERVIEW-{index:02d}"
            for event_type, evidence in (
                ("contacted", None),
                ("role_qualified", "d" * 64),
                (
                    "consent_excluded",
                    consent_exclusion_digest(policy, candidate_id, interview_id),
                ),
            ):
                events.append(
                    candidate_event(
                        policy,
                        len(events),
                        event_type,
                        events[-1] if events else None,
                        candidate_id=candidate_id,
                        evidence_sha256=evidence,
                    )
                )
        record = {
            "schema": "inferspec.dv01-early-stop",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "reason_code": "consent_process_failure",
            "trigger_metric": "consent_exclusion_count",
            "observed_count": 3,
            "required_count": 3,
            "candidate_event_root_sha256": dv01.candidate_event_root(events),
            "supporting_evidence_sha256": None,
            "proposed_at_utc": "2026-07-18T03:00:00Z",
            "approved_at_utc": "2026-07-18T03:01:00Z",
            "approver_id": "APPROVER-01",
            "outcome_data_not_inspected_attestation": True,
            "decision": "INSUFFICIENT_EVIDENCE",
        }
        dv01.validate_early_stop(record, events, roster, recruitment_lock, policy)
        record["observed_count"] = 4
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop(record, events, roster, recruitment_lock, policy)
        record["observed_count"] = 3
        record["approver_id"] = "INTERVIEWER-01"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop(record, events, roster, recruitment_lock, policy)
        record["approver_id"] = "APPROVER-01"
        record["decision"] = "STOP_BROAD_PRODUCT"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop(record, events, roster, recruitment_lock, policy)

    def test_classification_lock_is_pilot_blind_and_binds_all_review_artifacts(
        self,
    ) -> None:
        policy = ratified_policy()
        interview_ids = [f"INTERVIEW-{index:02d}" for index in range(1, 16)]
        packets = {interview_id: {"id": interview_id} for interview_id in interview_ids}
        decisions = {
            f"{interview_id}/REVIEWER-01": {"id": interview_id, "reviewer": 1}
            for interview_id in interview_ids
        }
        resolutions = {}
        lock = {
            "schema": "inferspec.dv01-classification-lock",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "packet_manifest_root_sha256": dv01.object_manifest_root(packets),
            "decision_manifest_root_sha256": dv01.object_manifest_root(decisions),
            "resolution_manifest_root_sha256": dv01.object_manifest_root(resolutions),
            "included_interview_ids_sha256": dv01.sha256_canonical(interview_ids),
            "created_at_utc": "2026-07-18T13:00:00Z",
            "created_by": "RESOLVER-01",
            "pilot_data_not_joined_attestation": True,
        }
        dv01.validate_classification_lock(
            lock,
            interview_ids,
            policy,
            packets=packets,
            decisions=decisions,
            resolutions=resolutions,
        )
        tampered_packets = copy.deepcopy(packets)
        tampered_packets[interview_ids[0]]["tampered"] = True
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_classification_lock(
                lock,
                interview_ids,
                policy,
                packets=tampered_packets,
                decisions=decisions,
                resolutions=resolutions,
            )
        lock["pilot_data_not_joined_attestation"] = False
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_classification_lock(
                lock,
                interview_ids,
                policy,
                packets=packets,
                decisions=decisions,
                resolutions=resolutions,
            )

    def test_private_manifest_is_path_sorted_and_every_byte_is_bound(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "a.json").write_text('{"b":2,"a":1}\n', encoding="utf-8")
            (root / "b.csv").write_text("x,y\n1,2\n", encoding="utf-8")
            first = dv01.build_artifact_manifest(root, ["b.csv", "a.json"])
            second = dv01.build_artifact_manifest(root, ["a.json", "b.csv"])
            self.assertEqual(first, second)
            (root / "b.csv").write_text("x,y\n1,3\n", encoding="utf-8")
            changed = dv01.build_artifact_manifest(root, ["a.json", "b.csv"])
            self.assertNotEqual(first.root_sha256, changed.root_sha256)
            with self.assertRaises(dv01.ValidationFailure):
                dv01.build_artifact_manifest(root, ["../escape.json"])
            with self.assertRaises(dv01.ValidationFailure):
                dv01.build_artifact_manifest(root, ["a.json", "x/../a.json"])
            with self.assertRaises(dv01.ValidationFailure):
                dv01.build_artifact_manifest(
                    root, ["caf\N{LATIN SMALL LETTER E WITH ACUTE}.json"]
                )

    def test_recording_and_withdrawal_receipts_enforce_deletion_deadlines(self) -> None:
        policy = ratified_policy()
        policy["ratification"]["recording_permitted"] = True
        policy["ratification"]["recording_accessors"] = ["ARCHITECT-01"]
        recording = {
            "schema": "inferspec.dv01-recording-deletion-receipt",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "interview_id": "INTERVIEW-01",
            "transcript_verified_at_utc": "2026-07-18T10:00:00Z",
            "deletion_due_at_utc": "2026-07-25T10:00:00Z",
            "deleted_at_utc": "2026-07-24T10:00:00Z",
            "verified_by": "ARCHITECT-01",
            "policy_version": "RETENTION-01",
            "recording_store_receipt_sha256": "b" * 64,
        }
        dv01.validate_recording_deletion_receipt(recording, policy)
        recording["deleted_at_utc"] = "2026-07-26T10:00:00Z"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_recording_deletion_receipt(recording, policy)

        recording["deleted_at_utc"] = "2026-07-18T09:59:00Z"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_recording_deletion_receipt(recording, policy)

        withdrawal = {
            "schema": "inferspec.dv01-withdrawal-deletion-receipt",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "candidate_id": "CANDIDATE-01",
            "interview_id": "INTERVIEW-01",
            "withdrawn_at_utc": "2026-07-20T10:00:00Z",
            "deletion_completed_at_utc": "2026-07-20T11:00:00Z",
            "deleted_artifact_classes": [
                "aggregate_input",
                "classification_decisions",
                "classification_packet",
                "classification_resolution",
                "interview_record",
                "notes",
                "recording",
                "role_decision",
            ],
            "verified_by": "ARCHITECT-01",
            "policy_version": "WITHDRAWAL-01",
            "external_backup_deletion_attested": True,
            "previous_aggregate_invalidated": True,
        }
        dv01.validate_withdrawal_deletion_receipt(
            withdrawal, policy, recording_was_created=True
        )
        withdrawal["deleted_artifact_classes"].remove("recording")
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_withdrawal_deletion_receipt(
                withdrawal, policy, recording_was_created=True
            )

        rows = valid_roster(policy)
        rows[0]["organization_cluster_id"] = "https://example.com/company"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_roster(rows, policy)


class DecisionTests(unittest.TestCase):
    def test_early_stop_trial_directory_derives_trigger_and_only_returns_insufficient(
        self,
    ) -> None:
        bundle = valid_early_stop_bundle(ratified_policy())
        result = dv01.validate_early_stop_study_bundle(**bundle)
        self.assertEqual(result.decision, "INSUFFICIENT_EVIDENCE")
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = pathlib.Path(temporary_directory)
            write_study_directory(directory, bundle)
            result = dv01.validate_study_directory(directory, bundle["profile"])
            self.assertEqual(result.decision, "INSUFFICIENT_EVIDENCE")
            self.assertEqual(result.included_count, 0)
            dv01.build_validated_study_manifest(directory, result)
            (directory / "classification-lock.json").write_text(
                "{}\n", encoding="utf-8"
            )
            with self.assertRaises(dv01.ValidationFailure):
                dv01.validate_study_directory(directory, bundle["profile"])

        policy = ratified_policy()
        policy["ratification"]["recording_permitted"] = True
        policy["ratification"]["recording_accessors"] = ["ARCHITECT-01"]
        bundle = valid_early_stop_bundle(policy)
        role = valid_role_decision(policy, 4)
        candidate_id = "CANDIDATE-04"
        interview_id = "INTERVIEW-04"
        withdrawal = {
            "schema": "inferspec.dv01-withdrawal-deletion-receipt",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "candidate_id": candidate_id,
            "interview_id": interview_id,
            "withdrawn_at_utc": "2026-07-18T11:12:00Z",
            "deletion_completed_at_utc": "2026-07-18T11:13:00Z",
            "deleted_artifact_classes": [
                "aggregate_input",
                "classification_decisions",
                "classification_packet",
                "classification_resolution",
                "interview_record",
                "notes",
                "recording",
                "role_decision",
            ],
            "verified_by": "ARCHITECT-01",
            "policy_version": "WITHDRAWAL-01",
            "external_backup_deletion_attested": True,
            "previous_aggregate_invalidated": True,
        }
        additions = (
            ("contacted", None),
            ("role_qualified", dv01.sha256_canonical(role)),
            (
                "recording_created",
                dv01.recording_creation_evidence_digest(
                    "TRIAL-01", candidate_id, interview_id, policy
                ),
            ),
            ("withdrawn", dv01.sha256_canonical(withdrawal)),
        )
        for event_type, evidence in additions:
            sequence = len(bundle["events"])
            bundle["events"].append(
                candidate_event(
                    policy,
                    sequence,
                    event_type,
                    bundle["events"][-1],
                    candidate_id=candidate_id,
                    evidence_sha256=evidence,
                    occurred_at_utc=f"2026-07-18T11:{sequence:02d}:00Z",
                    interview_id=interview_id if event_type != "contacted" else None,
                )
            )
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        bundle["recording_receipts"][interview_id] = {
            "schema": "inferspec.dv01-recording-deletion-receipt",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "interview_id": interview_id,
            "transcript_verified_at_utc": "2026-07-18T11:11:00Z",
            "deletion_due_at_utc": "2026-07-25T11:11:00Z",
            "deleted_at_utc": "2026-07-18T11:13:00Z",
            "verified_by": "ARCHITECT-01",
            "policy_version": "RETENTION-01",
            "recording_store_receipt_sha256": "b" * 64,
        }
        bundle["withdrawal_receipts"][candidate_id] = withdrawal
        dv01.validate_early_stop_study_bundle(**bundle)

        broken = copy.deepcopy(bundle)
        broken["recording_receipts"][interview_id]["transcript_verified_at_utc"] = (
            "2026-07-18T11:10:00Z"
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**broken)

        bundle["withdrawal_receipts"][candidate_id]["deleted_artifact_classes"].remove(
            "recording"
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

    def test_early_stop_binds_role_exclusions_and_trigger_chronology(self) -> None:
        policy = ratified_policy()
        bundle = valid_early_stop_bundle(policy)

        for event_type, evidence in (
            ("contacted", None),
            ("role_excluded", "f" * 64),
        ):
            sequence = len(bundle["events"])
            bundle["events"].append(
                candidate_event(
                    policy,
                    sequence,
                    event_type,
                    bundle["events"][-1],
                    candidate_id="CANDIDATE-04",
                    evidence_sha256=evidence,
                    occurred_at_utc=f"2026-07-18T11:{sequence:02d}:00Z",
                    interview_id=(
                        "INTERVIEW-04" if event_type == "role_excluded" else None
                    ),
                )
            )
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

        excluded_role = valid_role_decision(policy, 4)
        excluded_role.update(
            {
                "decision": "excluded",
                "reason_code": "insufficient_role_evidence",
                "incident_questions_started_at": None,
                "release_or_runtime_decision_responsibility": False,
            }
        )
        bundle["role_decisions"]["INTERVIEW-04"] = excluded_role
        bundle["events"][-1]["evidence_sha256"] = dv01.sha256_canonical(excluded_role)
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        dv01.validate_early_stop_study_bundle(**bundle)

        bundle = valid_early_stop_bundle(policy)
        bundle["events"][-1]["evidence_sha256"] = bundle["events"][2]["evidence_sha256"]
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

        bundle = valid_early_stop_bundle(policy)
        bundle["early_stop"]["proposed_at_utc"] = "2026-07-18T11:07:00Z"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

    def test_early_stop_completed_records_preserve_chronology_and_unknown_outcomes(
        self,
    ) -> None:
        policy = ratified_policy()
        bundle = valid_early_stop_bundle(policy)
        candidate_id = "CANDIDATE-04"
        interview_id = "INTERVIEW-04"
        role = valid_role_decision(policy, 4)
        interview = valid_interview(policy, 4)
        interview["role_decision_sha256"] = dv01.sha256_canonical(role)
        interview["administration"]["completed_at_utc"] = "2026-07-18T11:12:00Z"
        bundle["role_decisions"][interview_id] = role
        bundle["interviews"][interview_id] = interview
        for event_type, evidence in (
            ("contacted", None),
            ("role_qualified", dv01.sha256_canonical(role)),
            ("completed", dv01.sha256_canonical(interview)),
        ):
            sequence = len(bundle["events"])
            bundle["events"].append(
                candidate_event(
                    policy,
                    sequence,
                    event_type,
                    bundle["events"][-1],
                    candidate_id=candidate_id,
                    evidence_sha256=evidence,
                    occurred_at_utc=f"2026-07-18T11:{sequence:02d}:00Z",
                    interview_id=(interview_id if event_type != "contacted" else None),
                )
            )
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

        bundle["interviews"][interview_id]["administration"]["completed_at_utc"] = (
            "2026-07-18T11:10:00Z"
        )
        bundle["events"][-1]["evidence_sha256"] = dv01.sha256_canonical(
            bundle["interviews"][interview_id]
        )
        bundle["early_stop"]["candidate_event_root_sha256"] = dv01.candidate_event_root(
            bundle["events"]
        )
        result = dv01.validate_early_stop_study_bundle(**bundle)
        self.assertEqual(result.included_count, 1)
        self.assertFalse(result.outcome_counts_available)
        self.assertIsNone(result.qualifying_count)
        self.assertIsNone(result.family_counts)

        bundle = valid_early_stop_bundle(policy)
        evidence = {
            "schema": "inferspec.dv01-privacy-safety-evidence",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "finding_id": "FINDING-01",
            "occurred_at_utc": "2026-07-18T11:58:00Z",
            "verified_at_utc": "2026-07-18T12:00:30Z",
            "verifier_id": "PRIVACY-VERIFIER-01",
            "verified": True,
            "evidence_sha256": "a" * 64,
        }
        bundle["privacy_safety_evidence"] = evidence
        bundle["early_stop"].update(
            {
                "reason_code": "privacy_or_safety_stop",
                "trigger_metric": "verified_privacy_or_safety_event_count",
                "observed_count": 1,
                "required_count": 1,
                "supporting_evidence_sha256": dv01.sha256_canonical(evidence),
            }
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**bundle)

    def test_trial_directory_loader_is_complete_and_fail_closed(self) -> None:
        bundle = valid_study_bundle(ratified_policy())
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = pathlib.Path(temporary_directory)
            write_study_directory(directory, bundle)
            result = dv01.validate_study_directory(directory, bundle["profile"])
            self.assertEqual(result.decision, "CONTINUE")
            manifest = dv01.build_validated_study_manifest(directory, result)
            self.assertEqual(
                manifest,
                dv01.build_validated_study_manifest(directory, result),
            )
            (directory / "unreviewed.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(dv01.ValidationFailure):
                dv01.validate_study_directory(directory, bundle["profile"])

    def test_protocol_deviations_block_full_decisions_and_bind_early_stop(self) -> None:
        policy = ratified_policy()
        deviation = {
            "schema": "inferspec.dv01-protocol-deviation",
            "schema_version": 0,
            "protocol_version": policy["protocol_version"],
            "trial_id": "TRIAL-01",
            "deviation_id": "DEVIATION-01",
            "category": "operational_process",
            "detected_at_utc": "2026-07-18T11:20:00Z",
            "approved_at_utc": "2026-07-18T11:21:00Z",
            "approved_by": "ARCHITECT-01",
            "detail_sha256": "a" * 64,
            "effect_on_denominator": "unreliable",
            "outcome_data_not_inspected_attestation": True,
        }

        full_bundle = valid_study_bundle(policy)
        full_bundle["protocol_deviations"]["DEVIATION-01"] = deviation
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**full_bundle)

        baseline_bundle = valid_early_stop_bundle(policy)
        early_bundle = copy.deepcopy(baseline_bundle)
        early_bundle["protocol_deviations"]["DEVIATION-01"] = deviation
        result = dv01.validate_early_stop_study_bundle(**early_bundle)
        self.assertEqual(result.decision, "INSUFFICIENT_EVIDENCE")

        malformed = copy.deepcopy(early_bundle)
        malformed["protocol_deviations"]["DEVIATION-01"]["effect_on_denominator"] = (
            "reliable"
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_early_stop_study_bundle(**malformed)

        with tempfile.TemporaryDirectory() as baseline_temporary_directory:
            baseline_directory = pathlib.Path(baseline_temporary_directory)
            write_study_directory(baseline_directory, baseline_bundle)
            baseline_result = dv01.validate_study_directory(baseline_directory, policy)
            baseline_manifest = dv01.build_validated_study_manifest(
                baseline_directory, baseline_result
            )
        with tempfile.TemporaryDirectory() as early_temporary_directory:
            early_directory = pathlib.Path(early_temporary_directory)
            write_study_directory(early_directory, early_bundle)
            early_result = dv01.validate_study_directory(early_directory, policy)
            early_manifest = dv01.build_validated_study_manifest(
                early_directory, early_result
            )
            self.assertNotEqual(
                early_manifest.root_sha256, baseline_manifest.root_sha256
            )
            deviation_entries = [
                entry
                for entry in early_manifest.entries
                if entry.relative_path == "protocol-deviations/DEVIATION-01.json"
            ]
            self.assertEqual(len(deviation_entries), 1)

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = pathlib.Path(temporary_directory)
            write_study_directory(directory, baseline_bundle)
            (directory / "protocol-deviations").rmdir()
            with self.assertRaises(dv01.ValidationFailure):
                dv01.validate_study_directory(directory, policy)

    def test_end_to_end_bundle_derives_every_decision_input_and_rejects_broken_joins(
        self,
    ) -> None:
        bundle = valid_study_bundle(ratified_policy())
        result = dv01.validate_study_bundle(**bundle)
        self.assertEqual(result.decision, "CONTINUE")
        self.assertEqual(result.included_count, 15)

        broken = copy.deepcopy(bundle)
        broken["interviews"]["INTERVIEW-01"]["role_decision_sha256"] = "0" * 64
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**broken)

        broken = copy.deepcopy(bundle)
        broken["classification_lock"]["packet_manifest_root_sha256"] = "0" * 64
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**broken)

        broken = copy.deepcopy(bundle)
        broken["trial_artifacts"]["validator_sha256"] = b"changed-validator"
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**broken)

        broken = copy.deepcopy(bundle)
        broken["role_decisions"]["INTERVIEW-01"]["question_1_completed_at"] = (
            "2026-07-18T09:59:00Z"
        )
        with self.assertRaises(dv01.ValidationFailure):
            dv01.validate_study_bundle(**broken)

    def make_sample(
        self,
        policy: dict,
        qualifying: int,
        heavy: int,
        authorized: int,
        dominant: int = 0,
        performance_only_requests: bool = False,
    ) -> tuple[list[dict], dict[str, dv01.FinalClassification]]:
        records = []
        finals = {}
        for index in range(1, 16):
            record = valid_interview(policy, index)
            if index > authorized:
                record["pilot"] = {
                    "case_reference_id": None,
                    "historical_case_exists": False,
                    "participant_controls_or_can_authorize_case": False,
                    "case_can_be_shared_publicly": False,
                    "case_can_be_used_privately": False,
                    "concrete_follow_up_committed": False,
                    "evidence_level": "none",
                    "sharing_conditions_category": "none",
                }
            if index > heavy:
                record["incident"]["hands_on_diagnosis_effort_band"] = "over_1_to_4h"
            if performance_only_requests:
                record["requested_value_categories"] = ["performance_measurement"]
            records.append(record)
            if index <= qualifying:
                family = (
                    "runtime_math_or_backend_correctness"
                    if index <= dominant
                    else "state_or_sequence_isolation"
                )
                record["incident"]["affected_boundary"] = family
                record["incident"]["qualifying_family_candidate"] = family
                record["incident"]["observed_outcome_category"] = (
                    "incorrect_output"
                    if family == "runtime_math_or_backend_correctness"
                    else "state_leakage"
                )
                finals[record["interview_id"]] = dv01.FinalClassification(
                    "qualifying", family
                )
            else:
                finals[record["interview_id"]] = dv01.FinalClassification(
                    "nonqualifying", None
                )
        return records, finals

    def test_caller_cannot_forge_classifications_or_sample_composition(self) -> None:
        policy = ratified_policy()
        records, finals = self.make_sample(policy, 8, 5, 3, dominant=5)
        records[0]["incident"]["occurred_in_previous_12_months"] = False
        records[0]["incident"]["date_band"] = "older_than_12_months"
        with self.assertRaises(dv01.ValidationFailure):
            dv01._evaluate_derived(records, finals, policy, denominator_reliable=True)

        records, finals = self.make_sample(policy, 8, 5, 3, dominant=5)
        records[1]["candidate_id"] = records[0]["candidate_id"]
        with self.assertRaises(dv01.ValidationFailure):
            dv01._evaluate_derived(records, finals, policy, denominator_reliable=True)

    def test_decision_boundaries_and_precedence(self) -> None:
        policy = ratified_policy()
        cases = (
            ((3, 3, 1, 3, False), "STOP_BROAD_PRODUCT"),
            ((15, 5, 0, 15, False), "STOP_BROAD_PRODUCT"),
            ((8, 5, 3, 6, True), "STOP_BROAD_PRODUCT"),
            ((8, 5, 3, 5, False), "CONTINUE"),
            ((4, 2, 1, 3, False), "NARROW"),
            ((5, 2, 1, 3, False), "INSUFFICIENT_EVIDENCE"),
            ((5, 2, 1, 4, False), "NARROW"),
        )
        for parameters, expected in cases:
            with self.subTest(parameters=parameters):
                records, finals = self.make_sample(policy, *parameters)
                result = dv01._evaluate_derived(
                    records, finals, policy, denominator_reliable=True
                )
                self.assertEqual(result.decision, expected)

    def test_partial_or_unreliable_denominator_never_produces_a_substantive_decision(
        self,
    ) -> None:
        policy = ratified_policy()
        records, finals = self.make_sample(policy, 3, 0, 0)
        partial_finals = {
            record["interview_id"]: finals[record["interview_id"]]
            for record in records[:-1]
        }
        result = dv01._evaluate_derived(
            records[:-1], partial_finals, policy, denominator_reliable=True
        )
        self.assertEqual(result.decision, "INSUFFICIENT_EVIDENCE")
        result = dv01._evaluate_derived(
            records, finals, policy, denominator_reliable=False
        )
        self.assertEqual(result.decision, "INSUFFICIENT_EVIDENCE")

    def test_nonqualifying_heavy_or_authorized_records_never_enter_numerators(
        self,
    ) -> None:
        policy = ratified_policy()
        records, finals = self.make_sample(policy, 4, 15, 15, dominant=3)
        result = dv01._evaluate_derived(
            records, finals, policy, denominator_reliable=True
        )
        self.assertEqual(result.heavy_qualifying_count, 4)
        self.assertEqual(result.authorized_case_qualifying_count, 4)

    def test_every_feasible_aggregate_count_combination_has_exactly_one_outcome(
        self,
    ) -> None:
        policy = ratified_policy()
        families = policy["controlled_values"]["qualifying_families"]
        outcomes = {
            "CONTINUE",
            "NARROW",
            "STOP_BROAD_PRODUCT",
            "INSUFFICIENT_EVIDENCE",
        }
        for qualifying in range(16):
            for first_count in range(qualifying + 1):
                for second_count in range(qualifying - first_count + 1):
                    third_count = qualifying - first_count - second_count
                    family_counts = dict(
                        zip(families, (first_count, second_count, third_count))
                    )
                    for heavy in range(qualifying + 1):
                        for authorized in range(qualifying + 1):
                            remaining = authorized
                            family_authorized = {}
                            for family in families:
                                assigned = min(remaining, family_counts[family])
                                family_authorized[family] = assigned
                                remaining -= assigned
                            self.assertEqual(remaining, 0)
                            for performance_only in (False, True):
                                actual = dv01.decide_counts(
                                    included_count=15,
                                    denominator_reliable=True,
                                    qualifying_count=qualifying,
                                    heavy_qualifying_count=heavy,
                                    authorized_case_qualifying_count=authorized,
                                    all_requested_value_is_performance_only=performance_only,
                                    family_counts=family_counts,
                                    family_authorized_counts=family_authorized,
                                    profile=policy,
                                )
                                self.assertIn(actual, outcomes)
                                narrow_families = [
                                    family
                                    for family in families
                                    if family_counts[family] >= 3
                                    and 4 * family_counts[family] >= 3 * qualifying
                                    and family_authorized[family] >= 1
                                ]
                                if (
                                    qualifying < 4
                                    or authorized == 0
                                    or performance_only
                                ):
                                    expected = "STOP_BROAD_PRODUCT"
                                elif qualifying >= 8 and heavy >= 5 and authorized >= 3:
                                    expected = "CONTINUE"
                                elif narrow_families:
                                    expected = "NARROW"
                                else:
                                    expected = "INSUFFICIENT_EVIDENCE"
                                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
