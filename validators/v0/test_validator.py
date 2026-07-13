#!/usr/bin/env python3
"""Boundary and fail-closed tests for the independent v0 validator."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import struct
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("validator.py")
SPEC = importlib.util.spec_from_file_location("inferspec_v0_validator", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class ProjectionTests(unittest.TestCase):
    def test_signed_zero_and_exact_normal(self) -> None:
        self.assertEqual(validator.project_f64_to_f32_bits(0.0), 0x00000000)
        self.assertEqual(validator.project_f64_to_f32_bits(-0.0), 0x80000000)
        self.assertEqual(validator.project_f64_to_f32_bits(1.0), 0x3F800000)

    def test_normal_halfway_ties_choose_even(self) -> None:
        even_lower_midpoint = 1.0 + math.ldexp(1.0, -24)
        odd_lower_midpoint = 1.0 + 3.0 * math.ldexp(1.0, -24)
        self.assertEqual(validator.project_f64_to_f32_bits(even_lower_midpoint), 0x3F800000)
        self.assertEqual(validator.project_f64_to_f32_bits(odd_lower_midpoint), 0x3F800002)
        self.assertEqual(
            validator.project_f64_to_f32_bits(math.nextafter(even_lower_midpoint, math.inf)),
            0x3F800001,
        )

    def test_subnormal_halfway_ties_and_carry(self) -> None:
        half_min_subnormal = math.ldexp(1.0, -150)
        self.assertEqual(validator.project_f64_to_f32_bits(half_min_subnormal), 0x00000000)
        self.assertEqual(
            validator.project_f64_to_f32_bits(math.nextafter(half_min_subnormal, math.inf)),
            0x00000001,
        )
        self.assertEqual(
            validator.project_f64_to_f32_bits(3.0 * half_min_subnormal), 0x00000002
        )
        largest_subnormal_rounding_up = math.ldexp(float((1 << 24) - 1), -150)
        self.assertEqual(
            validator.project_f64_to_f32_bits(largest_subnormal_rounding_up), 0x00800000
        )

    def test_normal_significand_carry_and_overflow(self) -> None:
        carry = 2.0 - math.ldexp(1.0, -24)
        self.assertEqual(validator.project_f64_to_f32_bits(carry), 0x40000000)
        overflow_midpoint = math.ldexp(2.0 - math.ldexp(1.0, -24), 127)
        self.assertEqual(validator.project_f64_to_f32_bits(overflow_midpoint), 0x7F800000)

    def test_projection_matches_a_host_cast_test_oracle_for_finite_patterns(self) -> None:
        generator = random.Random(0xF06)
        for _ in range(10_000):
            source_bits = generator.getrandbits(64)
            if (source_bits >> 52) & 0x7FF == 0x7FF:
                continue
            value = struct.unpack(">d", source_bits.to_bytes(8, "big"))[0]
            try:
                expected = int.from_bytes(struct.pack(">f", value), "big")
            except OverflowError:
                expected = ((source_bits >> 63) << 31) | 0x7F800000
            self.assertEqual(validator.project_f64_to_f32_bits(value), expected)


class MetadataTests(unittest.TestCase):
    def minimal_case(self) -> dict:
        return {
            "case_id": "metadata-test",
            "format_version": 0,
            "model": {
                "context_length": 1,
                "hidden_size": 2,
                "intermediate_size": 1,
                "kv_head_count": 1,
                "layer_count": 1,
                "query_head_count": 1,
                "rms_norm_epsilon_f64_bits": "3ff0000000000000",
                "rope_theta_f64_bits": "3ff0000000000000",
                "tied_embeddings": True,
                "vocab_size": 1,
            },
            "profile": "inferspec.v0.dense-llama-gqa",
            "reference": {"observations": [], "state_digest": "0" * 64},
            "scenario": {"kind": "prefill", "tokens": [0]},
            "validation_relation": {
                "evaluator_id": validator.EVALUATOR_ID,
                "kind": "exact_f64",
                "reason": "metadata fail-closed unit case",
            },
            "weights": [],
        }

    def write_case(self, case: dict) -> Path:
        temporary = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        with temporary:
            json.dump(case, temporary)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        return Path(temporary.name)

    def test_invalid_relation_and_evaluator_are_rejected_before_weights(self) -> None:
        case = self.minimal_case()
        case["validation_relation"]["kind"] = "approximately_close"
        with self.assertRaisesRegex(validator.InvalidCase, "validation_relation.kind"):
            validator.load_case(self.write_case(case))

        case = self.minimal_case()
        case["validation_relation"]["evaluator_id"] = "different-evaluator"
        with self.assertRaisesRegex(validator.InvalidCase, "evaluator_id"):
            validator.load_case(self.write_case(case))

    def test_duplicate_json_keys_are_rejected(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as temporary:
            temporary.write('{"format_version":0,"format_version":0}')
            path = Path(temporary.name)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(validator.InvalidCase, "duplicate JSON key"):
            validator.load_case(path)

    def test_nonobject_root_is_rejected_without_member_access(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as temporary:
            temporary.write("[]")
            path = Path(temporary.name)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(validator.InvalidCase, "root must be an object"):
            validator.load_case(path)

    def test_nonobject_tensor_entry_is_rejected(self) -> None:
        case = self.minimal_case()
        case["weights"] = [None] * 11
        with self.assertRaisesRegex(validator.InvalidCase, "tensor entry"):
            validator.load_case(self.write_case(case))

    def test_noncanonical_state_digest_is_rejected(self) -> None:
        case = self.minimal_case()
        case["reference"]["state_digest"] = "A" * 64
        with self.assertRaisesRegex(validator.InvalidCase, "state_digest"):
            validator.load_case(self.write_case(case))

    def test_unbounded_relative_distance_remains_valid_json(self) -> None:
        case = {
            "case_id": "distance-test",
            "validation_relation": {"kind": "exact_f64"},
            "reference": {
                "committed_positions": 1,
                "observations": [
                    {
                        "f64_bits": ["0000000000000000"],
                        "logical_point": "logits",
                        "position": 0,
                        "shape": [1],
                    }
                ],
                "token_ids": [0],
            },
        }
        actual = {
            "committed_positions": 1,
            "observations": [
                {
                    "logical_point": "logits",
                    "position": 0,
                    "shape": [1],
                    "values": [1.0],
                }
            ],
            "token_ids": [0],
        }
        report = validator.compare(case, actual)
        self.assertTrue(report["distances"]["relative_unbounded"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
