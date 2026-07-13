#!/usr/bin/env python3
"""Independent scalar validator for InferSpec v0 golden cases.

This program intentionally uses only the Python standard library.  It consumes
the frozen profile and golden values, never Rust code or a Rust binding.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Optional


FAULTS = ("rope-position", "mask", "transpose", "kv-position", "omission")
RELATIONS = ("exact_f64", "projected_f32")
EVALUATOR_ID = "inferspec.reference.v0.scalar-f64-rne.libm-0.2.16-force-soft-floats"


class InvalidCase(ValueError):
    """The golden document is structurally invalid."""


def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise InvalidCase(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def bits_to_f64(encoded: str) -> float:
    if not isinstance(encoded, str) or len(encoded) != 16:
        raise InvalidCase("binary64 values must be 16 lowercase hexadecimal characters")
    try:
        bits = int(encoded, 16)
    except ValueError as error:
        raise InvalidCase("invalid binary64 hexadecimal value") from error
    if encoded != f"{bits:016x}":
        raise InvalidCase("binary64 values must use canonical lowercase hexadecimal")
    value = struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    if not math.isfinite(value):
        raise InvalidCase("golden floating values must be finite")
    return value


def f64_bits(value: float) -> int:
    return int.from_bytes(struct.pack(">d", value), "big")


def bits_to_f32(encoded: str) -> float:
    if not isinstance(encoded, str) or len(encoded) != 8:
        raise InvalidCase("binary32 values must be 8 lowercase hexadecimal characters")
    try:
        bits = int(encoded, 16)
    except ValueError as error:
        raise InvalidCase("invalid binary32 hexadecimal value") from error
    if encoded != f"{bits:08x}":
        raise InvalidCase("binary32 values must use canonical lowercase hexadecimal")
    value = struct.unpack(">f", bits.to_bytes(4, "big"))[0]
    if not math.isfinite(value):
        raise InvalidCase("source weights must be finite")
    return float(value)


def _round_right_ties_even(value: int, shift: int) -> int:
    if shift <= 0:
        return value << -shift
    quotient = value >> shift
    remainder = value - (quotient << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return quotient


def project_f64_to_f32_bits(value: float) -> int:
    """Project binary64 to binary32 with explicit integer RNE field logic."""

    bits = f64_bits(value)
    sign = bits >> 63
    exponent = (bits >> 52) & 0x7FF
    fraction = bits & ((1 << 52) - 1)
    if exponent == 0x7FF:
        raise InvalidCase("non-finite observations cannot be projected")
    if exponent == 0 and fraction == 0:
        return sign << 31
    if exponent == 0:
        significand = fraction
        power = -1074
    else:
        significand = (1 << 52) | fraction
        power = exponent - 1023 - 52

    top_power = significand.bit_length() - 1 + power
    if top_power >= -126:
        rounded = _round_right_ties_even(significand, significand.bit_length() - 24)
        if rounded == 1 << 24:
            rounded >>= 1
            top_power += 1
        if top_power > 127:
            return (sign << 31) | 0x7F800000
        encoded_exponent = top_power + 127
        encoded_fraction = rounded - (1 << 23)
        return (sign << 31) | (encoded_exponent << 23) | encoded_fraction

    subnormal_shift = -(power + 149)
    rounded = _round_right_ties_even(significand, subnormal_shift)
    if rounded >= 1 << 23:
        return (sign << 31) | (1 << 23)
    return (sign << 31) | rounded


def expected_tensor_contract(model: dict) -> list[tuple[str, list[int]]]:
    hidden = model["hidden_size"]
    query = model["query_head_count"]
    kv = model["kv_head_count"]
    head_dim = hidden // query
    intermediate = model["intermediate_size"]
    tensors: list[tuple[str, list[int]]] = [
        ("model.embed_tokens.weight", [model["vocab_size"], hidden])
    ]
    for layer in range(model["layer_count"]):
        prefix = f"model.layers.{layer}"
        tensors.extend(
            [
                (f"{prefix}.input_layernorm.weight", [hidden]),
                (f"{prefix}.self_attn.q_proj.weight", [query * head_dim, hidden]),
                (f"{prefix}.self_attn.k_proj.weight", [kv * head_dim, hidden]),
                (f"{prefix}.self_attn.v_proj.weight", [kv * head_dim, hidden]),
                (f"{prefix}.self_attn.o_proj.weight", [hidden, query * head_dim]),
                (f"{prefix}.post_attention_layernorm.weight", [hidden]),
                (f"{prefix}.mlp.gate_proj.weight", [intermediate, hidden]),
                (f"{prefix}.mlp.up_proj.weight", [intermediate, hidden]),
                (f"{prefix}.mlp.down_proj.weight", [hidden, intermediate]),
            ]
        )
    tensors.append(("model.norm.weight", [hidden]))
    if not model["tied_embeddings"]:
        tensors.append(("lm_head.weight", [model["vocab_size"], hidden]))
    return tensors


def load_case(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        case = json.load(stream, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(case, dict):
        raise InvalidCase("golden document root must be an object")
    if case.get("format_version") != 0 or case.get("profile") != "inferspec.v0.dense-llama-gqa":
        raise InvalidCase("unsupported golden format or profile")
    relation = case.get("validation_relation")
    if not isinstance(relation, dict) or relation.get("kind") not in RELATIONS:
        raise InvalidCase("validation_relation.kind must be exact_f64 or projected_f32")
    if not isinstance(relation.get("reason"), str) or not relation["reason"].strip():
        raise InvalidCase("validation_relation.reason must be nonempty")
    if relation.get("evaluator_id") != EVALUATOR_ID:
        raise InvalidCase("validation_relation.evaluator_id does not match the frozen evaluator")

    model = case.get("model")
    required_positive = (
        "vocab_size",
        "context_length",
        "layer_count",
        "hidden_size",
        "query_head_count",
        "kv_head_count",
        "intermediate_size",
    )
    if not isinstance(model, dict):
        raise InvalidCase("model must be an object")
    if any(type(model.get(field)) is not int or model[field] <= 0 for field in required_positive):
        raise InvalidCase("model dimensions must be positive integers")
    if type(model.get("tied_embeddings")) is not bool:
        raise InvalidCase("tied_embeddings must be Boolean")
    if model["hidden_size"] % model["query_head_count"]:
        raise InvalidCase("query heads must divide hidden size")
    if model["query_head_count"] % model["kv_head_count"]:
        raise InvalidCase("KV heads must divide query heads")
    if (model["hidden_size"] // model["query_head_count"]) % 2:
        raise InvalidCase("head dimension must be even")
    model["rms_norm_epsilon"] = bits_to_f64(model["rms_norm_epsilon_f64_bits"])
    model["rope_theta"] = bits_to_f64(model["rope_theta_f64_bits"])
    if model["rms_norm_epsilon"] <= 0 or model["rope_theta"] <= 0:
        raise InvalidCase("model floating parameters must be positive")

    reference = case.get("reference")
    if not isinstance(reference, dict):
        raise InvalidCase("reference must be an object")
    state_digest = reference.get("state_digest")
    if not isinstance(state_digest, str) or re.fullmatch(r"[0-9a-f]{64}", state_digest) is None:
        raise InvalidCase("reference.state_digest must be 64 lowercase hexadecimal characters")

    tensors = case.get("weights")
    contract = expected_tensor_contract(model)
    if not isinstance(tensors, list) or len(tensors) != len(contract):
        raise InvalidCase("weight inventory differs from canonical contract")
    weights = {}
    for tensor, (expected_name, expected_shape) in zip(tensors, contract):
        if not isinstance(tensor, dict):
            raise InvalidCase(f"tensor entry for {expected_name} must be an object")
        if tensor.get("name") != expected_name or tensor.get("shape") != expected_shape:
            raise InvalidCase(f"tensor contract mismatch at {expected_name}")
        count = math.prod(expected_shape)
        encoded = tensor.get("f32_bits")
        if not isinstance(encoded, list) or len(encoded) != count:
            raise InvalidCase(f"wrong payload length for {expected_name}")
        weights[expected_name] = {
            "shape": expected_shape,
            "values": [bits_to_f32(value) for value in encoded],
        }
    case["decoded_weights"] = weights
    return case


def matvec(tensor: dict, vector: list[float], transpose: bool = False) -> list[float]:
    rows, columns = tensor["shape"]
    if columns != len(vector):
        raise InvalidCase("matrix/vector shape mismatch")
    values = tensor["values"]
    output = []
    for row in range(rows):
        total = 0.0
        for column in range(columns):
            index = column * rows + row if transpose else row * columns + column
            total += values[index] * vector[column]
        output.append(total)
    return output


def rms_norm(vector: list[float], weight: list[float], epsilon: float) -> list[float]:
    square_sum = 0.0
    for value in vector:
        square_sum += value * value
    denominator = math.sqrt(square_sum / len(vector) + epsilon)
    return [(scale * value) / denominator for value, scale in zip(vector, weight)]


def rotate_heads(
    vector: list[float], head_count: int, position: int, theta: float
) -> list[float]:
    head_dim = len(vector) // head_count
    half = head_dim // 2
    output = list(vector)
    for head in range(head_count):
        start = head * head_dim
        for coordinate in range(half):
            exponent = -float(2 * coordinate) / float(head_dim)
            frequency = math.pow(theta, exponent)
            angle = float(position) * frequency
            cosine = math.cos(angle)
            sine = math.sin(angle)
            first = vector[start + coordinate]
            second = vector[start + coordinate + half]
            output[start + coordinate] = first * cosine - second * sine
            output[start + coordinate + half] = first * sine + second * cosine
    return output


def split_heads(vector: list[float], count: int) -> list[list[float]]:
    width = len(vector) // count
    return [vector[index * width : (index + 1) * width] for index in range(count)]


def observe(
    observations: list[dict], point: str, position: int, shape: list[int], values: list[float]
) -> None:
    if not all(math.isfinite(value) for value in values):
        raise InvalidCase(f"validator produced non-finite {point}")
    observations.append(
        {"logical_point": point, "position": position, "shape": shape, "values": list(values)}
    )


def attention(
    query: list[float],
    query_heads: int,
    kv_heads: int,
    keys: list[list[list[float]]],
    values: list[list[list[float]]],
    self_only_mask: bool,
) -> tuple[list[float], list[float], list[float]]:
    queries = split_heads(query, query_heads)
    head_dim = len(queries[0])
    group = query_heads // kv_heads
    combined = []
    all_scores = []
    all_probabilities = []
    for query_head, query_vector in enumerate(queries):
        kv_head = query_head // group
        scores = []
        for key_at_position in keys:
            total = 0.0
            for component in range(head_dim):
                total += query_vector[component] * key_at_position[kv_head][component]
            scores.append(total / math.sqrt(float(head_dim)))
        maximum = max(scores)
        numerators = []
        denominator = 0.0
        for key_position, score in enumerate(scores):
            if self_only_mask and key_position != len(scores) - 1:
                numerator = 0.0
            else:
                numerator = math.exp(score - maximum)
            numerators.append(numerator)
            denominator += numerator
        probabilities = [numerator / denominator for numerator in numerators]
        head_output = [0.0] * head_dim
        for key_position, probability in enumerate(probabilities):
            for component in range(head_dim):
                head_output[component] += probability * values[key_position][kv_head][component]
        combined.extend(head_output)
        all_scores.extend(scores)
        all_probabilities.extend(probabilities)
    return combined, all_scores, all_probabilities


def evaluate(case: dict, fault: Optional[str]) -> dict:
    model = case["model"]
    weights = case["decoded_weights"]
    hidden_size = model["hidden_size"]
    query_heads = model["query_head_count"]
    kv_heads = model["kv_head_count"]
    head_dim = hidden_size // query_heads
    scenario = case["scenario"]
    if scenario.get("kind") not in ("prefill", "decode"):
        raise InvalidCase("scenario kind must be prefill or decode")
    prompt = scenario.get("tokens")
    if not isinstance(prompt, list) or not prompt:
        raise InvalidCase("scenario tokens must be a nonempty list")
    if any(type(token) is not int or not 0 <= token < model["vocab_size"] for token in prompt):
        raise InvalidCase("scenario token is out of vocabulary")
    if scenario["kind"] == "decode":
        steps = scenario.get("max_new_tokens")
        if type(steps) is not int or steps <= 0:
            raise InvalidCase("decode requires positive max_new_tokens")
    else:
        steps = 0

    visible_tokens = list(prompt)
    layer_keys = [[] for _ in range(model["layer_count"])]
    layer_values = [[] for _ in range(model["layer_count"])]
    observations: list[dict] = []

    def evaluate_token(token: int, position: int) -> list[float]:
        embedding = weights["model.embed_tokens.weight"]["values"]
        residual = embedding[token * hidden_size : (token + 1) * hidden_size]
        observe(observations, "embedding_out", position, [hidden_size], residual)
        for layer in range(model["layer_count"]):
            prefix = f"model.layers.{layer}"
            norm = rms_norm(
                residual,
                weights[f"{prefix}.input_layernorm.weight"]["values"],
                model["rms_norm_epsilon"],
            )
            observe(observations, f"block[{layer}].attention_norm_out", position, [hidden_size], norm)
            transpose_q = fault == "transpose"
            query = matvec(weights[f"{prefix}.self_attn.q_proj.weight"], norm, transpose_q)
            key = matvec(weights[f"{prefix}.self_attn.k_proj.weight"], norm)
            value = matvec(weights[f"{prefix}.self_attn.v_proj.weight"], norm)
            rope_position = position + 1 if fault == "rope-position" else position
            key_position = position + 1 if fault == "kv-position" else rope_position
            query = rotate_heads(query, query_heads, rope_position, model["rope_theta"])
            key = rotate_heads(key, kv_heads, key_position, model["rope_theta"])
            observe(observations, f"block[{layer}].q_post_rope", position, [query_heads, head_dim], query)
            observe(observations, f"block[{layer}].k_post_rope", position, [kv_heads, head_dim], key)
            observe(observations, f"block[{layer}].v", position, [kv_heads, head_dim], value)
            layer_keys[layer].append(split_heads(key, kv_heads))
            layer_values[layer].append(split_heads(value, kv_heads))
            attended, scores, probabilities = attention(
                query,
                query_heads,
                kv_heads,
                layer_keys[layer],
                layer_values[layer],
                fault == "mask",
            )
            cache_length = len(layer_keys[layer])
            observe(observations, f"block[{layer}].attention_scores", position, [query_heads, cache_length], scores)
            observe(observations, f"block[{layer}].attention_probabilities", position, [query_heads, cache_length], probabilities)
            attention_out = matvec(weights[f"{prefix}.self_attn.o_proj.weight"], attended)
            observe(observations, f"block[{layer}].attn_out", position, [hidden_size], attention_out)
            post_attention = [left + right for left, right in zip(residual, attention_out)]
            observe(observations, f"block[{layer}].post_attention_residual", position, [hidden_size], post_attention)
            ffn_norm = rms_norm(
                post_attention,
                weights[f"{prefix}.post_attention_layernorm.weight"]["values"],
                model["rms_norm_epsilon"],
            )
            observe(observations, f"block[{layer}].ffn_norm_out", position, [hidden_size], ffn_norm)
            gate = matvec(weights[f"{prefix}.mlp.gate_proj.weight"], ffn_norm)
            up = matvec(weights[f"{prefix}.mlp.up_proj.weight"], ffn_norm)
            product = [
                (gate_value / (1.0 + math.exp(-gate_value))) * up_value
                for gate_value, up_value in zip(gate, up)
            ]
            observe(observations, f"block[{layer}].mlp_gate", position, [model["intermediate_size"]], gate)
            observe(observations, f"block[{layer}].mlp_up", position, [model["intermediate_size"]], up)
            observe(observations, f"block[{layer}].mlp_product", position, [model["intermediate_size"]], product)
            mlp_out = matvec(weights[f"{prefix}.mlp.down_proj.weight"], product)
            observe(observations, f"block[{layer}].mlp_out", position, [hidden_size], mlp_out)
            if fault == "omission":
                residual = post_attention
            else:
                residual = [left + right for left, right in zip(post_attention, mlp_out)]
            observe(observations, f"block[{layer}].resid_out", position, [hidden_size], residual)
        final_norm = rms_norm(
            residual, weights["model.norm.weight"]["values"], model["rms_norm_epsilon"]
        )
        observe(observations, "final_norm_out", position, [hidden_size], final_norm)
        head_name = "model.embed_tokens.weight" if model["tied_embeddings"] else "lm_head.weight"
        logits = matvec(weights[head_name], final_norm)
        observe(observations, "logits", position, [model["vocab_size"]], logits)
        observe(observations, "filtered_logits", position, [model["vocab_size"]], logits)
        return logits

    logits: list[float] = []
    for token in prompt:
        logits = evaluate_token(token, len(layer_keys[0]))
    for emission in range(steps):
        selected = 0
        for token in range(1, len(logits)):
            if logits[token] > logits[selected]:
                selected = token
        visible_tokens.append(selected)
        if emission + 1 < steps:
            logits = evaluate_token(selected, len(layer_keys[0]))
    return {
        "committed_positions": len(layer_keys[0]),
        "observations": observations,
        "token_ids": visible_tokens,
    }


def ordered_f64(bits: int) -> int:
    if bits >> 63:
        return (~bits) & ((1 << 64) - 1)
    return bits | (1 << 63)


def compare(case: dict, actual: dict) -> dict:
    reference = case.get("reference")
    if not isinstance(reference, dict):
        raise InvalidCase("reference must be an object")
    mismatches = []
    if actual["token_ids"] != reference.get("token_ids"):
        mismatches.append({"kind": "token_ids", "expected": reference.get("token_ids"), "actual": actual["token_ids"]})
    if actual["committed_positions"] != reference.get("committed_positions"):
        mismatches.append({"kind": "committed_positions", "expected": reference.get("committed_positions"), "actual": actual["committed_positions"]})
    expected_observations = reference.get("observations")
    if not isinstance(expected_observations, list):
        raise InvalidCase("reference.observations must be a list")
    relation = case["validation_relation"]["kind"]
    distances = {
        "compared_values": 0,
        "max_absolute": 0.0,
        "max_relative": 0.0,
        "max_f64_ulp": 0,
        "relative_unbounded": False,
    }
    if len(actual["observations"]) != len(expected_observations):
        mismatches.append({"kind": "observation_count", "expected": len(expected_observations), "actual": len(actual["observations"])})
    for index, (expected, observed) in enumerate(zip(expected_observations, actual["observations"])):
        for field in ("logical_point", "position", "shape"):
            if observed[field] != expected.get(field):
                mismatches.append({"kind": "observation_structure", "index": index, "field": field, "expected": expected.get(field), "actual": observed[field]})
        encoded_values = expected.get("f64_bits")
        if not isinstance(encoded_values, list):
            raise InvalidCase("observation f64_bits must be a list")
        if len(encoded_values) != len(observed["values"]):
            mismatches.append({"kind": "value_count", "index": index, "expected": len(encoded_values), "actual": len(observed["values"])})
        for coordinate, (encoded, actual_value) in enumerate(zip(encoded_values, observed["values"])):
            expected_value = bits_to_f64(encoded)
            expected_bits = f64_bits(expected_value)
            actual_bits = f64_bits(actual_value)
            absolute = abs(actual_value - expected_value)
            if expected_value != 0.0:
                relative = absolute / abs(expected_value)
            else:
                relative = 0.0
                if absolute != 0.0:
                    distances["relative_unbounded"] = True
            ulp = abs(ordered_f64(actual_bits) - ordered_f64(expected_bits))
            distances["compared_values"] += 1
            distances["max_absolute"] = max(distances["max_absolute"], absolute)
            distances["max_relative"] = max(distances["max_relative"], relative)
            distances["max_f64_ulp"] = max(distances["max_f64_ulp"], ulp)
            if relation == "exact_f64":
                agrees = actual_bits == expected_bits
                expected_relation_bits = f"{expected_bits:016x}"
                actual_relation_bits = f"{actual_bits:016x}"
            else:
                expected_projected = project_f64_to_f32_bits(expected_value)
                actual_projected = project_f64_to_f32_bits(actual_value)
                agrees = actual_projected == expected_projected
                expected_relation_bits = f"{expected_projected:08x}"
                actual_relation_bits = f"{actual_projected:08x}"
            if not agrees:
                mismatches.append({
                    "kind": "floating_relation",
                    "logical_point": expected.get("logical_point"),
                    "position": expected.get("position"),
                    "coordinate": coordinate,
                    "relation": relation,
                    "expected_bits": expected_relation_bits,
                    "actual_bits": actual_relation_bits,
                })
    return {
        "case_id": case.get("case_id"),
        "distances": distances,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "relation": relation,
        "state_digest": {
            "comparison": "excluded_by_R12",
            "format_checked": True,
        },
        "status": "pass" if not mismatches else "mismatch",
    }


def validate(path: Path, fault: Optional[str]) -> dict:
    case = load_case(path)
    return compare(case, evaluate(case, fault))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    validate_parser = subcommands.add_parser("validate")
    validate_parser.add_argument("case", type=Path)
    validate_parser.add_argument("--fault", choices=FAULTS)
    arguments = parser.parse_args()
    try:
        report = validate(arguments.case, arguments.fault)
    except (InvalidCase, OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        print(json.dumps({"error": str(error), "status": "invalid"}, sort_keys=True))
        return 2
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
