# InferSpec adapter protocol v1

Status: frozen for the F-09 proof-phase commitment horizon. Protocol changes
require a successor version. Mathematical profile version 0 remains unchanged.

## Compatibility decision

Protocol v0 made every terminal state digest mandatory and declared observation
families without their position extent. That could not represent R9's honest
absence of an external state hook or its final-position-only stock logits
minimum. No external protocol consumer or release exists. Runtime support moves
to protocol v1 rather than silently changing frozen v0; a v0 compatibility
runtime is not implemented.

Except for the typed capability and completion changes below, framing, strict
canonical JSON, request/session sequencing, error codes, blob references, path
rules, and binary encodings are exactly those documented by protocol v0.

## Transport

Every client message carries `protocol_version: 1`. Execution responses remain
zero-based monotonically sequenced `observation` events followed by exactly one
terminal `complete` or `error`. Readers reject oversized, partial, noncanonical,
duplicate-key, unknown-field, and trailing encodings before semantic use.

Handshake adapter and evaluator identities are typed 1-to-128-character values
using only portable ASCII alphanumerics, `.`, `_`, and `-`. Empty, whitespace,
Unicode, path, and shell syntax is rejected during construction and decoding.

## Typed capability constraints

The profile, architecture, device, weight dtype, KV dtype, and context domains
are nonempty sorted unique sets. Observation claims are sorted, unique by
family, and must contain final logits. The semantic-state set is sorted and
unique but may be empty. A constructor and strict deserializer preserve these
invariants; no public field permits an invalid predicate.

Each observation claim contains one `ObservablePoint` and exactly one
`PositionCoverage`:

- `all_evaluated_positions` requires the point at every committed position;
- `final_evaluated_position` requires the point only at
  `committed_positions - 1`.

A predicate cannot contain two coverage claims for the same point. The scalar
reference advertises all evaluated positions for all 18 families. Any v0-profile
adapter must advertise final logits with either exact coverage. Other hidden
families and filtered logits are optional and are reported unavailable when not
claimed.

`state_observations` currently has the typed value
`semantic_kv_digest_v0`. The reference advertises it. An adapter with no state
hook uses an empty set.

## Completion and data plane

Observation values remain finite IEEE 754 binary64 little-endian blobs in
canonical row-major logical layout. Token IDs remain unsigned 32-bit
little-endian blobs. Blob length and BLAKE3 digest are exact.

The terminal `state_digest` is present exactly when the predicate advertises
`semantic_kv_digest_v0`; otherwise the field is absent. Presence and capability
must agree. Explicit JSON `null` is invalid. The digest's R9 mathematics and
bytes do not change.

Protocol v1 does not define HTTP, gRPC, sockets, external-engine integration,
network/filesystem sandboxing, tolerances, or raw engine tensor layouts.
