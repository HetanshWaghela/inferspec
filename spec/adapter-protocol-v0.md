# InferSpec adapter protocol v0

Status: frozen for the first proof-phase commitment horizon. Protocol changes
require a successor version. This document does not expand the v0 mathematical
profile or define external-engine capabilities.

## Transport

The control plane is a sequence of frames over stdin and stdout. Each frame is:

1. a four-byte unsigned big-endian JSON payload length;
2. exactly that many bytes of strict RFC 8785 canonical JSON.

Readers apply a fixed maximum before allocation. The reference adapter limit is
1 MiB. Clean EOF is valid only before the first prefix byte. Partial prefixes,
partial payloads, oversized declarations, noncanonical encodings, duplicate
object keys, unknown fields, unsafe JSON integers, and trailing data fail
closed.

Protocol version 0 has two client messages: `handshake` and `execute`. Every
message carries a validated portable request ID and `protocol_version: 0`.
Exactly one handshake must precede execution. Request IDs cannot be reused in a
process session.

Execution responses are zero-based, monotonically sequenced `observation`
events followed by exactly one terminal `complete` or `error` event. A gap,
repeat, wrong request ID, second terminal event, or post-terminal event is an
invalid protocol state.

## Capability predicate

Capabilities are constraint sets, never booleans. The v0 scalar reference
advertises only:

- immutable profile version 0;
- dense Llama-like GQA v0;
- scalar CPU execution;
- f32 source weights;
- f64 semantic KV state and observations;
- the fixture model's validated context bound;
- token embeddings;
- attention normalization, query, key, value, scores, probabilities, output,
  and post-attention residuals;
- feed-forward normalization, gate, up, product, output, and residuals;
- final normalization, logits, and filtered logits.

Capability sets are nonempty, sorted, and duplicate-free. A request outside an
adapter predicate must be reported as `unsupported_capability`; it is not an
engine failure.

## Data plane

Numeric payloads never appear as JSON arrays. An observation references an
immutable `BlobRef` containing:

- the ordinary lowercase BLAKE3 digest of the exact bytes;
- canonical decimal byte length;
- dtype and logical shape;
- canonical row-major layout;
- file storage kind;
- a normalized runner-root-relative portable path.

Paths use `/` separators and reject absolute paths, drive prefixes,
backslashes, NUL, empty components, `.`, and `..`. Blob filenames are derived
from their digest. Existing digest paths are reused only after exact-byte
verification and are never overwritten.

All observation values are IEEE 754 binary64 bit patterns in little-endian
order. Token IDs are unsigned 32-bit integers in little-endian order. The state
digest remains a lowercase BLAKE3 string in the terminal control message.

## Reference adapter

`inferspec-reference-adapter` loads only a fully verified canonical fixture,
parses its canonical scenario, and invokes the frozen scalar reference
identified by its exact evaluator ID. It prepares all immutable blobs before
emitting execution events. Fixture, reference, and adapter failures use typed,
path-free terminal errors.

Protocol v0 does not define HTTP, gRPC, sockets, external engines, cancellation,
runner isolation, or raw tensor layout consumption. Those concerns are outside
F-07.
