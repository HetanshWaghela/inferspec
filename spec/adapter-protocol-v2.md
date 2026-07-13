# InferSpec adapter protocol v2

Status: frozen for the bounded llama.cpp b9986 proof spike. Mathematical profile version 0 and all
protocol v1 framing, sequencing, identity, observation, completion, error, path, and binary rules
remain unchanged.

## Compatibility decision

Protocol v1 cannot truthfully describe the exact llama.cpp spike envelope. Its context vocabulary
contains only the validated-reference and stock-Candle predicates. Reusing either would overclaim
capability, while changing v1 would violate its frozen status.

No external consumer or release exists. Runtime support therefore moves to protocol v2, and no v1
compatibility runtime is implemented. The complete protocol v1 document remains immutable.

## Capability successor

Protocol v2 adds one `ContextConstraint` value:

```text
stock_llama_cpp_b9986_v0
```

It accepts exactly:

```text
profile version          = 0
architecture             = dense_llama_gqa_v0
device                   = cpu
weight dtype             = f32
operational KV dtype     = f32
vocabulary size          = 3
context length           = 4
decoder layers           = 1
hidden size              = 4
query heads              = 2
key/value heads          = 1
intermediate size        = 6
tied embeddings          = true or false
```

`rope_theta` and `rms_norm_epsilon` are supported only when their
`f64 -> f32 -> f64` round trips preserve the exact binary64 value. The already-validated
`CaseSpec` supplies the token-domain and R7 context relationship. No padded native context,
derived GGUF property, graph signature, resource measurement, tolerance, or comparison policy is
advertised as mathematical capability.

The reference and Candle predicates are byte-for-byte unchanged apart from their enclosing
handshake's protocol version. The llama predicate is shared by handshake advertisement and
pre-execution rejection.
