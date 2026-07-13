# InferSpec specification v0

`VERSION` is the pinned specification boundary consumed by the workspace. Published specification
versions are immutable. Profiles, invariants, and schemas will be added only by their corresponding
implementation tasks and decision records.

The versioned comparison profile is indexed at
[`profiles/v0-comparison-policy.json`](profiles/v0-comparison-policy.json). Its
v0 near-tie and numeric comparison policies are explicitly unavailable; no
tolerance or separation rule is part of the current normative specification.

The mathematical/specification boundary remains v0. Adapter wire protocols are
separately versioned:

- `adapter-protocol-v0.md` archives the frozen F-07 wire contract;
- `adapter-protocol-v1.md` archives the frozen F-09 wire contract, adding
  exact observation position coverage and capability-declared optional state;
- `adapter-protocol-v2.md` is the current proof-spike successor. It adds only the exact
  llama.cpp b9986 capability predicate needed for truthful negotiation.
