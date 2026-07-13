# InferSpec specification v0

`VERSION` is the pinned specification boundary consumed by the workspace. Published specification
versions are immutable. Profiles, invariants, and schemas will be added only by their corresponding
implementation tasks and decision records.

The mathematical/specification boundary remains v0. Adapter wire protocols are
separately versioned:

- `adapter-protocol-v0.md` archives the frozen F-07 wire contract;
- `adapter-protocol-v1.md` is the current frozen F-09 wire contract, adding
  exact observation position coverage and capability-declared optional state.
