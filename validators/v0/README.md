# InferSpec v0 independent validator

`validator.py` is a Python-standard-library scalar implementation of the frozen v0 equations. It
does not import, bind, or translate the Rust reference. The Rust acceptance bridge generates the
golden JSON from live reference runs and verifies the checked copies before invoking Python.
It discovers Python 3.8 or newer through `INFERSPEC_PYTHON`, `python3`, then `python`, so the same
acceptance bridge runs on the configured Linux, macOS, and Windows jobs.

Each case fixes either `exact_f64` or `projected_f32` in metadata before comparison. Binary32
projection is explicit integer round-to-nearest, ties-to-even logic. Binary64 absolute, relative,
and ULP distances are measurements only and never pass thresholds. Structure and token IDs compare
exactly. Every floating observation, including semantic K/V components, crosses the declared exact
relation. `state_digest` is checked for its canonical wire form but excluded from independent
comparison as required by R12 because Python's standard library does not provide BLAKE3.

Run focused acceptance with:

```console
cargo test -p inferspec-reference --test f06_validator --locked
```

Regenerate the reference-owned golden artifacts with the proper Rust generator path:

```console
INFERSPEC_REGENERATE_F06_GOLDENS=1 \
  cargo test -p inferspec-reference --test f06_validator \
  generated_goldens_match_current_rust_reference --locked
```
