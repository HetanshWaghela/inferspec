# Gate A item 1: 1,000-fixture structural-validity evidence

- **Status:** SATISFIED by the single predeclared campaign below.
- **Date:** 2026-08-24
- **Gate criterion:** 1,000 generated fixtures are structurally valid.
- **Implementation revision:** `f6e10462a26b6ade4b142ef8ad1e9c6d5b9f5bd9`
  (`WI-1: materialize generated fixtures and add campaign CLI`)
- **Scope:** generation, schema validation, real-safetensors materialization, verified
  content-addressed publication, and descriptive corpus identity only.

This record closes only Gate A item 1. It establishes no adapter-load, execution, repeatability,
comparison, fault-detection, localization, reduction, replay, or conformance result.

## Predeclared campaign

The campaign parameters were fixed before execution:

| Parameter | Value |
|---|---|
| Count | `1000` |
| Base seed | `0` |
| Per-fixture seed | `base_seed + index (checked)` |
| Generator version | `0` |
| RNG | `rand_chacha::ChaCha8Rng` |
| Store | one dedicated OS-temporary path outside the repository |
| Retry policy | preserve the first valid campaign result; no seed shopping |

The working tree was clean at the implementation revision. The filesystem had 16 GiB available
before the run. The already-built debug binary was used to avoid an unnecessary release rebuild.

## Exact execution

Temporary root:

```text
<os-temp-dir>/inferspec-gate-a-item1.XXXXXX.L5Cq0Zokw1
```

Exact command:

```sh
/usr/bin/time -l target/debug/inferspec generate \
  --count 1000 \
  --seed 0 \
  --store <os-temp-dir>/inferspec-gate-a-item1.XXXXXX.L5Cq0Zokw1/store \
  > <os-temp-dir>/inferspec-gate-a-item1.XXXXXX.L5Cq0Zokw1/summary.json
```

The command exited `0`. `/usr/bin/time -l` reported 59.34 seconds wall time, 25.60 seconds user
time, 1.84 seconds system time, and 9,469,952 bytes maximum resident set size. The campaign driver
is sequential and reused one staging directory.

## Exact result

The 364-byte stdout document, shown verbatim, was:

```json
{"attempted":1000,"base_seed":"0","corpus_identity":"f7a5e7c19b34cb0fa0ddc784b3e9a345131e2345ed0362fb2d49a3110da42f47","failures":[],"generator_version":0,"published":1000,"rng_algorithm":"rand_chacha::ChaCha8Rng","schema":"inferspec.generation-campaign","seed_derivation":"base_seed + index (checked)","structurally_valid":1000,"unique_fixtures":1000,"version":0}
```

| Result | Value |
|---|---|
| Attempted | `1000` |
| Structurally valid | `1000` |
| Published | `1000` |
| Unique fixtures | `1000` |
| Typed failures | `0` |
| Corpus identity | `f7a5e7c19b34cb0fa0ddc784b3e9a345131e2345ed0362fb2d49a3110da42f47` |
| SHA-256 of exact summary bytes | `65af5aed9f52acd804dff53fd58c27ea6f2385b05aeb60daee14c877267d5f87` |

Independent post-run checks established:

- the stdout document re-parsed and re-encoded to the exact same sorted, compact JSON bytes;
- its final byte was `}` (`125`), proving there was no trailing newline;
- the store contained exactly 1,000 fixture leaf directories and 1,000
  `manifest.canonical.json` files;
- the store contained 7,000 files total, seven verified bundle files per fixture;
- the temporary store occupied 321 MiB.

Publication was not a file-count-only operation. `FixtureStore::publish` verified every bundle
before returning its content identity, and the campaign emitted its summary only after all 1,000
publications succeeded.

## Validation before execution

All WI-1 repository gates passed at the implementation revision, with Cargo limited to two build
jobs and tests limited to two threads:

```text
cargo fmt --all --check                                                        PASS
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings PASS
cargo test --workspace --all-features --locked                                PASS (1 evidence smoke ignored)
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --all-features --no-deps --locked PASS
cargo deny --locked check                                                      PASS
python3 -m unittest discover -s research/product-validation/tools -p 'test_dv01_*.py' PASS (34)
python3 research/product-validation/tools/dv01_validator.py check-templates research/product-validation/templates PASS
python3 research/product-validation/tools/dv01_validator.py check-policy research/product-validation/policy/dv01-v0-draft.json PASS
python3 -m unittest discover -s tools -p 'test_w1_*.py'                       PASS (54)
python3 -m unittest discover -s validators/v0 -p 'test_*.py'                  PASS (11)
```

`cargo deny` retained the existing informational duplicate-`getrandom` warning; advisories,
bans, licenses, and sources all passed.

The runtime was Apple AArch64 Darwin with `rustc 1.94.0 (4a4ef493e 2026-03-02)`. The raw summary
and generated fixture store remained outside Git and are not acceptance artifacts. This Markdown
record is the retained evidence.

## Disposition

Gate A item 1's minimum evidence in `plan.md` §6 is complete: exact generator/RNG identity and
seed derivation, exact denominator, 1,000/1,000 structural validity, and corpus identity are all
recorded. Gate A remains incomplete; items 2, 4, 5, 6, 8, and 9 stay open.
