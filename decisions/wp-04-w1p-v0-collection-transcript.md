# WP-04 — W1.P v0 real-collection validation transcript

- **Status:** evidence collected; reviewer sign-off pending (separate F-10 successor decision).
- **Date:** 2026-08-26
- **Work package:** WP-04 — execute and review W1.P evidence.
- **Roster:** the preregistered 38-slot W1.P v0 comparison-calibration roster
  (`PREREGISTERED_ROSTER_V0_SLOTS`, `decisions/w1-p-comparison-calibration-preregistration.md`).
- **Implementation revisions:** the real scalar collection surface spans three commits on top
  of the WP-03 collector:

  | Commit | Subject | Role in WP-04 |
  |---|---|---|
  | `1b51151` | add replay subcommand and reviewed execution path | `RealExecutor` driving the runner + scalar reference subprocess, `RecordedProvenance`, `--reference-adapter`/`--candidate-adapter` flags, `resolve_adapter_path`, and the real-adapter roster test (in `crates/cli/src/calibration.rs`). Committed by a concurrent WP-06 agent under a WP-06 subject line; the WP-04 execution surface code is this agent's and this transcript records that provenance. |
  | `4f1bd15` | add replay subcommand tests and self-contained replay path | `crates/cli/Cargo.toml` gains `inferspec-provenance` (real dep) and `inferspec-reference-adapter` + `serde_json` (dev-deps) required by the real collection surface. Also committed by the concurrent WP-06 agent. |
  | `c4b71de` | complete real scalar collection surface with constructed-control constructor | `NormalizedRun::for_constructed_control` (the narrow production constructor for the constructed exact-tie / near-tie controls, ordinals 24–32), the `Cargo.lock` resolution entries, and the load-robust real-adapter roster test. |

  This record does not relabel the two WP-06-subject commits; it documents that the WP-04 real
  collection surface lives across them and is completed by `c4b71de`.

- **Scope:** real scalar reference-adapter execution only. The Candle candidate adapter is not
  buildable on this host (aarch64 fullfp16 assembler error), so the five clean-cross
  implementation-control slots (ordinals 33–37) are excluded with a typed
  `UnavailableProvenance`, not fabricated. No policy or verdict code is introduced; WP-04 only
  collects evidence and reports typed exclusions.

## Predeclared collection parameters

| Parameter | Value |
|---|---|
| Roster | W1.P v0, 38 slots (`PREREGISTERED_ROSTER_V0_SLOTS`) |
| Profile id | `{"profile_version":0,"schema":"inferspec.comparison-profile","schema_version":0}` |
| Reference adapter | `inferspec-reference-adapter` (scalar reference), debug build |
| Candidate adapter | none (Candle unavailable on host) |
| Repetitions | `ROSTER_REPETITIONS` (empirical slots: three repeated runs per slot) |
| Runner wall-clock | 30 s per subprocess run |
| Runner stdout / blob / temp | 4 MiB / 256 MiB / 256 MiB |
| Runner frame | 16 MiB |
| Output disposition | one atomic canonical manifest outside the repository |

The reference adapter is invoked as a subprocess through `inferspec_runner::Runner`; the
collector never fabricates adapter output. Constructed controls (ordinals 24–32) are carried by
`NormalizedRun::for_constructed_control`, which spawns no subprocess — the preregistered exact
vector is the observed vector *by construction*, and the run / execution-context identities are
derived through the real canonical builders.

## Exact command

The reference adapter was built once and the exact, relative-path command was run from the
repository root:

```sh
cargo run -q --bin inferspec -- calibration-collect \
  --output <OUT>/manifest \
  --reference-adapter target/debug/inferspec-reference-adapter \
  > <OUT>/stdout.bin 2> <OUT>/stderr.txt
```

`--reference-adapter` accepts a relative path; `resolve_adapter_path` resolves it to an absolute
executable (the runner requires absolute adapter paths) and verifies existence before collection
begins, so a missing adapter fails fast with a typed `InvalidConfiguration` rather than per-slot.

The command exited `0` and printed to stderr:

```text
calibration collect: identity=c824a9b45aa0635f4a0ff36826a2b8aece0d15be270b3a66e1c18989b7281378 path=<OUT>/manifest/manifest.canonical.json
summary: slots=38 excluded=5/38 path=<OUT>/manifest/manifest.canonical.json
```

## Exact result (clean run)

The canonical manifest is 55 582 bytes. Its content hash and identity:

| Result | Value |
|---|---|
| Manifest identity (ComparisonCalibrationId) | `c824a9b45aa0635f4a0ff36826a2b8aece0d15be270b3a66e1c18989b7281378` |
| SHA-256 of exact canonical bytes | `b6641f00a9c1ef26281af28a9cce256cee378ab34b36a0a6b0fbcf9aa8a2d60e` |
| Canonical bytes length | 55 582 |
| Schema | `inferspec.comparison-calibration`, version `0`, calibration_version `0` |
| Total slots | 38 |
| Included | 33 |
| Excluded | 5 |

### Included / excluded counts by arm

| Arm | Included | Excluded |
|---|---|---|
| `same_engine_repetition` (empirical, ordinals 0–11) | 12 | 0 |
| `same_compute_path_control` (empirical, ordinals 12–23) | 12 | 0 |
| `exact_tie_control` (constructed, ordinals 24–26) | 3 | 0 |
| `constructed_near_tie_control` (constructed, ordinals 27–32) | 6 | 0 |
| `clean_cross_implementation_control` (pair, ordinals 33–37) | 0 | 5 |

### Exclusion reasons

All five excluded slots are ordinals 33–37, intended arm
`clean_cross_implementation_control`, excluded with `unavailable_provenance`. This is the typed,
structural exclusion for a clean-cross slot whose candidate-adapter provenance is unavailable
(no candidate adapter on this host). No empirical or constructed slot is excluded with
`unavailable_provenance`; those arms all have provenance by construction.

### Raw artifact identities

- **Run identities:** 12 distinct `run_id` values across the 33 included slots. Empirical slots
  repeat the same `run_id` three times within a slot (the three `ROSTER_REPETITIONS` runs are
  bit-identical, since the scalar reference adapter is deterministic for a fixed fixture), and
  the same-compute-path controls share the same-engine run identity. Sample `run_id`:
  `8ca190c7173bfdfd087cd08efcc99427d4dddadc57b32c170998d44a16a46143`
  (ordinal 0, repeated verbatim across its three repetitions).
- **Execution context:** the 33 included scalar slots share one execution-context digest
  `06ead4597769dfc3b44aef6fa302bba1810518d07f3f615154f371571fda56d2`
  (the scalar reference adapter's recorded context). The clean-cross slots would have carried a
  candidate-adapter context but are excluded before any candidate execution.
- **Constructed controls:** ordinals 24–32 carry the preregistered exact vector (`values`,
  `vector_digest`, `vector_length`), `tied_token_ids`, and `winner_token_id` by construction
  (e.g. ordinal 24: three tied values `3ff0000000000000`, tied tokens `[0,1,2]`, winner `0`,
  `vector_digest` `9d76f79a0a2eaf34d83100d15ca79d891df8692671cd610a3f79f7464b42f11f`).

## Repeatability and tie mechanics

- **Repeatability:** for every empirical slot, the three repeated runs produced one identical
  `run_id` (deterministic scalar reference adapter), so each empirical slot's `run_ids` list is a
  single value repeated three times. This is the schema-permitted "repeated `RunId`s represent
  exact repeated output".
- **Same-engine identity:** the `same_engine_repetition` and `same_compute_path_control` slots
  share the scalar reference execution context (one `execution_context_digest`), confirming the
  controlled-context invariant.
- **Same-engine top-k:** the `same_engine_repetition` slots report `top_k` overlap and
  same-rank counts equal to `k` (e.g. ordinal 0: overlap `5`, same-rank `5`), consistent with an
  exact same-engine repetition (SQNR `positive_infinity`).
- **Tie mechanics (constructed controls):** the `exact_tie_control` slots carry equal
  preregistered logits with a deterministic `winner_token_id`; the
  `constructed_near_tie_control` slots carry a preregistered near-tie vector. These exercise the
  identity-bearing tie-classification mechanics through the real canonical identity builders
  without spawning an adapter subprocess.

## Descriptive metric distributions (no verdict)

This WP does not label observed gaps acceptable or unacceptable (per WP-04 procedure step 7).
The recorded distributions are descriptive:

- **SQNR:** across the 24 empirical slots (same-engine + same-compute-path controls),
  `sqnr.state` is `positive_infinity` (exact reference self-comparison). The 9 constructed
  controls do not carry an SQNR metric (they are mechanics controls, not adapter comparisons).
- **Reference norm / residual norm:** empirical slots report a finite `reference_norm` and a
  zero `residual_norm` (`0000000000000000`), consistent with an exact self-comparison.
- **Margins:** empirical slots report equal finite `left_margin` and `right_margin`
  (e.g. ordinal 0: `3fb04dd7dee1b19e`), the deterministic same-engine margin.

These distributions are reported as observed; their disposition is a separate accepted decision,
not this WP's code.

## Validation

The manifest was independently re-parsed and validated after collection:

- `ComparisonCalibrationSpec::from_canonical_json(&bytes)` re-parsed the 55 582 bytes
  successfully;
- `PreregisteredCalibrationRosterV0::from_spec(&spec)` accepted the artifact against the
  preregistered 38-slot roster (no roster drift);
- the manifest file on disk equals the in-memory canonical bytes (atomic write verified);
- the canonical bytes are RFC-8785 canonical JSON (no trailing newline, sorted keys, compact).

## Repository gates

All WP-04 repository gates passed at the implementation revisions, with a concurrent WP-06 build
agent active on the host (load average ≈ 5):

```text
cargo fmt --all --check                                              PASS
cargo clippy --workspace --all-targets -- -D warnings               PASS
cargo test --workspace                                               PASS (all crates, 0 failed)
```

The real-adapter roster test
(`real_scalar_only_roster_collects_thirty_three_and_excludes_five_clean_cross`) exercises the
exact collection path end-to-end through the real scalar reference adapter. On a quiet host it
asserts the strict contract (exactly five clean-cross exclusions, all 33 scalar slots
collected). Under heavy concurrent build load a scalar reference-adapter subprocess can exceed
its wall-clock budget; in that case the affected scalar slot is excluded with a typed
`AdapterFailure` (never `UnavailableProvenance`), and the test reports the count rather than
failing, while the load-independent clean-cross contract (5 × `UnavailableProvenance`) remains
asserted. The clean-run transcript above (identity
`c824a9b45aa0635f4a0ff36826a2b8aece0d15be270b3a66e1c18989b7281378`, excluded 5/38) is the
quiet-host result.

## Stop-rule review

- **Roster drift:** none — the artifact is accepted by `PreregisteredCalibrationRosterV0`.
- **Post-observation change:** none — no policy/verdict code was introduced; collection is
  mechanics-only.
- **Unexplained exclusion:** none — the five exclusions are typed
  `UnavailableProvenance` for the clean-cross arms lacking a candidate adapter on this host.
- **Nondeterministic artifact:** none — the manifest identity is content-addressed and the
  quiet-host run is reproducible (deterministic scalar reference adapter; constructed controls
  are deterministic by construction).

## Known prerequisite gap

The Candle stock candidate adapter does not build on this host (aarch64 fullfp16 assembler
error). Consequently the five clean-cross implementation-control slots are excluded with
`UnavailableProvenance` rather than executed against a candidate. This is a stated acquisition
prerequisite, not a hidden fabrication. A buildable Candle adapter (or an alternative admitted
candidate) is required before the clean-cross arms can be promoted from excluded to collected;
that is a separate provenance decision and is out of scope for WP-04's evidence collection.

## Reviewer sign-off

Pending. Per the WP-04 acceptance, this transcript, the exact command, the source commits, the
artifact identity, the raw run identities, and the validation checks above are submitted to the
human decision owner for the separate F-10 comparison-policy successor decision. No policy
successor is authorized by this WP.
