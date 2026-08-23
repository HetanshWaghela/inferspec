# W1.1b dyld shared-cache component identity

- **Status:** Proposed successor to W1.1b auditable proofs
- **Task:** `W1.1b` successor scope
- **Companion to:** [`w1-1b-candle-closure-contract.md`](w1-1b-candle-closure-contract.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 11
- **Decision owner:** InferSpec architect
- **Date:** 2026-08-23

## Context

Both real profiles now carry measured four-component closure contracts, and admission
fail-closes on their two system-library components (`libSystem.B.dylib`, `libiconv.2.dylib`)
because modern macOS keeps them inside the dyld shared cache: no regular file exists at the
declared install-name path, so the reviewed resolver honestly records `Missing` and the
contract's fail-closed rule rejects it. This is the last closure-side blocker for macOS trusted
admission.

The question this record answers: can a cache-resident component be *identified* with the same
rigor as a regular file — without executing anything, without trusting a version string, and
without weakening the no-fallback principle?

## Evidence basis (all measured on this machine, macOS 26.6.1 build 25G76)

- The cache lives at
  `/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_arm64e{,.01,…}`
  — 15 files, 6.2 GiB total, root-owned.
- Every file begins with the ASCII magic `dyld_v1  arm64e` followed by a 16-byte per-file UUID
  field. The main cache and its first sub-cache carry the same UUID prefix; `.dylddata`/
  `.dyldreadonly` sub-caches carry distinct sub-UUIDs. The header layout is stable, public,
  and documented in Apple's dyld source.
- The install names of both missing libraries appear verbatim in the main cache bytes
  (`libSystem.B.dylib` at offset `0x3c2d7`, `libiconv.2.dylib` at `0x3c375`) — membership is
  discoverable from cache bytes alone.
- Reading the cache requires no execution and no special privileges; the header and string
  regions are world-readable.
- The cache is cryptex-sealed by the OS: its bytes are hash-pinned by the OS trust store, which
  is why byte-level identity of cache contents is already anchored by the platform far more
  strongly than anything InferSpec could compute.

## Decision

### Cache-resident component identity v0 (`AppleDyldCacheV0` component status)

For a declared dependency whose install name does not resolve to a regular file, the reviewed
resolver MAY classify it as **cache-resident** instead of `Missing` when, and only when, all
of the following hold:

1. The booted cache directory contains a main cache whose header magic matches the pinned
   architecture (`dyld_v1  arm64e`).
2. The dependency's install name appears as an exact byte substring within that cache's
   read-only region (the region containing class/metadata strings), found via memory-mapped
   scan with a bounded search window.
3. The resolver records as the component identity: BLAKE3 over
   `{cache_main_uuid_hex, install_name}`, where `cache_main_uuid_hex` is the main cache
   header's UUID rendered as 32 lowercase hex characters. This ties the component to one exact
   sealed OS artifact, not to a version label.
4. The resolver additionally records the observed macOS build identifier (`sw_vers`
   `-buildVersion`) in the collector report as advisory context. It is not part of the
   identity digest and never participates in matching.

Admission treats a recorded cache-resident identity exactly like any other recorded identity:
it must equal the profile's reviewed expectation. A profile's closure contract gains nothing
automatically — accepting cache-resident components for a given profile is part of that
profile's reviewed contract revision, flipping as a set like every other gate.

### What stays forbidden

- No fallback to "the library exists somewhere": absence of the cache or of the install name in
  the cache still records `Missing` and fails closed.
- No hashing of multi-gigabyte cache contents into the identity (cost without rigor gain: the
  cryptex seal already anchors those bytes).
- No use of `dyld_info`, `otool`, or any external tool output as identity input; only direct
  reads of cache bytes by the reviewed resolver.
- No execution of the cache or any resolved component.

## Nonclaims

This does not claim the cache contents are trustworthy — it claims they are *identified*: bound
to one specific sealed OS artifact via its own header UUID plus the declared install name.
Trust anchoring remains the platform cryptex mechanism. It also does not claim cross-machine
portability of the digest: two machines on different OS builds produce different identities,
which is correct behavior under a fail-closed regime — each machine records what it actually
runs against, and replay eligibility still flows through W1.2's verified-private-copy binding.

## Revisit trigger

Any change in cache header format, any need to admit components not present in the booted
cache, or a requirement for cross-build identity equivalence requires revisiting this record.

## Owner and date

Owner: InferSpec architect

Date: 2026-08-23
