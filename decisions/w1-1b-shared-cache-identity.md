# W1.1b dyld shared-cache component identity

- **Status:** Accepted scoped successor to W1.1b auditable proofs
- **Task:** `W1.1b` successor scope
- **Companion to:** [`w1-1b-candle-closure-contract.md`](w1-1b-candle-closure-contract.md)
- **Governing source:** [`inferspec_final_flexible_plan.md`](../inferspec_final_flexible_plan.md)
  and [`plan.md`](../plan.md), Revision 11
- **Decision owner:** InferSpec architect
- **Date:** 2026-08-23 (amended same day after prior-art research)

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

## Evidence basis

All findings measured on this machine (macOS 26.6.1, build 25G76, Apple silicon) or verified
against Apple's published dyld sources:

- The cache lives at
  `/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_arm64e{,.01,…}`
  — a set of ~13 files (main + numbered sub-caches + data/linkedit sub-caches), 6.2 GiB total,
  root-owned, each file individually code-signed with its own CDHash.
- Every cache file begins with ASCII magic `dyld_v1  arm64e` followed by a 16-byte UUID.
  Sub-cache headers additionally carry the main-cache UUID they belong to. Reading requires no
  execution and no special privileges; parsing headers via mmap is effectively free.
- `dyld_cache_image_text_info` entries carry a per-image UUID for every cached dylib — the
  format already contains exactly the component-level identifier this record needs.
- The install names of both missing libraries appear verbatim in the main cache bytes;
  membership is discoverable from cache bytes alone.
- Empirical equivalence: the on-disk header UUID equals both the in-memory header bytes and
  `dyld_all_image_infos.sharedCacheUUID` as reported by `task_info(TASK_DYLD_INFO)` on a live
  process — disk identity equals loaded identity on an SIP-enabled host with secure boot.
- Substitution resistance is platform-enforced: SIP file flags (`SF_RESTRICTED`, EPERM even for
  root), cryptex Image4 validation plus APFS root-hash authentication at graft time, per-file
  code signatures validated by dyld before mapping, kernel static trust caches pinning CDHashes
  of everything in the sealed volume, and inert legacy steering environment variables
  (`DYLD_SHARED_CACHE_DIR`, `DYLD_SHARED_REGION`).
- Prior art converges on layered identities: TPM measured boot (aggregate PCRs + per-component
  event log), OCI manifests + layer digests, Windows signed catalogs + per-file hashes under
  WDAC, SLSA builder identity + best-effort dependencies. No ecosystem treats "platform version
  + member name" alone as sufficient; all add per-member or aggregate digests once spoofing or
  drift appeared. Reproducible-Builds doctrine keeps environment facts in a separate record,
  never folded into artifact identity.

## Decision

### Three-layer identity for cache-resident components (`AppleDyldCacheV0`)

For a declared dependency whose install name does not resolve to a regular file, the reviewed
resolver classifies it as **cache-resident** instead of `Missing` when, and only when, all of
the following hold:

1. **Aggregate anchor.** The resolver enumerates every booted-cache file matching the pinned
   architecture prefix, verifies each header magic, and computes
   `BLAKE3(sorted_set_of_all_cache_file_uuid_hexes || arch)` as the aggregate digest. One
   member swap, one OS update, or one added sub-cache changes this digest and therefore fails
   closed into the existing reviewed-commit flow. This is the analog of an OCI manifest digest
   or a PCR set.
2. **Component identity.** The resolver locates the dependency's install name among the cache's
   image entries and reads that entry's per-image UUID from `dyld_cache_image_text_info`. The
   recorded component identity is
   `BLAKE3({aggregate_digest, install_name, image_uuid_hex})`. This is the analog of a Windows
   catalog hash entry: fine-grained identity exactly where the admission decision attaches.
3. **Posture record (advisory only).** The collector separately records SIP status, secure-boot
   mode, and OS build identifier in its transient report. These are never part of any matched
   digest; they exist so evidence consumers can detect Permissive-Security boots rather than
   silently inheriting the disk-equals-loaded equivalence assumption.

Admission treats a recorded cache-resident identity exactly like any other recorded identity:
it must equal the profile's reviewed expectation. A profile opts in through its closure-contract
revision — flipping cache-resident acceptance as a set, never half-flipped. If any check fails
(cache absent, magic mismatched, install name not found, image UUID unreadable), the component
records `Missing` and admission fails closed exactly as today.

### What stays forbidden

- No fallback to "the library exists somewhere."
- No hashing of multi-gigabyte cache payloads into identities: the platform cryptex seal
  anchors those bytes far more strongly than InferSpec could, and cost would be paid on every
  run for zero rigor gain.
- No use of external tool output (`dyld_info`, `otool`) as identity input; only direct reads of
  cache bytes by the reviewed resolver.
- No execution of the cache or of any resolved component.
- No folding of posture fields into matched digests.

## Nonclaims

This identifies, it does not trust: anchoring remains the platform cryptex mechanism. It makes
no cross-machine or cross-build portability claim — two machines on different OS builds produce
different identities, which is correct fail-closed behavior; each machine records what it
actually runs against, and replay eligibility still flows exclusively through W1.2's later
verified-private-copy launch binding. It adds no replay surface, verdict, tolerance, or Gate A
claim.

## Revisit trigger

Any change in cache header or text-info format, any need to admit components absent from the
booted cache, Rosetta/AOT cache families needing separate treatment, or a requirement for
cross-build identity equivalence requires revisiting this record.

## Owner and date

Owner: InferSpec architect

Date: 2026-08-23
