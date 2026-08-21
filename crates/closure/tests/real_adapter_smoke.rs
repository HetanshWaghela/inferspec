//! On-demand smoke test for `AppleDyldV0Resolver` against the REAL locally
//! built reference adapter binary.
//!
//! This is evidence smoke, not CI: it depends on a developer-built artifact at
//! the workspace-relative path `target/debug/inferspec-reference-adapter`.
//! Run it from the repository root with:
//!
//! ```text
//! cargo test -p inferspec-closure --test real_adapter_smoke -- --ignored --nocapture
//! ```
//!
//! Member fields of a resolved closure are private to `inferspec_closure`, so
//! every member-kind/status expectation below is expressed through member
//! counts; the comments spell out why each count entails the claimed kind and
//! status. Evidence output is restricted to counts and the manifest format:
//! component identities stay opaque and no path is ever printed.

use std::path::PathBuf;

use inferspec_closure::AppleDyldV0Resolver;
use inferspec_provenance::ClosureManifestFormat;

#[test]
#[ignore = "runs on demand against a locally built adapter; evidence smoke, not CI"]
fn resolves_real_reference_adapter_into_reviewed_closure() {
    // Locate the real adapter binary relative to this crate's manifest
    // (crates/closure -> workspace root -> target/debug).
    let adapter_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/debug/inferspec-reference-adapter");
    assert!(
        adapter_path.is_file(),
        "real adapter binary not found at {}; build it first with \
         `cargo build --locked -p inferspec-reference-adapter`",
        adapter_path.display()
    );

    // Resolution must succeed against the real image. Success itself pins the
    // subject member: the resolver rejects any subject that is not a regular
    // non-symlink little-endian 64-bit Mach-O image, and it always records
    // that subject as kind `Executable` with status `RegularNonSymlink`.
    let resolved = AppleDyldV0Resolver::new(&adapter_path)
        .resolve()
        .expect("real adapter binary must resolve into a reviewed closure");

    // The real adapter declares exactly two `LC_LOAD_DYLIB` entries
    // (/usr/lib/libiconv.2.dylib and /usr/lib/libSystem.B.dylib). Neither
    // exists as a regular file on modern macOS (both live only in the dyld
    // shared cache), so each contributes exactly one `OrdinaryLibrary` member
    // with status `Missing` and no nested traversal. The binary also declares
    // `LC_LOAD_DYLINKER` /usr/lib/dyld, which does exist as a regular file,
    // contributing exactly one `DynamicLoader` member. Together with the
    // subject that totals exactly four members; any additional declared
    // dependency, any library present on disk dragging in nested
    // dependencies, or an undeclared loader would change this count.
    assert_eq!(
        resolved.len(),
        4,
        "expected exactly subject + 2 missing system libraries + 1 dynamic loader"
    );

    // The production reviewed builder must accept the same traversal
    // unchanged: same component count, Apple dyld v0 format.
    let member_count = resolved.len();
    let reviewed = resolved
        .into_reviewed_closure()
        .expect("reviewed builder must accept the real adapter traversal");
    assert_eq!(reviewed.format(), ClosureManifestFormat::AppleDyldV0);
    assert_eq!(reviewed.len(), 4);
    assert_eq!(reviewed.len(), member_count);

    // Evidence output: counts and format only — never a path.
    eprintln!("closure format: {:?}", reviewed.format());
    eprintln!("resolved members (subject included): {member_count}");
    eprintln!("reviewed components: {}", reviewed.len());
}
