include!(concat!(env!("OUT_DIR"), "/native_build_evidence.rs"));

/// Audited evidence for the exact pinned native build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeBuildEvidence;

impl NativeBuildEvidence {
    /// Returns the exact pinned source commit.
    #[must_use]
    pub const fn source_commit(self) -> &'static str {
        SOURCE_COMMIT
    }

    /// Returns the exact pinned source tree.
    #[must_use]
    pub const fn source_tree(self) -> &'static str {
        SOURCE_TREE
    }

    /// Returns the exact pinned Git-manifest digest.
    #[must_use]
    pub const fn source_manifest_sha256(self) -> &'static str {
        SOURCE_MANIFEST_SHA256
    }

    /// Returns the exact pinned upstream-license digest.
    #[must_use]
    pub const fn license_sha256(self) -> &'static str {
        LICENSE_SHA256
    }

    /// Returns the exact non-stock effective-source policy identifier.
    #[must_use]
    pub const fn source_policy(self) -> &'static str {
        SOURCE_POLICY
    }

    /// Returns the SHA-256 digest of the reviewed source correction.
    #[must_use]
    pub const fn source_patch_sha256(self) -> &'static str {
        SOURCE_PATCH_SHA256
    }

    /// Returns the SHA-256 digest of the corrected effective `ggml.c`.
    #[must_use]
    pub const fn effective_ggml_c_sha256(self) -> &'static str {
        EFFECTIVE_GGML_C_SHA256
    }

    /// Returns the newline-delimited effective-source changed-file set.
    #[must_use]
    pub const fn effective_source_changed_files(self) -> &'static str {
        EFFECTIVE_SOURCE_CHANGED_FILES
    }

    /// Returns the frozen upstream build number.
    #[must_use]
    pub const fn build_number(self) -> u32 {
        BUILD_NUMBER
    }

    /// Returns the selected native configuration.
    #[must_use]
    pub const fn configuration(self) -> &'static str {
        CONFIGURATION
    }

    /// Returns the exact native sanitizer mode, or `none` for production builds.
    #[must_use]
    pub const fn sanitizer(self) -> &'static str {
        SANITIZER
    }

    /// Returns the native Cargo target triple.
    #[must_use]
    pub const fn target(self) -> &'static str {
        TARGET
    }

    /// Returns the portable single-configuration generator.
    #[must_use]
    pub const fn generator(self) -> &'static str {
        GENERATOR
    }

    /// Returns the `Ninja` version used to construct the native closure.
    #[must_use]
    pub const fn ninja_version(self) -> &'static str {
        NINJA_VERSION
    }

    /// Returns the number of static archives in the built closure.
    #[must_use]
    pub const fn static_archives(self) -> usize {
        STATIC_ARCHIVES
    }

    /// Returns the number of audited native compile units.
    #[must_use]
    pub const fn compile_units(self) -> usize {
        COMPILE_UNITS
    }

    /// Returns the recorded C and C++ compiler paths, identities, and versions.
    #[must_use]
    pub const fn compiler_manifest(self) -> &'static str {
        COMPILER_MANIFEST
    }

    /// Returns the SHA-256 digest of the compiled-source manifest.
    #[must_use]
    pub const fn compiled_source_manifest_sha256(self) -> &'static str {
        COMPILED_SOURCE_MANIFEST_SHA256
    }

    /// Returns the exact static-archive path, size, and SHA-256 manifest.
    #[must_use]
    pub const fn archive_manifest(self) -> &'static str {
        ARCHIVE_MANIFEST
    }

    /// Returns the SHA-256 digest of the static-archive manifest.
    #[must_use]
    pub const fn archive_manifest_sha256(self) -> &'static str {
        ARCHIVE_MANIFEST_SHA256
    }

    /// Returns the number of separately audited `InferSpec` bridge compile units.
    #[must_use]
    pub const fn bridge_compile_units(self) -> usize {
        BRIDGE_COMPILE_UNITS
    }

    /// Returns the exact bridge source-path and SHA-256 manifest.
    #[must_use]
    pub const fn bridge_source_manifest(self) -> &'static str {
        BRIDGE_SOURCE_MANIFEST
    }

    /// Returns the SHA-256 digest of the bridge source manifest.
    #[must_use]
    pub const fn bridge_source_manifest_sha256(self) -> &'static str {
        BRIDGE_SOURCE_MANIFEST_SHA256
    }

    /// Returns the exact bridge archive name, size, and SHA-256 manifest.
    #[must_use]
    pub const fn bridge_archive_manifest(self) -> &'static str {
        BRIDGE_ARCHIVE_MANIFEST
    }

    /// Returns the SHA-256 digest of the bridge archive manifest.
    #[must_use]
    pub const fn bridge_archive_manifest_sha256(self) -> &'static str {
        BRIDGE_ARCHIVE_MANIFEST_SHA256
    }

    /// Returns the bridge compiler path and reported version.
    #[must_use]
    pub const fn bridge_compiler_manifest(self) -> &'static str {
        BRIDGE_COMPILER_MANIFEST
    }

    /// Returns the newline-delimited system libraries explicitly requested by the build script.
    #[must_use]
    pub const fn system_link_libraries(self) -> &'static str {
        SYSTEM_LINK_LIBRARIES
    }

    /// Returns the normalized bridge compile-policy and compiler-argument manifest.
    #[must_use]
    pub const fn bridge_flags(self) -> &'static str {
        BRIDGE_FLAGS
    }

    /// Returns the SHA-256 digest of the normalized bridge flag manifest.
    #[must_use]
    pub const fn bridge_flags_sha256(self) -> &'static str {
        BRIDGE_FLAGS_SHA256
    }

    /// Returns the normalized `BLAKE3` CMake-cache digest.
    #[must_use]
    pub const fn cache_digest(self) -> &'static str {
        CACHE_DIGEST
    }

    /// Returns the normalized `BLAKE3` compile-command digest.
    #[must_use]
    pub const fn compile_commands_digest(self) -> &'static str {
        COMPILE_COMMANDS_DIGEST
    }

    /// Returns the `CMake` version used to construct the native closure.
    #[must_use]
    pub const fn cmake_version(self) -> &'static str {
        CMAKE_VERSION
    }
}

/// Returns the audited build evidence generated before Rust compilation.
#[must_use]
pub const fn native_build_evidence() -> NativeBuildEvidence {
    NativeBuildEvidence
}
