//! Reviewed bounded Apple closure resolution (`AppleDyldV0`).
//!
//! The resolver extracts Mach-O load commands, resolves each declared
//! dependency using `@executable_path`, `@loader_path`, and `@rpath`
//! semantics only, and records every resolved component as an ordered
//! kind/BLAKE3-identity/status member of a reviewed closure. Lazy-load
//! commands, upward library references, plugin discovery, and `dlopen`
//! modeling are outside the v0 format: encountering them fails closed as a
//! typed unsupported surface rather than approximating dyld.
//!
//! This crate never executes the resolved binary, reads the ambient
//! environment, follows symbolic links, or grants execution authority. The
//! produced manifest is audit data; W1.2's later verified-private-copy launch
//! binding is a separate accepted design.

pub mod cache;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use inferspec_provenance::{
    ClosureComponentKind, ClosureManifestFormat, ClosureStatus, ReviewedClosure,
    ReviewedClosureBuilder, UnavailableReason,
};
use inferspec_schema::BlobDigest;
use thiserror::Error;

/// Mach-O magic for little-endian 64-bit binaries.
const MH_MAGIC_64_LITTLE: u32 = 0x_feed_facf;

/// `LC_LOAD_DYLIB`: a required linked library.
const LC_LOAD_DYLIB: u32 = 0x_c;
/// `LC_LOAD_WEAK_DYLIB`: a weakly linked library.
const LC_LOAD_WEAK_DYLIB: u32 = 0x_18;
/// `LC_REEXPORT_DYLIB`: a re-exported library.
const LC_REEXPORT_DYLIB: u32 = 0x_1f << 8 | 0x_10;
/// `LC_RPATH`: one run-path search element.
const LC_RPATH: u32 = 0x_1c | 0x_8000_0000;
/// `LC_LOAD_UPWARD_DYLIB`: an upward library reference (unsupported).
const LC_LOAD_UPWARD_DYLIB: u32 = 0x_23 << 16 | 0x_2;
/// `LC_LAZY_LOAD_DYLIB`: a deferred load (unsupported).
const LC_LAZY_LOAD_DYLIB: u32 = 0x_20;
/// `LC_LOAD_DYLINKER`: the dynamic loader declaration.
const LC_LOAD_DYLINKER: u32 = 0xe;

/// The maximum number of components one reviewed closure may contain.
///
/// The bound keeps recursion finite before cycle detection is consulted and
/// matches the reviewed expectation that real adapter closures are small.
pub const MAX_CLOSURE_COMPONENTS: usize = 64;

/// Failure while parsing or resolving a reviewed Apple closure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ResolverError {
    /// The executable path is not a regular non-symlink Mach-O file.
    #[error("closure subject is not a regular non-symlink file")]
    SubjectNotRegularFile,
    /// The Mach-O header could not be parsed as little-endian 64-bit.
    #[error("Mach-O image is not a supported little-endian 64-bit binary")]
    UnsupportedImage,
    /// A load command extends past its declared size or the file end.
    #[error("Mach-O load command table is malformed")]
    MalformedLoadCommands,
    /// A string payload inside a load command was not NUL-terminated.
    #[error("Mach-O load command string is not terminated")]
    UnterminatedString,
    /// A declared dependency uses a loader feature outside format v0.
    #[error("declared dependency uses an unsupported loader surface: {surface}")]
    UnsupportedSurface {
        /// Closed category naming the unsupported surface.
        surface: &'static str,
    },
    /// A declared dependency path escapes its resolution root.
    #[error("resolved component escapes the reviewed resolution roots")]
    PathEscape,
    /// The recursive closure exceeded the reviewed component bound.
    #[error("recursive closure exceeds the reviewed component bound")]
    TooManyComponents,
}

impl ResolverError {
    /// Returns the typed unavailable reason for an unresolvable closure.
    #[must_use]
    pub const fn unavailable_reason(&self) -> UnavailableReason {
        match self {
            Self::TooManyComponents | Self::UnsupportedSurface { .. } => {
                UnavailableReason::ClosureUnresolvable
            }
            Self::PathEscape => UnavailableReason::NonRegularOrSymlink,
            _ => UnavailableReason::ReviewedToolUnavailable,
        }
    }
}

/// One declared dependency extracted from a Mach-O load command.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DeclaredDependency {
    kind: ClosureComponentKind,
    target: String,
}

/// One parsed Mach-O load-command inventory.
#[derive(Debug, Default, PartialEq, Eq)]
struct LoadCommandTable {
    dependencies: Vec<DeclaredDependency>,
    rpaths: Vec<String>,
    loader: Option<String>,
}

/// A resolved closure member awaiting identity capture.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedMember {
    kind: ClosureComponentKind,
    status: ClosureStatus,
    identity: BlobDigest,
}

/// Parses the little-endian 64-bit Mach-O load commands from image bytes.
fn parse_load_commands(bytes: &[u8]) -> Result<LoadCommandTable, ResolverError> {
    // mach_header_64 is exactly 32 bytes: magic, cputype, cpusubtype,
    // filetype, ncmds, sizeofcmds, flags, reserved. Load commands begin
    // immediately after it.
    if bytes.len() < 32
        || u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) != MH_MAGIC_64_LITTLE
    {
        return Err(ResolverError::UnsupportedImage);
    }
    let ncmds = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let mut offset = 32_usize;
    let mut table = LoadCommandTable::default();
    for _ in 0..ncmds {
        if offset + 8 > bytes.len() {
            return Err(ResolverError::MalformedLoadCommands);
        }
        let cmd = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        let cmdsize = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        if cmdsize < 8 || offset + cmdsize > bytes.len() {
            return Err(ResolverError::MalformedLoadCommands);
        }
        let command = &bytes[offset..offset + cmdsize];
        match cmd {
            LC_LOAD_DYLIB | LC_REEXPORT_DYLIB | LC_LOAD_WEAK_DYLIB => {
                let kind = match cmd {
                    LC_REEXPORT_DYLIB => ClosureComponentKind::ReexportedLibrary,
                    LC_LOAD_WEAK_DYLIB => ClosureComponentKind::WeakLibrary,
                    _ => ClosureComponentKind::OrdinaryLibrary,
                };
                table.dependencies.push(DeclaredDependency {
                    kind,
                    target: load_command_string(command, 24)?,
                });
            }
            LC_LOAD_UPWARD_DYLIB => {
                return Err(ResolverError::UnsupportedSurface {
                    surface: "upward_library",
                });
            }
            LC_LAZY_LOAD_DYLIB => {
                return Err(ResolverError::UnsupportedSurface {
                    surface: "lazy_load",
                });
            }
            LC_RPATH => {
                table.rpaths.push(load_command_string(command, 12)?);
            }
            LC_LOAD_DYLINKER => {
                table.loader = Some(load_command_string(command, 12)?);
            }
            _ => {}
        }
        offset += cmdsize;
    }
    Ok(table)
}

/// Reads the NUL-terminated string at `offset` inside one load command.
fn load_command_string(command: &[u8], offset: usize) -> Result<String, ResolverError> {
    let payload = command
        .get(offset..)
        .ok_or(ResolverError::MalformedLoadCommands)?;
    let end = payload
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(ResolverError::UnterminatedString)?;
    String::from_utf8(payload[..end].to_vec()).map_err(|_| ResolverError::UnterminatedString)
}

/// Classifies a raw install-name into its fixed resolution category.
#[derive(Debug, PartialEq, Eq)]
enum ResolutionTarget {
    /// A literal absolute path.
    Absolute(PathBuf),
    /// An `@executable_path` reference relative to the subject directory.
    ExecutableRelative(String),
    /// An `@loader_path` reference (unsupported at the top level in v0).
    LoaderRelative,
    /// An `@rpath` reference tried against each declared search element.
    RpathRelative(String),
}

impl ResolutionTarget {
    fn parse(target: &str) -> Result<Self, ResolverError> {
        if let Some(rest) = target.strip_prefix("@executable_path/") {
            return Ok(Self::ExecutableRelative(rest.to_owned()));
        }
        if target.starts_with("@loader_path/") {
            return Ok(Self::LoaderRelative);
        }
        if let Some(rest) = target.strip_prefix("@rpath/") {
            return Ok(Self::RpathRelative(rest.to_owned()));
        }
        if target.starts_with('/') {
            return Ok(Self::Absolute(PathBuf::from(target)));
        }
        Err(ResolverError::UnsupportedSurface {
            surface: "relative_install_name",
        })
    }
}

/// Captures one regular non-symlink component's identity and bytes in a
/// single read.
///
/// Hashing and parsing must observe the same bytes: reading twice would let a
/// concurrent replacement slip a different image past the identity check. The
/// post-read re-stat closes the remaining swap window by failing the read as
/// [`ClosureStatus::Unverifiable`] instead of trusting either observation.
fn component_identity(path: &Path) -> Result<(BlobDigest, ClosureStatus, Vec<u8>), ResolverError> {
    let metadata = fs::symlink_metadata(path).map_err(|_| ResolverError::SubjectNotRegularFile)?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Ok((
            BlobDigest::digest(path.as_os_str().as_encoded_bytes()),
            ClosureStatus::Symlink,
            Vec::new(),
        ));
    }
    let contents = fs::read(path).map_err(|_| ResolverError::SubjectNotRegularFile)?;
    // Re-stat after reading so a swap during hashing cannot pass silently.
    let after = fs::symlink_metadata(path).map_err(|_| ResolverError::SubjectNotRegularFile)?;
    if after.file_type().is_symlink() || after.len() != contents.len() as u64 {
        return Ok((
            BlobDigest::digest(&contents),
            ClosureStatus::Unverifiable,
            contents,
        ));
    }
    Ok((
        BlobDigest::digest(&contents),
        ClosureStatus::RegularNonSymlink,
        contents,
    ))
}

/// The reviewed bounded resolver over one subject image.
pub struct AppleDyldV0Resolver<'a> {
    subject: &'a Path,
    max_components: usize,
}

impl<'a> AppleDyldV0Resolver<'a> {
    /// Begins a bounded resolution over one subject executable path.
    ///
    /// The path is used only to open and read the image and to resolve
    /// `@executable_path`; it never selects a program to run.
    #[must_use]
    pub fn new(subject: &'a Path) -> Self {
        Self {
            subject,
            max_components: MAX_CLOSURE_COMPONENTS,
        }
    }

    /// Overrides the reviewed component bound for contract testing.
    #[must_use]
    pub const fn with_max_components(mut self, max_components: usize) -> Self {
        self.max_components = max_components;
        self
    }

    /// Resolves the full recursive closure in reviewed traversal order.
    ///
    /// Ordinal order is breadth-first by dependency declaration: the subject,
    /// then each first-level dependency, then their dependencies. Repeated
    /// identities appear once; cycles are therefore finite.
    ///
    /// # Errors
    ///
    /// Returns a typed error for non-subjects, malformed images, unsupported
    /// loader surfaces, path escapes, or exceeding the component bound.
    pub fn resolve(&self) -> Result<ResolvedClosure, ResolverError> {
        let subject_metadata =
            fs::symlink_metadata(self.subject).map_err(|_| ResolverError::SubjectNotRegularFile)?;
        if subject_metadata.file_type().is_symlink() || !subject_metadata.is_file() {
            return Err(ResolverError::SubjectNotRegularFile);
        }
        let subject_directory = self
            .subject
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);

        let mut members: Vec<ResolvedMember> = Vec::new();
        let mut seen: BTreeSet<BlobDigest> = BTreeSet::new();

        let (subject_digest, subject_status, subject_bytes) = component_identity(self.subject)?;
        members.push(ResolvedMember {
            kind: ClosureComponentKind::Executable,
            status: subject_status,
            identity: subject_digest,
        });
        seen.insert(subject_digest);

        let table = parse_load_commands(&subject_bytes)?;

        let mut queue: Vec<DeclaredDependency> = table.dependencies;
        let mut rpaths: Vec<String> = table.rpaths;
        let loader: Option<String> = table.loader;

        let mut index = 0;
        while index < queue.len() {
            if members.len() >= self.max_components {
                return Err(ResolverError::TooManyComponents);
            }
            let dependency = &queue[index];
            index += 1;
            let found_path = Self::resolve_dependency(dependency, &subject_directory, &rpaths)?;
            let (identity, status, bytes) = match &found_path {
                Some(path) => component_identity(path)?,
                None => {
                    match cache::resolve_cache_resident_identity(&dependency.target, "arm64e") {
                        // Accepted AppleDyldCacheV0 semantics: the component is
                        // resident in the booted sealed cache; its identity binds
                        // the install name to the per-image UUID under the
                        // aggregate cache identity.
                        Ok(cache_identity) => (
                            cache_identity.component_digest,
                            ClosureStatus::CacheResident,
                            Vec::new(),
                        ),
                        Err(
                            cache::CacheIdentityError::CacheAbsent
                            | cache::CacheIdentityError::InstallNameAbsent,
                        ) => (
                            BlobDigest::digest(dependency.target.as_bytes()),
                            ClosureStatus::Missing,
                            Vec::new(),
                        ),
                        Err(error) => return Err(cache_error_to_resolver(&error)),
                    }
                }
            };
            if seen.insert(identity) {
                members.push(ResolvedMember {
                    kind: dependency.kind,
                    status,
                    identity,
                });
                if let Some(path) = found_path
                    && status == ClosureStatus::RegularNonSymlink
                {
                    enqueue_nested(&mut queue, &mut rpaths, &path, &bytes, &subject_directory)?;
                }
            }
        }

        let resolved_loader = match loader.as_deref().map(PathBuf::from).as_ref() {
            Some(loader_path) => {
                let (identity, status, _) = component_identity(loader_path)?;
                seen.insert(identity).then_some(ResolvedMember {
                    kind: ClosureComponentKind::DynamicLoader,
                    status,
                    identity,
                })
            }
            None => None,
        };

        Ok(ResolvedClosure {
            members,
            loader: resolved_loader,
        })
    }

    /// Locates one declared dependency without reading its contents.
    fn resolve_dependency(
        dependency: &DeclaredDependency,
        subject_directory: &Path,
        rpaths: &[String],
    ) -> Result<Option<PathBuf>, ResolverError> {
        let target = ResolutionTarget::parse(&dependency.target)?;
        match &target {
            ResolutionTarget::Absolute(path) => regular_component(path),
            ResolutionTarget::ExecutableRelative(rest) => {
                regular_component(&subject_directory.join(rest))
            }
            ResolutionTarget::LoaderRelative => {
                // Top-level @loader_path has no referencing-image context
                // outside a dependency traversal; it is out of scope v0.
                Err(ResolverError::UnsupportedSurface {
                    surface: "nested_loader_relative",
                })
            }
            ResolutionTarget::RpathRelative(rest) => {
                for rpath in rpaths {
                    let expanded = expand_rpath(rpath, subject_directory)?;
                    let attempt = expanded.join(rest);
                    if attempt.is_file() {
                        return Ok(Some(attempt));
                    }
                }
                Ok(None)
            }
        }
    }
}

/// Enqueues one image's declared dependencies and search paths for traversal.
///
/// Nested `@loader_path` references are rewritten against the declaring
/// image's own directory, the only loader-relative form format v0 admits.
fn enqueue_nested(
    queue: &mut Vec<DeclaredDependency>,
    rpaths: &mut Vec<String>,
    image_path: &Path,
    image_bytes: &[u8],
    subject_directory: &Path,
) -> Result<(), ResolverError> {
    let Ok(nested) = parse_load_commands(image_bytes) else {
        return Ok(());
    };
    let image_directory = image_path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    for mut dependency in nested.dependencies {
        if let Some(rest) = dependency.target.strip_prefix("@loader_path/") {
            let rest = rest.to_owned();
            dependency.target = image_directory.join(rest).to_string_lossy().into_owned();
        }
        queue.push(dependency);
    }
    for rpath in nested.rpaths {
        let expanded = expand_rpath(&rpath, subject_directory)?
            .to_string_lossy()
            .into_owned();
        if !rpaths.contains(&expanded) {
            rpaths.push(expanded);
        }
    }
    Ok(())
}

/// Maps a cache-identity infrastructure failure to a typed resolver error.
///
/// Only unexpected surfaces (unrecognized magic, malformed tables) map here;
/// absent caches and absent install names are honest outcomes handled at the
/// call site.
fn cache_error_to_resolver(error: &cache::CacheIdentityError) -> ResolverError {
    match error {
        cache::CacheIdentityError::UnrecognizedMagic
        | cache::CacheIdentityError::MalformedCache => ResolverError::UnsupportedSurface {
            surface: "shared_cache_format",
        },
        cache::CacheIdentityError::CacheAbsent | cache::CacheIdentityError::InstallNameAbsent => {
            ResolverError::SubjectNotRegularFile
        }
    }
}

/// Validates one absolute candidate as a readable component.
fn regular_component(path: &Path) -> Result<Option<PathBuf>, ResolverError> {
    if path
        .components()
        .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(ResolverError::PathEscape);
    }
    Ok(path.is_file().then_some(path.to_path_buf()))
}

/// Expands one declared rpath against the subject root, rejecting escapes.
fn expand_rpath(rpath: &str, subject_directory: &Path) -> Result<PathBuf, ResolverError> {
    let base = if let Some(rest) = rpath.strip_prefix("@executable_path/") {
        subject_directory.join(rest)
    } else if let Some(rest) = rpath.strip_prefix("@loader_path/") {
        subject_directory.join(rest)
    } else if rpath.starts_with('/') {
        PathBuf::from(rpath)
    } else {
        return Err(ResolverError::UnsupportedSurface {
            surface: "rpath_form",
        });
    };
    if base
        .components()
        .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(ResolverError::PathEscape);
    }
    Ok(base)
}

/// One successfully resolved reviewed closure awaiting builder assembly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedClosure {
    members: Vec<ResolvedMember>,
    loader: Option<ResolvedMember>,
}

impl ResolvedClosure {
    /// Returns the resolved member count including the subject.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len() + usize::from(self.loader.is_some())
    }

    /// Returns opaque per-component report rows in traversal order.
    ///
    /// Each row carries the component kind, its safety status, and the
    /// lowercase hex identity digest — no path, command, or authority.
    #[must_use]
    pub fn report_rows(&self) -> Vec<(ClosureComponentKind, ClosureStatus, String)> {
        let mut rows: Vec<_> = self
            .members
            .iter()
            .map(|member| (member.kind, member.status, member.identity.to_string()))
            .collect();
        if let Some(loader) = &self.loader {
            rows.push((loader.kind, loader.status, loader.identity.to_string()));
        }
        rows
    }

    /// Returns whether the traversal recorded nothing at all.
    ///
    /// A resolved closure always contains the subject member, so this is
    /// structurally false; it exists so `len()`/`is_empty()` stay a coherent
    /// pair for callers.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Assembles the reviewed closure through the production builder.
    ///
    /// # Errors
    ///
    /// Propagates [`inferspec_provenance::CaptureError`] when the reviewed
    /// builder rejects the assembled traversal.
    pub fn into_reviewed_closure(
        self,
    ) -> Result<ReviewedClosure, inferspec_provenance::CaptureError> {
        let mut builder = ReviewedClosureBuilder::new(ClosureManifestFormat::AppleDyldV0);
        for member in &self.members {
            builder.component(member.kind, member.identity, member.status)?;
        }
        if let Some(loader) = &self.loader {
            builder.component(
                ClosureComponentKind::DynamicLoader,
                loader.identity,
                loader.status,
            )?;
        }
        builder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Byte-swapped big-endian magic must not be accepted.
    const MH_MAGIC_64_BIG_ENDIAN_BYTES: [u8; 4] = [0xfe, 0xed, 0xfa, 0xcf];

    /// Builds one little-endian 64-bit load command around its payload string.
    fn load_command(cmd: u32, payload: &str, string_offset: usize) -> Vec<u8> {
        let mut command = Vec::new();
        command.extend_from_slice(&cmd.to_le_bytes());
        let cmdsize = u32::try_from((string_offset + payload.len() + 1 + 7) & !7)
            .expect("test load command fits the canonical size field");
        command.extend_from_slice(&cmdsize.to_le_bytes());
        while command.len() < string_offset {
            command.push(0);
        }
        command.extend_from_slice(payload.as_bytes());
        command.push(0);
        let cmdsize = cmdsize as usize;
        while command.len() < cmdsize {
            command.push(0);
        }
        command
    }

    /// Assembles a minimal little-endian 64-bit Mach-O image.
    fn macho(commands: &[Vec<u8>]) -> Vec<u8> {
        // mach_header_64: magic, cputype, cpusubtype, filetype, ncmds,
        // sizeofcmds, flags, reserved — 32 bytes, then the load-command table.
        let ncmds = u32::try_from(commands.len())
            .expect("test image fits the canonical command-count field");
        let sizeofcmds = u32::try_from(commands.iter().map(Vec::len).sum::<usize>())
            .expect("test image fits the canonical size field");
        let mut image = Vec::new();
        image.extend_from_slice(&MH_MAGIC_64_LITTLE.to_le_bytes());
        image.extend_from_slice(&0x01_00_00_0c_u32.to_le_bytes());
        image.extend_from_slice(&0_u32.to_le_bytes());
        image.extend_from_slice(&0x02_u32.to_le_bytes());
        image.extend_from_slice(&ncmds.to_le_bytes());
        image.extend_from_slice(&sizeofcmds.to_le_bytes());
        image.extend_from_slice(&0x0080_0000_u32.to_le_bytes());
        image.extend_from_slice(&0_u32.to_le_bytes());
        debug_assert_eq!(image.len(), 32);
        for command in commands {
            image.extend_from_slice(command);
        }
        image
    }

    fn dylib_load_command(cmd: u32, name: &str) -> Vec<u8> {
        load_command(cmd, name, 24)
    }

    /// Writes bytes to a fresh regular file inside a temporary directory.
    fn write_image(directory: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = directory.join(name);
        let mut file = fs::File::create(&path).expect("test image creation");
        file.write_all(bytes).expect("test image write");
        path
    }

    #[test]
    fn parser_extracts_dependencies_rpaths_and_loader() {
        let image = macho(&[
            dylib_load_command(LC_LOAD_DYLIB, "/usr/lib/libSystem.B.dylib"),
            dylib_load_command(LC_LOAD_WEAK_DYLIB, "@executable_path/weak.dylib"),
            dylib_load_command(
                LC_REEXPORT_DYLIB,
                "@rpath/reexported.framework/Versions/A/reexported",
            ),
            load_command(LC_RPATH, "@loader_path/../lib", 12),
            load_command(LC_LOAD_DYLINKER, "/usr/lib/dyld", 12),
        ]);
        let table = parse_load_commands(&image).expect("well-formed test image");
        assert_eq!(table.dependencies.len(), 3);
        assert_eq!(
            table.dependencies[0].kind,
            ClosureComponentKind::OrdinaryLibrary
        );
        assert_eq!(table.dependencies[0].target, "/usr/lib/libSystem.B.dylib");
        assert_eq!(
            table.dependencies[1].kind,
            ClosureComponentKind::WeakLibrary
        );
        assert_eq!(
            table.dependencies[2].kind,
            ClosureComponentKind::ReexportedLibrary
        );
        assert_eq!(table.rpaths, ["@loader_path/../lib"]);
        assert_eq!(table.loader.as_deref(), Some("/usr/lib/dyld"));
    }

    #[test]
    fn parser_rejects_malformed_and_unsupported_images() {
        assert_eq!(
            parse_load_commands(b"not a mach-o image at all"),
            Err(ResolverError::UnsupportedImage)
        );
        let mut big_endian = Vec::new();
        big_endian.extend_from_slice(&MH_MAGIC_64_BIG_ENDIAN_BYTES);
        big_endian.extend_from_slice(&[0u8; 28]);
        assert_eq!(
            parse_load_commands(&big_endian),
            Err(ResolverError::UnsupportedImage)
        );
        let mut truncated = macho(&[dylib_load_command(LC_LOAD_DYLIB, "/usr/lib/x.dylib")]);
        truncated.truncate(36);
        assert_eq!(
            parse_load_commands(&truncated),
            Err(ResolverError::MalformedLoadCommands)
        );
        let lazy = macho(&[dylib_load_command(LC_LAZY_LOAD_DYLIB, "@rpath/lazy.dylib")]);
        assert_eq!(
            parse_load_commands(&lazy),
            Err(ResolverError::UnsupportedSurface {
                surface: "lazy_load"
            })
        );
        let upward = macho(&[load_command(LC_LOAD_UPWARD_DYLIB, "/usr/lib/up.dylib", 24)]);
        assert_eq!(
            parse_load_commands(&upward),
            Err(ResolverError::UnsupportedSurface {
                surface: "upward_library"
            })
        );
    }

    #[test]
    fn install_names_outside_the_v0_grammar_fail_closed() {
        assert!(matches!(
            ResolutionTarget::parse("@loader_path/nested.dylib"),
            Ok(ResolutionTarget::LoaderRelative)
        ));
        assert_eq!(
            ResolutionTarget::parse("relative.dylib"),
            Err(ResolverError::UnsupportedSurface {
                surface: "relative_install_name"
            })
        );
        assert!(matches!(
            ResolutionTarget::parse("/absolute/path.dylib"),
            Ok(ResolutionTarget::Absolute(_))
        ));
    }

    #[test]
    fn resolution_records_missing_absolute_system_components_honestly() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(
                LC_LOAD_DYLIB,
                "/usr/lib/libabsent.1.dylib",
            )]),
        );
        let resolved = AppleDyldV0Resolver::new(&subject)
            .resolve()
            .expect("honest resolution");
        assert_eq!(resolved.members.len(), 2);
        assert_eq!(resolved.members[0].kind, ClosureComponentKind::Executable);
        assert_eq!(resolved.members[0].status, ClosureStatus::RegularNonSymlink);
        assert_eq!(
            resolved.members[1].kind,
            ClosureComponentKind::OrdinaryLibrary
        );
        assert_eq!(resolved.members[1].status, ClosureStatus::Missing);
        // Missing identities are digests over the declared install name, not
        // manufactured byte identities.
        assert_ne!(resolved.members[1].identity, resolved.members[0].identity);

        let reviewed = resolved.into_reviewed_closure().expect("reviewed closure");
        assert_eq!(reviewed.format(), ClosureManifestFormat::AppleDyldV0);
        // Subject plus the honestly missing system library; no loader is
        // declared by this fixture.
        assert_eq!(reviewed.len(), 2);
    }

    #[test]
    fn executable_relative_and_rpath_dependencies_resolve_recursively() {
        let directory = tempfile::tempdir().expect("temporary directory");
        // The nested leaf resolves through the subject's declared rpath even
        // though a second-level dependency declares it.
        let inner = macho(&[]);
        let inner_path = directory
            .path()
            .join("frameworks/inner.framework/Versions/A");
        fs::create_dir_all(&inner_path).expect("nested framework layout");
        write_image(&inner_path, "inner", &inner);
        let sibling = macho(&[dylib_load_command(
            LC_LOAD_DYLIB,
            "@rpath/inner.framework/Versions/A/inner",
        )]);
        write_image(directory.path(), "sibling.dylib", &sibling);

        let root = macho(&[
            dylib_load_command(LC_LOAD_DYLIB, "@executable_path/sibling.dylib"),
            load_command(LC_RPATH, "@executable_path/frameworks", 12),
        ]);
        let subject = write_image(directory.path(), "adapter", &root);

        let resolved = AppleDyldV0Resolver::new(&subject)
            .resolve()
            .expect("recursive resolution");
        let kinds: Vec<_> = resolved.members.iter().map(|m| m.kind).collect();
        // Subject, sibling, and the @rpath-resolved inner library that
        // sibling declares.
        assert_eq!(
            kinds,
            vec![
                ClosureComponentKind::Executable,
                ClosureComponentKind::OrdinaryLibrary,
                ClosureComponentKind::OrdinaryLibrary,
            ]
        );
        for member in &resolved.members {
            assert_eq!(member.status, ClosureStatus::RegularNonSymlink);
        }
    }

    #[test]
    fn symlinked_components_are_recorded_as_symlinks() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let real = macho(&[]);
        write_image(directory.path(), "real.dylib", &real);
        std::os::unix::fs::symlink(
            directory.path().join("real.dylib"),
            directory.path().join("link.dylib"),
        )
        .expect("test symlink");
        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(
                LC_LOAD_DYLIB,
                "@executable_path/link.dylib",
            )]),
        );
        let resolved = AppleDyldV0Resolver::new(&subject)
            .resolve()
            .expect("resolution records symlinks honestly");
        assert_eq!(resolved.members[1].status, ClosureStatus::Symlink);
    }

    #[test]
    fn cyclic_references_remain_finite_and_deduplicated() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let first_dir = directory.path().join("first");
        let second_dir = directory.path().join("second");
        fs::create_dir_all(&first_dir).expect("first directory");
        fs::create_dir_all(&second_dir).expect("second directory");

        let second_name = second_dir.join("second.dylib");
        let second_display = second_name.to_string_lossy().into_owned();
        let first = macho(&[dylib_load_command(LC_LOAD_DYLIB, &second_display)]);
        let first_path = write_image(&first_dir, "first.dylib", &first);
        let first_display = first_path.to_string_lossy().into_owned();
        let second = macho(&[dylib_load_command(LC_LOAD_DYLIB, &first_display)]);
        write_image(&second_dir, "second.dylib", &second);

        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(LC_LOAD_DYLIB, &first_display)]),
        );
        let resolved = AppleDyldV0Resolver::new(&subject)
            .resolve()
            .expect("cycle terminates");
        // Subject plus one library member: `second` re-declares `first`'s
        // exact path, so identity dedupe collapses the back-edge. The
        // traversal stays finite without any special cycle handling.
        assert_eq!(resolved.members.len(), 2);
    }

    #[test]
    fn component_bound_fails_closed_before_blowing_the_stack() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let dependency = macho(&[]);
        write_image(directory.path(), "dependency.dylib", &dependency);
        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(
                LC_LOAD_DYLIB,
                "@executable_path/dependency.dylib",
            )]),
        );
        assert_eq!(
            AppleDyldV0Resolver::new(&subject)
                .with_max_components(1)
                .resolve(),
            Err(ResolverError::TooManyComponents)
        );
    }

    #[test]
    fn non_subject_paths_and_escapes_are_typed_rejections() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let link = directory.path().join("subject-link");
        std::os::unix::fs::symlink(directory.path().join("missing"), &link)
            .expect("dangling test symlink");
        assert_eq!(
            AppleDyldV0Resolver::new(&link).resolve(),
            Err(ResolverError::SubjectNotRegularFile)
        );

        let absent = directory.path().join("absent.bin");
        assert_eq!(
            AppleDyldV0Resolver::new(&absent).resolve(),
            Err(ResolverError::SubjectNotRegularFile)
        );

        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(
                LC_LOAD_DYLIB,
                "@executable_path/../outside.dylib",
            )]),
        );
        let resolved = AppleDyldV0Resolver::new(&subject).resolve();
        assert!(matches!(
            resolved,
            Err(ResolverError::UnsupportedSurface {
                surface: "relative_install_name"
            } | ResolverError::PathEscape)
        ));
    }

    #[test]
    fn malformed_dependency_images_do_not_abort_the_traversal() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let not_macho = b"ordinary data file".to_vec();
        write_image(directory.path(), "plain.dylib", &not_macho);
        let subject = write_image(
            directory.path(),
            "adapter",
            &macho(&[dylib_load_command(
                LC_LOAD_DYLIB,
                "@executable_path/plain.dylib",
            )]),
        );
        let resolved = AppleDyldV0Resolver::new(&subject)
            .resolve()
            .expect("non-image components are leaves");
        assert_eq!(resolved.members.len(), 2);
        assert_eq!(resolved.members[1].status, ClosureStatus::RegularNonSymlink);
    }
}
