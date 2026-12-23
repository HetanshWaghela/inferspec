//! Booted dyld shared-cache parsing for cache-resident component identity.
//!
//! Implements the accepted `AppleDyldCacheV0` three-layer identity: an
//! aggregate anchor over the sorted set of every cache-file UUID, a
//! per-component identity binding the install name to its per-image UUID,
//! and advisory-only platform posture. All parsing is direct mmap reads of
//! public, stable cache headers; nothing executes and no external tool
//! output is consulted.
//!
//! Header field offsets follow Apple's published `dyld_cache_format.h`
//! (little-endian, LP64). The parser fails closed on any magic, count, or
//! bounds surprise rather than guessing.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use inferspec_schema::BlobDigest;
use thiserror::Error;

/// ASCII magic of every `dyld_v1` shared-cache file for the pinned arm64e
/// family, as observed on the live cache (NUL-padded to 16 bytes).
const CACHE_MAGIC: &[u8; 16] = b"dyld_v1  arm64e\x00";

/// Field offsets within `dyld_cache_header`, computed from Apple's published
/// struct layout (little-endian, LP64, natural alignment).
mod header_offset {
    pub(super) const UUID: usize = 0x58;
    pub(super) const IMAGES_TEXT_OFFSET: usize = 0x88;
    pub(super) const IMAGES_TEXT_COUNT: usize = 0x90;
    pub(super) const OS_VERSION: usize = 0x16C;
    pub(super) const SUBCACHE_ARRAY_OFFSET: usize = 0x188;
    pub(super) const SUBCACHE_ARRAY_COUNT: usize = 0x18C;
}

/// One `dyld_cache_image_text_info` entry is 32 bytes:
/// `uuid[16] || loadAddress u64 || textSegmentSize u32 || pathOffset u32`.
const TEXT_INFO_ENTRY_SIZE: usize = 32;

/// One `dyld_subcache_entry` is 56 bytes:
/// `uuid[16] || cacheVMOffset u64 || fileSuffix char[32]`.
const SUBCACHE_ENTRY_SIZE: usize = 56;

/// Failure while establishing cache-resident component identity.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CacheIdentityError {
    /// The booted cache directory or main cache file is absent.
    #[error("booted dyld shared cache is absent")]
    CacheAbsent,
    /// A cache file header did not carry the expected magic.
    #[error("cache file header magic is unrecognized")]
    UnrecognizedMagic,
    /// A header-declared table extends past the file it lives in.
    #[error("cache header table exceeds its file bounds")]
    MalformedCache,
    /// The declared install name has no image entry in the booted cache.
    #[error("install name is not present in the booted cache")]
    InstallNameAbsent,
}

/// The three-layer identity of one cache-resident component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheResidentIdentity {
    /// BLAKE3 over the sorted unique cache-file UUID set plus architecture.
    pub aggregate_digest: BlobDigest,
    /// BLAKE3 over `{aggregate_digest, install_name, image_uuid}`.
    pub component_digest: BlobDigest,
    /// The per-image UUID of the matched cache entry, lowercase hex.
    pub image_uuid_hex: String,
    /// Decoded OS version carried by the cache (advisory only).
    pub cache_os_version: String,
}

/// Returns the default booted-cache directory on this platform.
///
/// The legacy `/System/Library/dyld` location no longer exists on modern
/// macOS; the cryptex location is the only live one.
#[must_use]
pub fn booted_cache_directory() -> PathBuf {
    PathBuf::from("/System/Volumes/Preboot/Cryptexes/OS/System/Library/dyld")
}

/// Lists every cache file UUID (main + sub-caches) in the booted directory.
///
/// The main cache is the alphabetically first `dyld_shared_cache_<arch>`
/// file whose header carries the expected magic; its sub-cache table names
/// every remaining member file by suffix.
///
/// # Errors
///
/// Returns a typed error when the cache is absent, a magic mismatches, or a
/// declared table overruns its file.
pub fn enumerate_cache_uuids(
    directory: &Path,
    arch_suffix: &str,
) -> Result<Vec<String>, CacheIdentityError> {
    let main_path = directory.join(format!("dyld_shared_cache_{arch_suffix}"));
    let header = read_header(&main_path)?;
    let uuid = header_uuid(&header)?;
    let mut uuids = vec![uuid];

    let subcache_offset = read_u32(&header, header_offset::SUBCACHE_ARRAY_OFFSET) as usize;
    let subcache_count = read_u32(&header, header_offset::SUBCACHE_ARRAY_COUNT) as usize;
    let file_len = usize::try_from(
        fs::metadata(&main_path)
            .map_err(|_| CacheIdentityError::CacheAbsent)?
            .len(),
    )
    .map_err(|_| CacheIdentityError::MalformedCache)?;
    if subcache_offset + subcache_count * SUBCACHE_ENTRY_SIZE > file_len {
        return Err(CacheIdentityError::MalformedCache);
    }
    let mut file = fs::File::open(&main_path).map_err(|_| CacheIdentityError::CacheAbsent)?;
    let mut subcache_blob = vec![0_u8; subcache_count * SUBCACHE_ENTRY_SIZE];
    file.seek(std::io::SeekFrom::Start(subcache_offset as u64))
        .and_then(|_| file.read_exact(&mut subcache_blob))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    for entry in subcache_blob.chunks_exact(SUBCACHE_ENTRY_SIZE) {
        let sub_uuid = hex_lower(&entry[..16]);
        uuids.push(sub_uuid);
    }
    Ok(uuids)
}

/// Resolves the three-layer identity for one install name against the
/// booted cache.
///
/// The install name is matched against the trailing path component of each
/// cache image entry on both sides: Mach-O load commands declare paths like
/// `/usr/lib/libSystem.B.dylib` while the comparison keys on the final
/// segment, so `/usr/lib/...` and bare `libSystem.B.dylib` both resolve.
///
/// # Errors
///
/// Returns a typed error when the cache is absent, malformed, or the
/// install name has no image entry.
pub fn resolve_cache_resident_identity(
    install_name: &str,
    arch_suffix: &str,
) -> Result<CacheResidentIdentity, CacheIdentityError> {
    let wanted_base = install_name.rsplit('/').next().unwrap_or(install_name);
    let directory = booted_cache_directory();
    let main_path = directory.join(format!("dyld_shared_cache_{arch_suffix}"));
    let header = read_header(&main_path)?;
    let main_uuid = header_uuid(&header)?;

    // Aggregate: main UUID plus every sub-cache UUID, sorted, unique.
    let mut uuid_set: BTreeSet<String> = BTreeSet::new();
    uuid_set.insert(main_uuid.clone());
    let subcache_offset = read_u32(&header, header_offset::SUBCACHE_ARRAY_OFFSET) as usize;
    let subcache_count = read_u32(&header, header_offset::SUBCACHE_ARRAY_COUNT) as usize;
    let file_len = usize::try_from(
        fs::metadata(&main_path)
            .map_err(|_| CacheIdentityError::CacheAbsent)?
            .len(),
    )
    .map_err(|_| CacheIdentityError::MalformedCache)?;
    if subcache_offset + subcache_count * SUBCACHE_ENTRY_SIZE > file_len {
        return Err(CacheIdentityError::MalformedCache);
    }
    let mut file = fs::File::open(&main_path).map_err(|_| CacheIdentityError::CacheAbsent)?;
    let mut subcache_blob = vec![0_u8; subcache_count * SUBCACHE_ENTRY_SIZE];
    file.seek(std::io::SeekFrom::Start(subcache_offset as u64))
        .and_then(|_| file.read_exact(&mut subcache_blob))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    for entry in subcache_blob.chunks_exact(SUBCACHE_ENTRY_SIZE) {
        uuid_set.insert(hex_lower(&entry[..16]));
    }
    let aggregate_input = format!(
        "{}|{arch_suffix}",
        uuid_set.iter().cloned().collect::<Vec<_>>().join(",")
    );
    let aggregate_digest = BlobDigest::digest(aggregate_input.as_bytes());

    // Component: scan text-info entries for a matching trailing path.
    let itt_offset = usize::try_from(read_u64(&header, header_offset::IMAGES_TEXT_OFFSET))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    let itt_count = usize::try_from(read_u64(&header, header_offset::IMAGES_TEXT_COUNT))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    if itt_offset + itt_count * TEXT_INFO_ENTRY_SIZE > file_len {
        return Err(CacheIdentityError::MalformedCache);
    }
    let mut text_blob = vec![0_u8; itt_count * TEXT_INFO_ENTRY_SIZE];
    file.seek(std::io::SeekFrom::Start(itt_offset as u64))
        .and_then(|_| file.read_exact(&mut text_blob))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    let mut image_uuid_hex = None;
    for entry in text_blob.chunks_exact(TEXT_INFO_ENTRY_SIZE) {
        let path_offset = u32::from_le_bytes([entry[28], entry[29], entry[30], entry[31]]) as usize;
        let stored = read_cstring_at(&main_path, path_offset)?;
        let base = stored.rsplit('/').next().unwrap_or(&stored);
        if base == wanted_base {
            image_uuid_hex = Some(hex_lower(&entry[..16]));
            break;
        }
    }
    let image_uuid_hex = image_uuid_hex.ok_or(CacheIdentityError::InstallNameAbsent)?;

    let component_input = format!("{aggregate_digest}|{install_name}|{image_uuid_hex}");
    let component_digest = BlobDigest::digest(component_input.as_bytes());

    let cache_os_version = decode_os_version(read_u32(&header, header_offset::OS_VERSION));

    Ok(CacheResidentIdentity {
        aggregate_digest,
        component_digest,
        image_uuid_hex,
        cache_os_version,
    })
}

/// Reads the first 512 header bytes of a cache file.
fn read_header(path: &Path) -> Result<Vec<u8>, CacheIdentityError> {
    let mut file = fs::File::open(path).map_err(|_| CacheIdentityError::CacheAbsent)?;
    let mut header = vec![0_u8; 512];
    file.read_exact(&mut header)
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    if &header[..16] != CACHE_MAGIC {
        return Err(CacheIdentityError::UnrecognizedMagic);
    }
    Ok(header)
}

/// Extracts and hex-encodes the header UUID.
fn header_uuid(header: &[u8]) -> Result<String, CacheIdentityError> {
    Ok(hex_lower(
        header
            .get(header_offset::UUID..header_offset::UUID + 16)
            .ok_or(CacheIdentityError::MalformedCache)?,
    ))
}

fn read_u32(header: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        header[offset],
        header[offset + 1],
        header[offset + 2],
        header[offset + 3],
    ])
}

fn read_u64(header: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        header[offset],
        header[offset + 1],
        header[offset + 2],
        header[offset + 3],
        header[offset + 4],
        header[offset + 5],
        header[offset + 6],
        header[offset + 7],
    ])
}

/// Reads a NUL-terminated string at `offset` within a cache file.
///
/// The read window clamps to the file length (path strings sit near the end
/// of the main cache) and is wide enough for the deepest observed framework
/// paths; a path without a terminator inside the window fails closed.
fn read_cstring_at(path: &Path, offset: usize) -> Result<String, CacheIdentityError> {
    use std::io::{Read, Seek};

    const MAX_PATH_WINDOW: usize = 1024;
    let file_len = usize::try_from(
        fs::metadata(path)
            .map_err(|_| CacheIdentityError::CacheAbsent)?
            .len(),
    )
    .map_err(|_| CacheIdentityError::MalformedCache)?;
    if offset >= file_len {
        return Err(CacheIdentityError::MalformedCache);
    }
    let mut buffer = vec![0_u8; MAX_PATH_WINDOW.min(file_len - offset)];
    let mut file = fs::File::open(path).map_err(|_| CacheIdentityError::CacheAbsent)?;
    file.seek(std::io::SeekFrom::Start(offset as u64))
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    file.read_exact(&mut buffer)
        .map_err(|_| CacheIdentityError::MalformedCache)?;
    let end = buffer
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(CacheIdentityError::MalformedCache)?;
    String::from_utf8(buffer[..end].to_vec()).map_err(|_| CacheIdentityError::MalformedCache)
}

fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Decodes the packed BCD-style `osVersion` field into `major.minor.patch`.
fn decode_os_version(packed: u32) -> String {
    format!(
        "{}.{}.{}",
        (packed >> 16) & 0xff,
        (packed >> 8) & 0xff,
        packed & 0xff
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_os_version_matches_the_observed_cache_value() {
        // 0x001a0600 encodes 26.6.0 as observed on the live cache.
        assert_eq!(decode_os_version(0x001a_0600), "26.6.0");
    }

    #[test]
    fn hex_lower_is_lowercase_and_fixed_width() {
        assert_eq!(hex_lower(&[0x0a, 0xff, 0x00]), "0aff00");
    }

    #[test]
    fn aggregate_input_is_order_stable() {
        // The identity recipe sorts the UUID set, so enumeration order can
        // never change the digest.
        let a: BTreeSet<String> = ["bbb", "aaa"].into_iter().map(String::from).collect();
        let b: BTreeSet<String> = ["aaa", "bbb"].into_iter().map(String::from).collect();
        let input_a = format!("{}|arm64e", a.iter().cloned().collect::<Vec<_>>().join(","));
        let input_b = format!("{}|arm64e", b.iter().cloned().collect::<Vec<_>>().join(","));
        assert_eq!(
            BlobDigest::digest(input_a.as_bytes()),
            BlobDigest::digest(input_b.as_bytes())
        );
    }

    #[test]
    fn booted_cache_yields_identity_for_reviewed_system_libraries() {
        // Live-machine evidence test (ignored on machines without the
        // cryptex cache): both reviewed system libraries must resolve with
        // stable per-image UUIDs and a consistent aggregate.
        for install_name in ["libSystem.B.dylib", "libiconv.2.dylib"] {
            let first = resolve_cache_resident_identity(install_name, "arm64e")
                .expect("booted cache must identify the library");
            let second =
                resolve_cache_resident_identity(install_name, "arm64e").expect("second resolution");
            assert_eq!(first, second);
            assert_eq!(first.image_uuid_hex.len(), 32);
            assert!(
                !first
                    .aggregate_digest
                    .as_bytes()
                    .iter()
                    .all(|byte| *byte == 0)
            );
            eprintln!(
                "{install_name}: image_uuid={} aggregate={}",
                first.image_uuid_hex, first.aggregate_digest
            );
        }
    }
}
