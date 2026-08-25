//! Deterministic, content-addressed canonical fixture bundles for `InferSpec`.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use inferspec_schema::canonical_json::{self, CanonicalJsonError, MAX_CANONICAL_JSON_BYTES};
use inferspec_schema::{
    BlobDigest, ExecutionProvenance, ExecutionProvenanceError, FixtureId, SPEC_VERSION,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical manifest filename.
pub const MANIFEST_CANONICAL_JSON: &str = "manifest.canonical.json";
/// Engine-neutral safetensors filename.
pub const MODEL_SAFETENSORS: &str = "model.safetensors";
/// Model configuration filename.
pub const CONFIG_JSON: &str = "config.json";
/// Tokenizer configuration filename.
pub const TOKENIZER_JSON: &str = "tokenizer.json";
/// Canonical scenario filename.
pub const SCENARIO_CANONICAL_JSON: &str = "scenario.canonical.json";
/// Source-of-truth weights filename.
pub const SOURCE_WEIGHTS_BIN: &str = "source-weights.bin";
/// Canonical provenance filename.
pub const PROVENANCE_CANONICAL_JSON: &str = "provenance.canonical.json";

const MANIFEST_SCHEMA: &str = "inferspec.fixture-manifest";
const IDENTITY_SCHEMA: &str = "inferspec.fixture-identity";
const BUNDLE_VERSION: u32 = SPEC_VERSION;
const COPY_BUFFER_BYTES: usize = 64 * 1024;

const DATA_FILES: [(&str, &str); 6] = [
    (CONFIG_JSON, "application/json"),
    (MODEL_SAFETENSORS, "application/x-safetensors"),
    (PROVENANCE_CANONICAL_JSON, "application/jcs+json"),
    (SCENARIO_CANONICAL_JSON, "application/jcs+json"),
    (SOURCE_WEIGHTS_BIN, "application/octet-stream"),
    (TOKENIZER_JSON, "application/json"),
];

/// Failure while validating, publishing, or opening a fixture bundle.
#[derive(Debug, Error)]
pub enum BundleError {
    /// A filesystem operation failed.
    #[error("filesystem operation failed: {0}")]
    Io(#[from] io::Error),
    /// Canonical JSON validation failed.
    #[error("invalid canonical JSON: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
    /// Execution provenance does not satisfy the strict v0 contract.
    #[error("invalid execution provenance: {0}")]
    ExecutionProvenance(#[from] ExecutionProvenanceError),
    /// A fixed bundle file is absent.
    #[error("missing bundle file: {0}")]
    MissingFile(String),
    /// The bundle contains an unlisted file.
    #[error("unexpected bundle file: {0}")]
    UnexpectedFile(String),
    /// A bundle path is not an ordinary file.
    #[error("bundle path is not a regular file: {0}")]
    NonRegularFile(String),
    /// Exact file length does not match the manifest.
    #[error("byte length does not match manifest for {path}")]
    LengthMismatch {
        /// Fixed bundle path.
        path: String,
    },
    /// Exact file digest does not match the manifest.
    #[error("BLAKE3 digest does not match manifest for {path}")]
    DigestMismatch {
        /// Fixed bundle path.
        path: String,
    },
    /// The claimed semantic identity does not match bundle contents.
    #[error("fixture identity does not match bundle contents")]
    FixtureIdMismatch,
    /// The manifest structure or fixed file inventory is invalid.
    #[error("invalid fixture manifest: {0}")]
    Manifest(String),
}

/// Paths and canonical control documents used to publish one fixture.
///
/// Large blobs are referenced by path and streamed into the bundle. This input
/// type is not trusted or executable; [`FixtureStore::publish`] validates it.
#[derive(Debug, Clone)]
pub struct FixtureSources {
    model_safetensors: PathBuf,
    config_json: PathBuf,
    tokenizer_json: PathBuf,
    scenario_canonical_json: Vec<u8>,
    source_weights: PathBuf,
    provenance_canonical_json: Vec<u8>,
}

impl FixtureSources {
    /// Creates a publication input from source paths and canonical documents.
    #[must_use]
    pub fn new(
        model_safetensors: impl Into<PathBuf>,
        config_json: impl Into<PathBuf>,
        tokenizer_json: impl Into<PathBuf>,
        scenario_canonical_json: Vec<u8>,
        source_weights: impl Into<PathBuf>,
        provenance_canonical_json: Vec<u8>,
    ) -> Self {
        Self {
            model_safetensors: model_safetensors.into(),
            config_json: config_json.into(),
            tokenizer_json: tokenizer_json.into(),
            scenario_canonical_json,
            source_weights: source_weights.into(),
            provenance_canonical_json,
        }
    }

    /// Creates a publication input with strict v0 execution provenance.
    ///
    /// The resulting bytes occupy the bundle's existing
    /// [`PROVENANCE_CANONICAL_JSON`] slot.  This does not create an execution
    /// authority, local attestation, or second bundle format.
    ///
    /// # Errors
    ///
    /// Returns an error if `provenance` cannot be represented as the strict
    /// canonical v0 contract.
    pub fn new_with_execution_provenance(
        model_safetensors: impl Into<PathBuf>,
        config_json: impl Into<PathBuf>,
        tokenizer_json: impl Into<PathBuf>,
        scenario_canonical_json: Vec<u8>,
        source_weights: impl Into<PathBuf>,
        provenance: &ExecutionProvenance,
    ) -> Result<Self, BundleError> {
        Ok(Self::new(
            model_safetensors,
            config_json,
            tokenizer_json,
            scenario_canonical_json,
            source_weights,
            provenance.canonical_json()?,
        ))
    }

    /// Returns the exact canonical scenario bytes.
    #[must_use]
    pub fn scenario_canonical_json(&self) -> &[u8] {
        &self.scenario_canonical_json
    }

    /// Returns the exact canonical provenance bytes.
    #[must_use]
    pub fn provenance_canonical_json(&self) -> &[u8] {
        &self.provenance_canonical_json
    }

    /// Replaces the untrusted scenario input before publication.
    pub fn set_scenario_canonical_json(&mut self, bytes: Vec<u8>) {
        self.scenario_canonical_json = bytes;
    }
}

/// Content-addressed local fixture store.
#[derive(Debug, Clone)]
pub struct FixtureStore {
    root: PathBuf,
}

impl FixtureStore {
    /// Opens or creates a local fixture store.
    ///
    /// # Errors
    ///
    /// Returns an error if the root cannot be created or is not a directory.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, BundleError> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        if !fs::symlink_metadata(&root)?.file_type().is_dir() {
            return Err(BundleError::NonRegularFile(
                root.to_string_lossy().into_owned(),
            ));
        }
        Ok(Self { root })
    }

    /// Opens a previously published fixture by its content identity.
    ///
    /// Resolves the sharded path `<root>/<id[:2]>/<id>` and re-verifies the
    /// bundle through [`FixtureBundle::open`]. A missing or corrupted fixture
    /// is reported as a [`BundleError`]; no fixture is ever synthesized.
    ///
    /// # Errors
    ///
    /// Returns an error if the fixture is absent or fails re-verification.
    pub fn open_by_id(&self, fixture_id: &FixtureId) -> Result<FixtureBundle, BundleError> {
        let encoded = fixture_id.to_string();
        let shard = self.root.join(&encoded[..2]);
        let destination = shard.join(&encoded);
        FixtureBundle::open(&destination)
    }

    /// Validates, writes, verifies, and atomically publishes a fixture.
    ///
    /// Existing content at the same identity is re-verified and reused. A
    /// destination is never overwritten.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input, I/O failure, or verification failure.
    pub fn publish(&self, sources: &FixtureSources) -> Result<FixtureHandle, BundleError> {
        validate_control_documents(sources)?;
        let staging = tempfile::Builder::new()
            .prefix(".fixture-staging-")
            .tempdir_in(&self.root)?;

        let mut entries = vec![
            copy_source_file(
                &sources.config_json,
                &staging.path().join(CONFIG_JSON),
                CONFIG_JSON,
                "application/json",
            )?,
            copy_source_file(
                &sources.model_safetensors,
                &staging.path().join(MODEL_SAFETENSORS),
                MODEL_SAFETENSORS,
                "application/x-safetensors",
            )?,
            write_bytes(
                &staging.path().join(PROVENANCE_CANONICAL_JSON),
                PROVENANCE_CANONICAL_JSON,
                "application/jcs+json",
                &sources.provenance_canonical_json,
            )?,
            write_bytes(
                &staging.path().join(SCENARIO_CANONICAL_JSON),
                SCENARIO_CANONICAL_JSON,
                "application/jcs+json",
                &sources.scenario_canonical_json,
            )?,
            copy_source_file(
                &sources.source_weights,
                &staging.path().join(SOURCE_WEIGHTS_BIN),
                SOURCE_WEIGHTS_BIN,
                "application/octet-stream",
            )?,
            copy_source_file(
                &sources.tokenizer_json,
                &staging.path().join(TOKENIZER_JSON),
                TOKENIZER_JSON,
                "application/json",
            )?,
        ];
        entries.sort_by(|left, right| left.path.cmp(&right.path));

        let fixture_id = compute_fixture_id(&entries)?;
        let manifest = Manifest {
            schema: MANIFEST_SCHEMA.to_owned(),
            version: BUNDLE_VERSION,
            fixture_id,
            files: entries,
        };
        let manifest_bytes = canonical_json::to_vec(&manifest)?;
        write_bytes(
            &staging.path().join(MANIFEST_CANONICAL_JSON),
            MANIFEST_CANONICAL_JSON,
            "application/jcs+json",
            &manifest_bytes,
        )?;
        sync_directory(staging.path())?;

        let staged_bundle = FixtureBundle::open(staging.path())?;
        if staged_bundle.id != fixture_id {
            return Err(BundleError::FixtureIdMismatch);
        }

        let encoded_id = fixture_id.to_string();
        let shard = self.root.join(&encoded_id[..2]);
        fs::create_dir_all(&shard)?;
        let destination = shard.join(&encoded_id);
        if destination.exists() {
            let existing = FixtureBundle::open(&destination)?;
            if existing.id != fixture_id {
                return Err(BundleError::FixtureIdMismatch);
            }
            return Ok(FixtureHandle::new(fixture_id, destination));
        }

        let staging_path = staging.keep();
        match fs::rename(&staging_path, &destination) {
            Ok(()) => {
                sync_directory(&shard)?;
                Ok(FixtureHandle::new(fixture_id, destination))
            }
            Err(_error) if destination.exists() => {
                let _ = fs::remove_dir_all(&staging_path);
                let existing = FixtureBundle::open(&destination)?;
                if existing.id != fixture_id {
                    return Err(BundleError::FixtureIdMismatch);
                }
                Ok(FixtureHandle::new(fixture_id, destination))
            }
            Err(error) => {
                let _ = fs::remove_dir_all(&staging_path);
                Err(BundleError::Io(error))
            }
        }
    }
}

/// Immutable handle returned after successful publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureHandle {
    id: FixtureId,
    path: PathBuf,
}

impl FixtureHandle {
    fn new(id: FixtureId, path: PathBuf) -> Self {
        Self { id, path }
    }

    /// Returns the verified semantic fixture identity.
    #[must_use]
    pub const fn id(&self) -> FixtureId {
        self.id
    }

    /// Returns the immutable bundle directory.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// A fully verified canonical fixture bundle.
#[derive(Debug, Clone)]
pub struct FixtureBundle {
    id: FixtureId,
    path: PathBuf,
}

impl FixtureBundle {
    /// Opens and verifies every byte and fixed-path invariant in a bundle.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed manifests, noncanonical metadata, missing
    /// or extra paths, symlinks, length mismatches, or digest mismatches.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, BundleError> {
        let path = path.into();
        let root_metadata = fs::symlink_metadata(&path)?;
        if !root_metadata.file_type().is_dir() || root_metadata.file_type().is_symlink() {
            return Err(BundleError::NonRegularFile(
                path.to_string_lossy().into_owned(),
            ));
        }
        verify_inventory(&path)?;

        let manifest_path = path.join(MANIFEST_CANONICAL_JSON);
        let manifest_bytes = read_control_document(&manifest_path)?;
        canonical_json::verify(&manifest_bytes)?;
        let manifest: Manifest = canonical_json::from_slice(&manifest_bytes)?;
        validate_manifest_header(&manifest)?;

        let actual_entries = inspect_data_files(&path)?;
        if manifest.files.len() != actual_entries.len() {
            return Err(BundleError::Manifest(
                "manifest file inventory length is invalid".to_owned(),
            ));
        }
        for (expected, actual) in manifest.files.iter().zip(&actual_entries) {
            if expected.path != actual.path || expected.media_type != actual.media_type {
                return Err(BundleError::Manifest(format!(
                    "unexpected manifest entry {}",
                    expected.path
                )));
            }
            if expected.byte_length != actual.byte_length {
                return Err(BundleError::LengthMismatch {
                    path: expected.path.clone(),
                });
            }
            if expected.digest != actual.digest {
                return Err(BundleError::DigestMismatch {
                    path: expected.path.clone(),
                });
            }
        }

        validate_json_files(&path)?;
        let actual_id = compute_fixture_id(&actual_entries)?;
        if actual_id != manifest.fixture_id {
            return Err(BundleError::FixtureIdMismatch);
        }
        Ok(Self {
            id: actual_id,
            path,
        })
    }

    /// Returns the verified fixture identity.
    #[must_use]
    pub const fn id(&self) -> FixtureId {
        self.id
    }

    /// Returns the verified bundle directory.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Reads the existing provenance slot after re-verifying its bundle.
    ///
    /// Legacy fixtures remain structurally valid, but callers that need the
    /// W1.1b contract must use [`Self::execution_provenance`] and receive a
    /// typed error when a legacy document is not strict v0 provenance.
    ///
    /// # Errors
    ///
    /// Returns an error if the bundle has changed, its provenance document is
    /// unreadable, or its control-plane size limit is exceeded.
    pub fn provenance_canonical_json(&self) -> Result<Vec<u8>, BundleError> {
        let verified = Self::open(&self.path)?;
        read_control_document(&verified.path.join(PROVENANCE_CANONICAL_JSON))
    }

    /// Parses strict v0 execution requirements from the existing provenance
    /// slot after re-verifying its bundle.
    ///
    /// This access method is intentionally data-only: a successful parse does
    /// not select an adapter, authorize a program, establish a local binary or
    /// loader closure, or make an execution verdict.
    ///
    /// # Errors
    ///
    /// Returns an error if the bundle changed or if its provenance is absent,
    /// noncanonical, legacy, malformed, or outside the closed v0 contract.
    pub fn execution_provenance(&self) -> Result<ExecutionProvenance, BundleError> {
        let bytes = self.provenance_canonical_json()?;
        ExecutionProvenance::from_canonical_json(&bytes).map_err(BundleError::from)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEntry {
    path: String,
    byte_length: String,
    digest: BlobDigest,
    media_type: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    version: u32,
    fixture_id: FixtureId,
    files: Vec<FileEntry>,
}

#[derive(Serialize)]
struct IdentityDescriptor<'a> {
    schema: &'static str,
    version: u32,
    files: &'a [FileEntry],
}

fn validate_control_documents(sources: &FixtureSources) -> Result<(), BundleError> {
    canonical_json::verify(&sources.scenario_canonical_json)?;
    canonical_json::verify(&sources.provenance_canonical_json)?;
    validate_ordinary_json(&sources.config_json)?;
    validate_ordinary_json(&sources.tokenizer_json)?;
    Ok(())
}

fn validate_ordinary_json(path: &Path) -> Result<(), BundleError> {
    let bytes = read_control_document(path)?;
    let _: serde_json::Value = canonical_json::from_slice(&bytes)?;
    Ok(())
}

fn validate_json_files(path: &Path) -> Result<(), BundleError> {
    canonical_json::verify(&read_control_document(&path.join(SCENARIO_CANONICAL_JSON))?)?;
    canonical_json::verify(&read_control_document(
        &path.join(PROVENANCE_CANONICAL_JSON),
    )?)?;
    validate_ordinary_json(&path.join(CONFIG_JSON))?;
    validate_ordinary_json(&path.join(TOKENIZER_JSON))
}

fn read_control_document(path: &Path) -> Result<Vec<u8>, BundleError> {
    let file = File::open(path)?;
    let limit =
        u64::try_from(MAX_CANONICAL_JSON_BYTES).map_err(|_| CanonicalJsonError::InputTooLarge)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_CANONICAL_JSON_BYTES {
        return Err(CanonicalJsonError::InputTooLarge.into());
    }
    Ok(bytes)
}

fn validate_manifest_header(manifest: &Manifest) -> Result<(), BundleError> {
    if manifest.schema != MANIFEST_SCHEMA || manifest.version != BUNDLE_VERSION {
        return Err(BundleError::Manifest(
            "unsupported manifest schema or version".to_owned(),
        ));
    }
    Ok(())
}

fn verify_inventory(path: &Path) -> Result<(), BundleError> {
    let mut expected: BTreeSet<&str> = DATA_FILES.iter().map(|(name, _)| *name).collect();
    expected.insert(MANIFEST_CANONICAL_JSON);
    let mut actual = BTreeSet::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|name| BundleError::UnexpectedFile(name.to_string_lossy().into_owned()))?;
        let metadata = fs::symlink_metadata(entry.path())?;
        if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
            return Err(BundleError::NonRegularFile(name));
        }
        if !expected.contains(name.as_str()) {
            return Err(BundleError::UnexpectedFile(name));
        }
        actual.insert(name);
    }
    for name in expected {
        if !actual.contains(name) {
            return Err(BundleError::MissingFile(name.to_owned()));
        }
    }
    Ok(())
}

fn inspect_data_files(path: &Path) -> Result<Vec<FileEntry>, BundleError> {
    DATA_FILES
        .iter()
        .map(|(name, media_type)| inspect_file(&path.join(name), name, media_type))
        .collect()
}

fn inspect_file(path: &Path, name: &str, media_type: &str) -> Result<FileEntry, BundleError> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() || metadata.file_type().is_symlink() {
        return Err(BundleError::NonRegularFile(name.to_owned()));
    }
    let (byte_length, digest) = digest_reader(BufReader::new(File::open(path)?))?;
    Ok(FileEntry {
        path: name.to_owned(),
        byte_length: byte_length.to_string(),
        digest,
        media_type: media_type.to_owned(),
    })
}

fn copy_source_file(
    source: &Path,
    destination: &Path,
    name: &str,
    media_type: &str,
) -> Result<FileEntry, BundleError> {
    let source_file = File::open(source)?;
    if !source_file.metadata()?.is_file() {
        return Err(BundleError::NonRegularFile(
            source.to_string_lossy().into_owned(),
        ));
    }
    let mut destination_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let (byte_length, digest) = copy_and_digest(
        BufReader::new(source_file),
        BufWriter::new(&mut destination_file),
    )?;
    destination_file.sync_all()?;
    Ok(FileEntry {
        path: name.to_owned(),
        byte_length: byte_length.to_string(),
        digest,
        media_type: media_type.to_owned(),
    })
}

fn write_bytes(
    destination: &Path,
    name: &str,
    media_type: &str,
    bytes: &[u8],
) -> Result<FileEntry, BundleError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(FileEntry {
        path: name.to_owned(),
        byte_length: bytes.len().to_string(),
        digest: BlobDigest::digest(bytes),
        media_type: media_type.to_owned(),
    })
}

fn copy_and_digest<R: Read, W: Write>(
    mut reader: R,
    mut writer: W,
) -> Result<(u64, BlobDigest), BundleError> {
    let mut hasher = blake3::Hasher::new();
    let mut byte_length = 0_u64;
    let mut buffer = vec![0_u8; COPY_BUFFER_BYTES];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        writer.write_all(&buffer[..read])?;
        hasher.update(&buffer[..read]);
        let read = u64::try_from(read)
            .map_err(|_| BundleError::Manifest("file length overflow".to_owned()))?;
        byte_length = byte_length
            .checked_add(read)
            .ok_or_else(|| BundleError::Manifest("file length overflow".to_owned()))?;
    }
    writer.flush()?;
    let digest =
        hasher.finalize().to_hex().as_str().parse().map_err(|_| {
            BundleError::Manifest("BLAKE3 produced a noncanonical digest".to_owned())
        })?;
    Ok((byte_length, digest))
}

fn digest_reader<R: Read>(reader: R) -> Result<(u64, BlobDigest), BundleError> {
    copy_and_digest(reader, io::sink())
}

fn compute_fixture_id(entries: &[FileEntry]) -> Result<FixtureId, BundleError> {
    let descriptor = IdentityDescriptor {
        schema: IDENTITY_SCHEMA,
        version: BUNDLE_VERSION,
        files: entries,
    };
    let bytes = canonical_json::to_vec(&descriptor)?;
    FixtureId::from_canonical_bytes(&bytes).map_err(BundleError::from)
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> Result<(), BundleError> {
    File::open(path)?.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> Result<(), BundleError> {
    Ok(())
}
