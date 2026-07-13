use std::fmt;

use inferspec_schema::BlobDigest;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// A canonical numeric blob element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    /// IEEE 754 binary32 elements, encoded little-endian.
    F32,
    /// IEEE 754 binary64 elements, encoded little-endian.
    F64,
    /// Unsigned 32-bit integers, encoded little-endian.
    U32,
}

impl DType {
    const fn byte_width(self) -> u64 {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::F64 => 8,
        }
    }
}

/// Canonical logical layout of a blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// Canonical C-order row-major logical layout.
    RowMajor,
}

/// Storage mechanism for a referenced immutable blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageKind {
    /// A regular file under the runner-owned per-run area.
    File,
}

/// A portable relative path failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PathError {
    /// The path is empty or not portable relative syntax.
    #[error("path must be a nonempty normalized portable relative path")]
    Invalid,
}

/// A normalized slash-separated path that cannot escape its assigned root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct PortablePath(String);

impl PortablePath {
    /// Validates a portable relative path.
    ///
    /// # Errors
    ///
    /// Rejects empty paths, absolute or drive paths, backslashes, NUL, empty
    /// segments, and `.` or `..` segments.
    pub fn new(path: impl Into<String>) -> Result<Self, PathError> {
        let path = path.into();
        let valid = !path.is_empty()
            && !path.starts_with('/')
            && !path.contains(['\\', '\0', ':'])
            && path
                .split('/')
                .all(|component| !component.is_empty() && component != "." && component != "..");
        valid.then_some(Self(path)).ok_or(PathError::Invalid)
    }

    /// Returns the normalized slash-separated representation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PortablePath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for PortablePath {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

/// A blob metadata or shape failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BlobError {
    /// Shape multiplication overflowed the fixed-width protocol extent.
    #[error("blob shape overflows the fixed-width protocol extent")]
    ShapeOverflow,
    /// The byte length does not equal shape elements times dtype width.
    #[error("blob byte length is inconsistent with dtype and shape")]
    LengthMismatch,
}

/// Immutable content-addressed numeric data-plane reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlobRef {
    digest: BlobDigest,
    byte_length: u64,
    dtype: DType,
    shape: Vec<u32>,
    layout: Layout,
    storage_kind: StorageKind,
    path: PortablePath,
}

impl BlobRef {
    /// Constructs a structurally consistent blob reference.
    ///
    /// # Errors
    ///
    /// Returns an error if shape arithmetic overflows or `byte_length` does not
    /// exactly match the declared dtype and shape.
    pub fn new(
        digest: BlobDigest,
        byte_length: u64,
        dtype: DType,
        shape: Vec<u32>,
        layout: Layout,
        storage_kind: StorageKind,
        path: PortablePath,
    ) -> Result<Self, BlobError> {
        let elements = shape.iter().try_fold(1_u64, |count, &dimension| {
            let dimension = u64::from(dimension);
            count.checked_mul(dimension).ok_or(BlobError::ShapeOverflow)
        })?;
        let expected = elements
            .checked_mul(dtype.byte_width())
            .ok_or(BlobError::ShapeOverflow)?;
        if expected != byte_length {
            return Err(BlobError::LengthMismatch);
        }
        Ok(Self {
            digest,
            byte_length,
            dtype,
            shape,
            layout,
            storage_kind,
            path,
        })
    }

    /// Returns the exact-byte BLAKE3 digest.
    #[must_use]
    pub const fn digest(&self) -> BlobDigest {
        self.digest
    }

    /// Returns the parsed exact byte length.
    #[must_use]
    pub const fn byte_length(&self) -> u64 {
        self.byte_length
    }

    /// Returns the canonical element type.
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the canonical logical shape.
    #[must_use]
    pub fn shape(&self) -> &[u32] {
        &self.shape
    }

    /// Returns the canonical layout.
    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// Returns the storage mechanism.
    #[must_use]
    pub const fn storage_kind(&self) -> StorageKind {
        self.storage_kind
    }

    /// Returns the runner-root-relative path.
    #[must_use]
    pub const fn path(&self) -> &PortablePath {
        &self.path
    }
}

impl Serialize for BlobRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct Wire<'a> {
            digest: BlobDigest,
            byte_length: String,
            dtype: DType,
            shape: &'a [u32],
            layout: Layout,
            storage_kind: StorageKind,
            path: &'a PortablePath,
        }

        Wire {
            digest: self.digest,
            byte_length: self.byte_length.to_string(),
            dtype: self.dtype,
            shape: &self.shape,
            layout: self.layout,
            storage_kind: self.storage_kind,
            path: &self.path,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for BlobRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            digest: BlobDigest,
            byte_length: String,
            dtype: DType,
            shape: Vec<u32>,
            layout: Layout,
            storage_kind: StorageKind,
            path: PortablePath,
        }

        let wire = Wire::deserialize(deserializer)?;
        if wire.byte_length.is_empty()
            || (wire.byte_length.len() > 1 && wire.byte_length.starts_with('0'))
            || !wire.byte_length.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(serde::de::Error::custom(
                "invalid canonical decimal byte length",
            ));
        }
        let byte_length = wire
            .byte_length
            .parse::<u64>()
            .map_err(serde::de::Error::custom)?;
        Self::new(
            wire.digest,
            byte_length,
            wire.dtype,
            wire.shape,
            wire.layout,
            wire.storage_kind,
            wire.path,
        )
        .map_err(serde::de::Error::custom)
    }
}
