//! Strongly typed BLAKE3 content identities.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::canonical_json::{self, CanonicalJsonError};

const FIXTURE_CONTEXT: &str = "inferspec fixture identity v1";
const PROFILE_CONTEXT: &str = "inferspec profile identity v1";
const RUN_CONTEXT: &str = "inferspec run identity v1";
const COMPARISON_WORKLOAD_CONTEXT: &str = "inferspec comparison workload identity v1";
const COMPARISON_COMPUTE_PATH_CONTEXT: &str = "inferspec comparison compute-path identity v1";
const COMPARISON_CALIBRATION_CONTEXT: &str = "inferspec comparison calibration identity v1";

/// Failure to parse a canonical digest string.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IdParseError {
    /// A digest is not exactly 64 lowercase hexadecimal characters.
    #[error("digest must contain exactly 64 lowercase hexadecimal characters")]
    InvalidEncoding,
}

macro_rules! content_id {
    ($name:ident, $context:ident, $docs:literal) => {
        #[doc = $docs]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name([u8; 32]);

        impl $name {
            /// Computes an identity from bytes that have already been verified as canonical JSON.
            ///
            /// # Errors
            ///
            /// Returns an error when `bytes` are not strict RFC 8785 canonical JSON.
            pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self, CanonicalJsonError> {
                canonical_json::verify(bytes)?;
                let mut hasher = blake3::Hasher::new_derive_key($context);
                hasher.update(bytes);
                Ok(Self(*hasher.finalize().as_bytes()))
            }

            /// Returns the raw 32-byte identity.
            #[must_use]
            pub const fn as_bytes(&self) -> &[u8; 32] {
                &self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&blake3::Hash::from_bytes(self.0).to_hex())
            }
        }

        impl FromStr for $name {
            type Err = IdParseError;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                parse_digest(value).map(Self)
            }
        }

        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                let value = String::deserialize(deserializer)?;
                value.parse().map_err(serde::de::Error::custom)
            }
        }
    };
}

content_id!(
    FixtureId,
    FIXTURE_CONTEXT,
    "Domain-separated identity of a canonical fixture semantic record."
);
content_id!(
    ProfileId,
    PROFILE_CONTEXT,
    "Domain-separated identity of an immutable comparison profile."
);
content_id!(
    RunId,
    RUN_CONTEXT,
    "Domain-separated identity of a complete canonical run record."
);
content_id!(
    ComparisonWorkloadId,
    COMPARISON_WORKLOAD_CONTEXT,
    "Domain-separated identity of one comparison-calibration workload."
);
content_id!(
    ComparisonComputePathId,
    COMPARISON_COMPUTE_PATH_CONTEXT,
    "Domain-separated identity of one workload-bound common comparison path."
);
content_id!(
    ComparisonCalibrationId,
    COMPARISON_CALIBRATION_CONTEXT,
    "Domain-separated identity of a canonical comparison-calibration artifact."
);

/// Ordinary BLAKE3 digest of exact blob bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlobDigest([u8; 32]);

impl BlobDigest {
    /// Hashes exact blob bytes without semantic domain separation.
    #[must_use]
    pub fn digest(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }

    /// Returns the raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for BlobDigest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&blake3::Hash::from_bytes(self.0).to_hex())
    }
}

impl FromStr for BlobDigest {
    type Err = IdParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        parse_digest(value).map(Self)
    }
}

impl Serialize for BlobDigest {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for BlobDigest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}

fn parse_digest(value: &str) -> Result<[u8; 32], IdParseError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(IdParseError::InvalidEncoding);
    }
    let hash = blake3::Hash::from_hex(value).map_err(|_| IdParseError::InvalidEncoding)?;
    Ok(*hash.as_bytes())
}
