use std::io::{self, Read, Write};

use inferspec_schema::canonical_json::{self, CanonicalJsonError};
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

/// A deterministic control-frame failure.
#[derive(Debug, Error)]
pub enum FrameError {
    /// The underlying stream failed.
    #[error("control stream I/O failed: {0}")]
    Io(#[source] io::Error),
    /// EOF occurred inside the four-byte length prefix.
    #[error("control frame ended inside its length prefix")]
    TruncatedLength,
    /// The declared payload was not completely available.
    #[error("control frame payload ended early: expected {expected} bytes, received {received}")]
    TruncatedPayload {
        /// Declared payload length.
        expected: u32,
        /// Bytes actually received.
        received: u32,
    },
    /// The declared payload exceeds the caller's fixed allocation bound.
    #[error("control frame length {length} exceeds limit {limit}")]
    FrameTooLarge {
        /// Declared payload length.
        length: u32,
        /// Configured maximum payload length.
        limit: u32,
    },
    /// Canonical JSON production or strict parsing failed.
    #[error("invalid canonical control message: {0}")]
    CanonicalJson(#[from] CanonicalJsonError),
}

/// Writes one canonical JSON control message with a big-endian length prefix.
///
/// # Errors
///
/// Returns an error if serialization violates canonical JSON, the payload is
/// larger than `limit`, or the stream write fails.
pub fn write_message<W: Write, T: Serialize>(
    writer: &mut W,
    message: &T,
    limit: u32,
) -> Result<(), FrameError> {
    let payload = canonical_json::to_vec(message)?;
    let length = u32::try_from(payload.len()).map_err(|_| FrameError::FrameTooLarge {
        length: u32::MAX,
        limit,
    })?;
    if length > limit {
        return Err(FrameError::FrameTooLarge { length, limit });
    }
    writer
        .write_all(&length.to_be_bytes())
        .map_err(FrameError::Io)?;
    writer.write_all(&payload).map_err(FrameError::Io)
}

/// Reads one bounded, strict canonical JSON control message.
///
/// A clean EOF before any prefix byte returns `Ok(None)`. EOF after a frame has
/// begun is always a typed truncation error.
///
/// # Errors
///
/// Returns an error for I/O failure, truncation, an oversized declaration,
/// noncanonical JSON, duplicate keys, unknown fields, or type mismatch.
pub fn read_message<R: Read, T: DeserializeOwned>(
    reader: &mut R,
    limit: u32,
) -> Result<Option<T>, FrameError> {
    let mut prefix = [0_u8; 4];
    match read_some(reader, &mut prefix[..1])? {
        0 => return Ok(None),
        1 => {}
        _ => unreachable!("one-byte read returned more than one byte"),
    }
    if let Err(error) = reader.read_exact(&mut prefix[1..]) {
        return if error.kind() == io::ErrorKind::UnexpectedEof {
            Err(FrameError::TruncatedLength)
        } else {
            Err(FrameError::Io(error))
        };
    }
    let length = u32::from_be_bytes(prefix);
    if length > limit {
        return Err(FrameError::FrameTooLarge { length, limit });
    }
    let allocation =
        usize::try_from(length).map_err(|_| FrameError::FrameTooLarge { length, limit })?;
    let mut payload = vec![0_u8; allocation];
    let mut received = 0_usize;
    while received < payload.len() {
        let count = read_some(reader, &mut payload[received..])?;
        if count == 0 {
            return Err(FrameError::TruncatedPayload {
                expected: length,
                received: u32::try_from(received).unwrap_or(u32::MAX),
            });
        }
        received += count;
    }
    canonical_json::verify(&payload)?;
    canonical_json::from_slice(&payload)
        .map(Some)
        .map_err(Into::into)
}

fn read_some(reader: &mut impl Read, target: &mut [u8]) -> Result<usize, FrameError> {
    loop {
        match reader.read(target) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(FrameError::Io(error)),
            Ok(count) => return Ok(count),
        }
    }
}
