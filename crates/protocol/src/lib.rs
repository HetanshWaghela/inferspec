//! Versioned, canonical adapter protocol for `InferSpec`.
//!
//! Control messages are strict RFC 8785 JSON prefixed by a four-byte big-endian
//! payload length. Numeric arrays live only in immutable binary blobs.

mod blob;
mod frame;
mod message;
mod session;

pub use blob::{BlobError, BlobRef, DType, Layout, PathError, PortablePath, StorageKind};
pub use frame::{FrameError, read_message, write_message};
pub use message::{
    ADAPTER_PROTOCOL_VERSION, AdapterErrorCode, Architecture, CapabilityPredicate, ClientMessage,
    ContextConstraint, Device, NumericType, ObservablePoint, RequestId, RequestIdError,
    ServerMessage,
};
pub use session::{ServerEvent, SessionError, SessionState};
