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
    ADAPTER_PROTOCOL_VERSION, AdapterErrorCode, Architecture, CapabilityError, CapabilityPredicate,
    ClientMessage, ContextConstraint, Device, ImplementationId, ImplementationIdError, NumericType,
    ObservablePoint, ObservationCapability, PositionCoverage, RequestId, RequestIdError,
    STOCK_CANDLE_MAX_CONTEXT_LENGTH, STOCK_CANDLE_MAX_PREFILL_ATTENTION_ELEMENTS, ServerMessage,
    StateObservation,
};
pub use session::{ServerEvent, SessionError, SessionState};
