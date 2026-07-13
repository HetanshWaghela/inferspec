use std::collections::BTreeSet;

use thiserror::Error;

use crate::{ADAPTER_PROTOCOL_VERSION, ClientMessage, RequestId, ServerMessage};

/// A protocol message-order or event-state failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SessionError {
    /// An execute request arrived before a successful handshake.
    #[error("handshake is required before execution")]
    HandshakeRequired,
    /// A second handshake was attempted on one session.
    #[error("handshake is already complete")]
    HandshakeAlreadyCompleted,
    /// A request ID was reused within one session.
    #[error("duplicate request ID: {0}")]
    DuplicateRequest(RequestId),
    /// A message claimed an unsupported protocol version.
    #[error("unsupported protocol version {actual}; expected {expected}")]
    UnsupportedVersion {
        /// Required current version.
        expected: u32,
        /// Version supplied by the peer.
        actual: u32,
    },
    /// A server event was correlated to another request.
    #[error("unexpected response request ID: {0}")]
    UnexpectedRequest(RequestId),
    /// A server event skipped or repeated its expected sequence.
    #[error("unexpected event sequence {actual}; expected {expected}")]
    UnexpectedSequence {
        /// Required next sequence.
        expected: u32,
        /// Sequence supplied by the peer.
        actual: u32,
    },
    /// No event can follow the largest representable sequence.
    #[error("event sequence is exhausted")]
    SequenceExhausted,
    /// More events followed a terminal result.
    #[error("request is already terminal: {0}")]
    RequestAlreadyTerminal(RequestId),
    /// A handshake was supplied where an execution event was required.
    #[error("unexpected handshake response")]
    UnexpectedHandshake,
}

/// Server-side client-message state validator.
#[derive(Debug, Default)]
pub struct SessionState {
    handshake_complete: bool,
    requests: BTreeSet<RequestId>,
}

impl SessionState {
    /// Creates a session that requires a handshake.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handshake_complete: false,
            requests: BTreeSet::new(),
        }
    }

    /// Validates and records one client message.
    ///
    /// # Errors
    ///
    /// Rejects version mismatch, execute-before-handshake, repeated handshake,
    /// and request-ID reuse.
    pub fn accept_client(&mut self, message: &ClientMessage) -> Result<(), SessionError> {
        if message.protocol_version() != ADAPTER_PROTOCOL_VERSION {
            return Err(SessionError::UnsupportedVersion {
                expected: ADAPTER_PROTOCOL_VERSION,
                actual: message.protocol_version(),
            });
        }
        match message {
            ClientMessage::Handshake { request_id, .. } => {
                if self.handshake_complete {
                    return Err(SessionError::HandshakeAlreadyCompleted);
                }
                self.handshake_complete = true;
                self.requests.insert(request_id.clone());
            }
            ClientMessage::Execute { request_id, .. } => {
                if !self.handshake_complete {
                    return Err(SessionError::HandshakeRequired);
                }
                if !self.requests.insert(request_id.clone()) {
                    return Err(SessionError::DuplicateRequest(request_id.clone()));
                }
            }
        }
        Ok(())
    }
}

/// Client-side monotonic event validator for one execution request.
#[derive(Debug)]
pub struct ServerEvent {
    request_id: RequestId,
    next_sequence: u32,
    terminal: bool,
}

impl ServerEvent {
    /// Begins validation for one execution request.
    #[must_use]
    pub const fn new(request_id: RequestId) -> Self {
        Self {
            request_id,
            next_sequence: 0,
            terminal: false,
        }
    }

    /// Validates and records the next server execution event.
    ///
    /// # Errors
    ///
    /// Rejects wrong request IDs, gaps/repeats, post-terminal events, and
    /// handshake responses in an execution stream.
    pub fn accept(&mut self, message: &ServerMessage) -> Result<(), SessionError> {
        if self.terminal {
            return Err(SessionError::RequestAlreadyTerminal(
                self.request_id.clone(),
            ));
        }
        if message.request_id() != &self.request_id {
            return Err(SessionError::UnexpectedRequest(
                message.request_id().clone(),
            ));
        }
        let actual = message
            .sequence()
            .ok_or(SessionError::UnexpectedHandshake)?;
        if actual != self.next_sequence {
            return Err(SessionError::UnexpectedSequence {
                expected: self.next_sequence,
                actual,
            });
        }
        if !message.is_terminal() {
            self.next_sequence = self
                .next_sequence
                .checked_add(1)
                .ok_or(SessionError::SequenceExhausted)?;
        }
        self.terminal = message.is_terminal();
        Ok(())
    }
}
