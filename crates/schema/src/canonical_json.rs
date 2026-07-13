//! Strict RFC 8785 JSON canonicalization.

use std::collections::HashSet;
use std::fmt;

use serde::de::{DeserializeOwned, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};
use thiserror::Error;

/// Largest canonical control document accepted by the schema layer.
pub const MAX_CANONICAL_JSON_BYTES: usize = 16 * 1024 * 1024;

const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991;
const MAX_SAFE_INTEGER_I64: i64 = 9_007_199_254_740_991;
const DUPLICATE_KEY_PREFIX: &str = "__inferspec_duplicate_key__:";
const UNSAFE_INTEGER_MARKER: &str = "__inferspec_unsafe_integer__";

/// Failure to parse, produce, or verify canonical JSON.
#[derive(Debug, Error)]
pub enum CanonicalJsonError {
    /// The JSON syntax or target schema is invalid.
    #[error("invalid JSON: {0}")]
    Json(#[source] serde_json::Error),
    /// An object contains the same decoded property name more than once.
    #[error("duplicate object key: {0}")]
    DuplicateKey(String),
    /// An integer cannot be represented exactly by the I-JSON number model.
    #[error("integer is outside the interoperable JSON range")]
    IntegerOutsideSafeRange,
    /// The input exceeds the control-plane document size limit.
    #[error("canonical JSON exceeds {MAX_CANONICAL_JSON_BYTES} bytes")]
    InputTooLarge,
    /// The JSON is valid but is not encoded in canonical form.
    #[error("JSON bytes are not RFC 8785 canonical")]
    NonCanonical,
}

impl From<serde_json::Error> for CanonicalJsonError {
    fn from(error: serde_json::Error) -> Self {
        let message = error.to_string();
        if let Some(rest) = message.strip_prefix(DUPLICATE_KEY_PREFIX) {
            let key = rest.split(" at line ").next().unwrap_or(rest).to_owned();
            Self::DuplicateKey(key)
        } else if message.starts_with(UNSAFE_INTEGER_MARKER) {
            Self::IntegerOutsideSafeRange
        } else {
            Self::Json(error)
        }
    }
}

/// Serializes a value as RFC 8785 canonical JSON.
///
/// # Errors
///
/// Returns an error when serialization fails or a numeric value violates the
/// interoperable JSON integer range.
pub fn to_vec<T: Serialize>(value: &T) -> Result<Vec<u8>, CanonicalJsonError> {
    let value = serde_json::to_value(value).map_err(CanonicalJsonError::from)?;
    validate_value(&value)?;
    serde_json_canonicalizer::to_vec(&value).map_err(CanonicalJsonError::from)
}

/// Parses JSON without allowing duplicate decoded keys or unsafe integers.
///
/// # Errors
///
/// Returns an error for invalid JSON, duplicate keys, unsafe integers, trailing
/// data, oversized inputs, or a target-schema mismatch.
pub fn from_slice<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CanonicalJsonError> {
    let value = parse_strict(bytes)?;
    serde_json::from_value(value).map_err(CanonicalJsonError::from)
}

/// Verifies that bytes are already strict RFC 8785 canonical JSON.
///
/// # Errors
///
/// Returns an error if parsing fails or reserialization changes any byte.
pub fn verify(bytes: &[u8]) -> Result<Value, CanonicalJsonError> {
    let value = parse_strict(bytes)?;
    if to_vec(&value)? != bytes {
        return Err(CanonicalJsonError::NonCanonical);
    }
    Ok(value)
}

fn parse_strict(bytes: &[u8]) -> Result<Value, CanonicalJsonError> {
    if bytes.len() > MAX_CANONICAL_JSON_BYTES {
        return Err(CanonicalJsonError::InputTooLarge);
    }

    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let StrictValue(value) =
        StrictValue::deserialize(&mut deserializer).map_err(CanonicalJsonError::from)?;
    deserializer.end().map_err(CanonicalJsonError::from)?;
    Ok(value)
}

fn validate_value(value: &Value) -> Result<(), CanonicalJsonError> {
    match value {
        Value::Number(number) => validate_number(number),
        Value::Array(values) => values.iter().try_for_each(validate_value),
        Value::Object(values) => values.values().try_for_each(validate_value),
        Value::Null | Value::Bool(_) | Value::String(_) => Ok(()),
    }
}

fn validate_number(number: &Number) -> Result<(), CanonicalJsonError> {
    if let Some(value) = number.as_i64() {
        if !(-MAX_SAFE_INTEGER_I64..=MAX_SAFE_INTEGER_I64).contains(&value) {
            return Err(CanonicalJsonError::IntegerOutsideSafeRange);
        }
    } else if let Some(value) = number.as_u64()
        && value > MAX_SAFE_INTEGER
    {
        return Err(CanonicalJsonError::IntegerOutsideSafeRange);
    }
    Ok(())
}

struct StrictValue(Value);

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictValueVisitor)
    }
}

struct StrictValueVisitor;

impl<'de> Visitor<'de> for StrictValueVisitor {
    type Value = StrictValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a strict I-JSON value")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if !(-MAX_SAFE_INTEGER_I64..=MAX_SAFE_INTEGER_I64).contains(&value) {
            return Err(E::custom(UNSAFE_INTEGER_MARKER));
        }
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if value > MAX_SAFE_INTEGER {
            return Err(E::custom(UNSAFE_INTEGER_MARKER));
        }
        Ok(StrictValue(Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Number::from_f64(value)
            .map(Value::Number)
            .map(StrictValue)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        self.visit_string(value.to_owned())
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::String(value)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(StrictValue(Value::Null))
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        StrictValue::deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(StrictValue(value)) = sequence.next_element()? {
            values.push(value);
        }
        Ok(StrictValue(Value::Array(values)))
    }

    fn visit_map<A>(self, mut object: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen = HashSet::new();
        let mut values = Map::new();
        while let Some(key) = object.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "{DUPLICATE_KEY_PREFIX}{key}"
                )));
            }
            let StrictValue(value) = object.next_value()?;
            values.insert(key, value);
        }
        Ok(StrictValue(Value::Object(values)))
    }
}
