//! Compile-time dependency on the repository specification version.

/// Pinned specification version read from `spec/VERSION` at compile time.
pub const SPEC_VERSION: u32 = parse_spec_version(include_bytes!("../../../spec/VERSION"));

const fn parse_spec_version(bytes: &[u8]) -> u32 {
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    let mut index = 0;
    let mut value = 0_u32;
    while index < end {
        let byte = bytes[index];
        assert!(byte >= b'0' && byte <= b'9', "spec/VERSION must be decimal");
        value = match value.checked_mul(10) {
            Some(value) => value,
            None => panic!("spec/VERSION overflows u32"),
        };
        value = match value.checked_add((byte - b'0') as u32) {
            Some(value) => value,
            None => panic!("spec/VERSION overflows u32"),
        };
        index += 1;
    }
    assert!(end > 0, "spec/VERSION must contain digits");
    value
}

#[cfg(test)]
mod tests {
    use super::SPEC_VERSION;

    #[test]
    fn repository_version_is_zero() {
        assert_eq!(SPEC_VERSION, 0);
    }
}
