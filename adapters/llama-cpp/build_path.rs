//! Pure path policy shared by the native build and its acceptance test.

use std::path::{Path, PathBuf};

pub(crate) fn effective_source_worktree_path(
    temp_dir: &Path,
    out_dir: &Path,
    digest: impl FnOnce(&[u8]) -> String,
) -> PathBuf {
    let identity = digest(out_dir.as_os_str().as_encoded_bytes());
    assert_eq!(identity.len(), 64, "source-staging identity is not SHA-256");
    assert!(
        identity
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')),
        "source-staging identity is not lowercase hexadecimal"
    );
    temp_dir.join(format!("is-lcpp-{}", &identity[..32]))
}
