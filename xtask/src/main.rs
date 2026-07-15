//! Repository maintenance entry point.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use sha2::{Digest, Sha256};

const LLAMA_SOURCE_URL: &str = "https://github.com/ggml-org/llama.cpp.git";
const LLAMA_SOURCE_HEAD: &str = "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb";
const LLAMA_SOURCE_TREE: &str = "17e857349a47a0010e494c4fb8cca692a68bd1e1";
const LLAMA_SOURCE_MANIFEST_SHA256: &str =
    "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1";
const LLAMA_LICENSE_SHA256: &str =
    "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d";
const LLAMA_SUBMODULE_KEY: &str = "submodule.adapters/llama-cpp/vendor/llama.cpp.url";
const LLAMA_SUBMODULE_PATH: &str = "adapters/llama-cpp/vendor/llama.cpp";
const LLAMA_CANDIDATE_PATCH_PATH: &str =
    "adapters/llama-cpp/patches/ggml-graph-size-defined-arithmetic.patch";
const LLAMA_CANDIDATE_PATCH_SHA256: &str =
    "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017";
const LLAMA_CANDIDATE_GGML_C_SHA256: &str =
    "f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d";
const LLAMA_CANDIDATE_CHANGED_FILES: &str = "ggml/src/ggml.c";
const LLAMA_CANDIDATE_CHANGED_FILE_ARGUMENTS: &[&str] = &[
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--name-only",
    "--no-renames",
];
const LLAMA_CANDIDATE_DIFF_ARGUMENTS: &[&str] = &[
    "diff",
    "--no-ext-diff",
    "--no-textconv",
    "--no-color",
    "--full-index",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--diff-algorithm=myers",
    "--indent-heuristic",
    "--unified=0",
    "--no-renames",
    "--",
    "ggml/src/ggml.c",
];

fn main() -> ExitCode {
    match env::args().nth(1).as_deref() {
        Some("check-reference-libm-features") => check_reference_libm_features(),
        Some("check-candle-features") => check_candle_features(),
        Some("verify-llama-source") => verify_llama_source(),
        Some("verify-llama-candidate") => verify_llama_candidate(),
        Some(command) => {
            eprintln!("unknown xtask command: {command}");
            ExitCode::FAILURE
        }
        None => {
            eprintln!(
                "usage: cargo run -p xtask -- \
                 <check-reference-libm-features|check-candle-features|verify-llama-source|\
                 verify-llama-candidate>"
            );
            ExitCode::FAILURE
        }
    }
}

struct LlamaSourceFacts {
    url: String,
    head: String,
    tree: String,
    status: String,
    manifest_sha256: String,
    license_sha256: String,
}

struct LlamaCandidateFacts {
    patch_sha256: String,
    status: String,
    changed_files: String,
    diff_sha256: String,
    effective_ggml_c_sha256: String,
}

struct CandidateWorktree {
    repository: PathBuf,
    path: PathBuf,
}

fn verify_llama_source() -> ExitCode {
    let workspace = workspace();
    let source = workspace.join(LLAMA_SUBMODULE_PATH);
    let Ok(metadata) = fs::symlink_metadata(&source) else {
        eprintln!("llama.cpp submodule is missing; initialize submodules recursively");
        return ExitCode::FAILURE;
    };
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        eprintln!("llama.cpp submodule path is not a real directory");
        return ExitCode::FAILURE;
    }

    let facts = collect_llama_source_facts(workspace, &source);
    let Ok(facts) = facts else {
        eprintln!("failed to collect the pinned llama.cpp source identity");
        return ExitCode::FAILURE;
    };
    match analyze_llama_source_facts(&facts) {
        Ok(()) => {
            println!("llama.cpp source identity is exact and clean");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("llama.cpp source verification failed: {reason}");
            ExitCode::FAILURE
        }
    }
}

fn workspace() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root")
}

fn collect_llama_source_facts(
    workspace: &Path,
    source: &Path,
) -> Result<LlamaSourceFacts, &'static str> {
    Ok(LlamaSourceFacts {
        url: git_text(
            workspace,
            &[
                "config",
                "--file",
                ".gitmodules",
                "--get",
                LLAMA_SUBMODULE_KEY,
            ],
        )?,
        head: git_text(source, &["rev-parse", "HEAD"])?,
        tree: git_text(source, &["rev-parse", "HEAD^{tree}"])?,
        status: git_text(
            source,
            &["status", "--porcelain=v1", "--untracked-files=all"],
        )?,
        manifest_sha256: sha256_hex(&git_bytes(source, &["ls-files", "-s"])?),
        license_sha256: collect_llama_license_sha256(source)?,
    })
}

fn collect_llama_license_sha256(source: &Path) -> Result<String, &'static str> {
    let bytes = git_bytes(source, &["cat-file", "blob", "HEAD:LICENSE"])
        .map_err(|_| "llama.cpp LICENSE blob is unreadable")?;
    Ok(sha256_hex(&bytes))
}

fn verify_llama_candidate() -> ExitCode {
    let workspace = workspace();
    let source = workspace.join(LLAMA_SUBMODULE_PATH);
    let Ok(source_metadata) = fs::symlink_metadata(&source) else {
        eprintln!("llama.cpp candidate baseline is missing");
        return ExitCode::FAILURE;
    };
    if !source_metadata.is_dir() || source_metadata.file_type().is_symlink() {
        eprintln!("llama.cpp candidate baseline is not a real directory");
        return ExitCode::FAILURE;
    }
    let source_facts = collect_llama_source_facts(workspace, &source)
        .and_then(|facts| analyze_llama_source_facts(&facts));
    if let Err(reason) = source_facts {
        eprintln!("llama.cpp candidate baseline verification failed: {reason}");
        return ExitCode::FAILURE;
    }

    let patch = workspace.join(LLAMA_CANDIDATE_PATCH_PATH);
    let Ok(patch_metadata) = fs::symlink_metadata(&patch) else {
        eprintln!("llama.cpp candidate correction is missing");
        return ExitCode::FAILURE;
    };
    if !patch_metadata.is_file() || patch_metadata.file_type().is_symlink() {
        eprintln!("llama.cpp candidate correction is not a real file");
        return ExitCode::FAILURE;
    }
    let Ok(patch_bytes) = fs::read(&patch) else {
        eprintln!("llama.cpp candidate correction is unreadable");
        return ExitCode::FAILURE;
    };
    if sha256_hex(&patch_bytes) != LLAMA_CANDIDATE_PATCH_SHA256 {
        eprintln!("llama.cpp candidate correction digest is unexpected");
        return ExitCode::FAILURE;
    }
    let worktree_path = env::temp_dir().join(format!(
        "inferspec-llama-candidate-verify-{}",
        std::process::id()
    ));
    let worktree = match CandidateWorktree::create(&source, &worktree_path) {
        Ok(worktree) => worktree,
        Err(reason) => {
            eprintln!("llama.cpp candidate worktree failed: {reason}");
            return ExitCode::FAILURE;
        }
    };

    let facts = (|| {
        git_apply(&worktree.path, &patch, true)?;
        git_apply(&worktree.path, &patch, false)?;
        let diff = canonical_candidate_git_bytes(&worktree.path, LLAMA_CANDIDATE_DIFF_ARGUMENTS)?;
        Ok::<_, &'static str>(LlamaCandidateFacts {
            patch_sha256: sha256_hex(&patch_bytes),
            status: canonical_candidate_git_text(
                &worktree.path,
                &["status", "--porcelain=v1", "--untracked-files=all"],
            )?,
            changed_files: canonical_candidate_git_text(
                &worktree.path,
                LLAMA_CANDIDATE_CHANGED_FILE_ARGUMENTS,
            )?,
            diff_sha256: sha256_hex(&diff),
            effective_ggml_c_sha256: sha256_hex(
                &fs::read(worktree.path.join("ggml/src/ggml.c"))
                    .map_err(|_| "corrected ggml.c is unreadable")?,
            ),
        })
    })();
    drop(worktree);

    let Ok(facts) = facts else {
        eprintln!("failed to construct the llama.cpp candidate source identity");
        return ExitCode::FAILURE;
    };
    match analyze_llama_candidate_facts(&facts) {
        Ok(()) => {
            println!("llama.cpp candidate source identity is exact and reproducible");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("llama.cpp candidate verification failed: {reason}");
            ExitCode::FAILURE
        }
    }
}

impl CandidateWorktree {
    fn create(repository: &Path, path: &Path) -> Result<Self, &'static str> {
        let _ = git_command()
            .current_dir(repository)
            .args(["worktree", "prune"])
            .output();
        let _ = git_command()
            .current_dir(repository)
            .args(["worktree", "remove", "--force"])
            .arg(path)
            .output();
        if let Ok(metadata) = fs::symlink_metadata(path) {
            if !metadata.is_dir() || metadata.file_type().is_symlink() {
                return Err("stale worktree path is not a real directory");
            }
            fs::remove_dir_all(path).map_err(|_| "stale worktree could not be removed")?;
        }
        let output = canonical_candidate_git_command()
            .current_dir(repository)
            .args(["worktree", "add", "--detach"])
            .arg(path)
            .arg(LLAMA_SOURCE_HEAD)
            .output()
            .map_err(|_| "git could not create a candidate worktree")?;
        if !output.status.success() {
            return Err("git rejected the candidate worktree");
        }
        let worktree = Self {
            repository: repository.to_path_buf(),
            path: path.to_path_buf(),
        };
        normalize_candidate_worktree_bytes(&worktree.path)?;
        Ok(worktree)
    }
}

fn normalize_candidate_worktree_bytes(path: &Path) -> Result<(), &'static str> {
    let output = canonical_candidate_git_command()
        .current_dir(path)
        .args(["checkout-index", "--all", "--force"])
        .output()
        .map_err(|_| "git could not normalize candidate source bytes")?;
    output
        .status
        .success()
        .then_some(())
        .ok_or("git rejected candidate source normalization")
}

impl Drop for CandidateWorktree {
    fn drop(&mut self) {
        let _ = git_command()
            .current_dir(&self.repository)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .output();
        let _ = git_command()
            .current_dir(&self.repository)
            .args(["worktree", "prune"])
            .output();
    }
}

fn git_apply(current_dir: &Path, patch: &Path, check: bool) -> Result<(), &'static str> {
    let mut command = canonical_candidate_git_command();
    command
        .current_dir(current_dir)
        .args(["apply", "--unidiff-zero"]);
    if check {
        command.arg("--check");
    }
    let output = command
        .arg(patch)
        .output()
        .map_err(|_| "git could not apply the candidate correction")?;
    output
        .status
        .success()
        .then_some(())
        .ok_or("git rejected the candidate correction")
}

fn canonical_candidate_git_text(
    current_dir: &Path,
    arguments: &[&str],
) -> Result<String, &'static str> {
    let bytes = canonical_candidate_git_bytes(current_dir, arguments)?;
    let value = String::from_utf8(bytes).map_err(|_| "git returned non-UTF-8 candidate data")?;
    Ok(value.trim_end_matches(['\r', '\n']).to_owned())
}

fn canonical_candidate_git_bytes(
    current_dir: &Path,
    arguments: &[&str],
) -> Result<Vec<u8>, &'static str> {
    let output = canonical_candidate_git_command()
        .current_dir(current_dir)
        .args(arguments)
        .output()
        .map_err(|_| "git could not inspect the candidate source")?;
    output
        .status
        .success()
        .then_some(output.stdout)
        .ok_or("git rejected the candidate source query")
}

fn git_text(current_dir: &Path, arguments: &[&str]) -> Result<String, &'static str> {
    let bytes = git_bytes(current_dir, arguments)?;
    let value = String::from_utf8(bytes).map_err(|_| "git returned non-UTF-8 identity data")?;
    Ok(value.trim_end_matches(['\r', '\n']).to_owned())
}

fn git_bytes(current_dir: &Path, arguments: &[&str]) -> Result<Vec<u8>, &'static str> {
    let output = git_command()
        .current_dir(current_dir)
        .args(arguments)
        .output()
        .map_err(|_| "git could not be executed")?;
    output
        .status
        .success()
        .then_some(output.stdout)
        .ok_or("git rejected the source query")
}

fn git_command() -> Command {
    let mut command = Command::new("git");
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            command.env_remove(key);
        }
    }
    command
}

fn canonical_candidate_git_command() -> Command {
    let mut command = git_command();
    command.args(["-c", "core.autocrlf=false", "-c", "core.eol=lf"]);
    command
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(&mut encoded, "{byte:02x}").expect("writing to a String cannot fail");
    }
    encoded
}

fn analyze_llama_source_facts(facts: &LlamaSourceFacts) -> Result<(), &'static str> {
    if facts.url != LLAMA_SOURCE_URL {
        return Err("unexpected submodule URL");
    }
    if facts.head != LLAMA_SOURCE_HEAD {
        return Err("unexpected commit");
    }
    if facts.tree != LLAMA_SOURCE_TREE {
        return Err("unexpected tree");
    }
    if !facts.status.is_empty() {
        return Err("dirty source checkout");
    }
    if facts.manifest_sha256 != LLAMA_SOURCE_MANIFEST_SHA256 {
        return Err("unexpected tracked-source manifest");
    }
    if facts.license_sha256 != LLAMA_LICENSE_SHA256 {
        return Err("unexpected LICENSE");
    }
    Ok(())
}

fn analyze_llama_candidate_facts(facts: &LlamaCandidateFacts) -> Result<(), &'static str> {
    if facts.patch_sha256 != LLAMA_CANDIDATE_PATCH_SHA256 {
        return Err("unexpected correction digest");
    }
    if facts.status != " M ggml/src/ggml.c" {
        return Err("unexpected effective-source status");
    }
    if facts.changed_files != LLAMA_CANDIDATE_CHANGED_FILES {
        return Err("unexpected effective-source changed-file set");
    }
    if facts.diff_sha256 != LLAMA_CANDIDATE_PATCH_SHA256 {
        return Err("effective diff differs from the reviewed correction");
    }
    if facts.effective_ggml_c_sha256 != LLAMA_CANDIDATE_GGML_C_SHA256 {
        return Err("unexpected corrected ggml.c digest");
    }
    Ok(())
}

fn check_reference_libm_features() -> ExitCode {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root");
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(workspace)
        .args([
            "tree",
            "--workspace",
            "--all-features",
            "--locked",
            "-e",
            "features",
            "-i",
            "libm@0.2.16",
        ])
        .output();
    let Ok(output) = output else {
        eprintln!("failed to run cargo tree for the normative reference graph");
        return ExitCode::FAILURE;
    };
    if !output.status.success() {
        eprintln!("cargo tree failed for the normative reference graph");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return ExitCode::FAILURE;
    }
    let tree = String::from_utf8_lossy(&output.stdout);
    match analyze_reference_libm_features(&tree) {
        Ok(()) => {
            println!("reference libm graph is isolated to force-soft-floats");
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("{reason}");
            eprintln!("{tree}");
            ExitCode::FAILURE
        }
    }
}

fn analyze_reference_libm_features(tree: &str) -> Result<(), &'static str> {
    if !tree.contains("libm feature \"force-soft-floats\"") {
        return Err("reference graph is missing libm/force-soft-floats");
    }
    if tree.contains("libm feature \"arch\"") {
        return Err("reference graph illegally enables libm/arch");
    }
    Ok(())
}

fn check_candle_features() -> ExitCode {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is directly below the workspace root");
    let manifest = workspace.join("adapters/candle/Cargo.toml");
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .current_dir(workspace)
        .args(["tree", "--manifest-path"])
        .arg(manifest)
        .args(["--all-features", "--locked", "-e", "features"])
        .output();
    let Ok(output) = output else {
        eprintln!("failed to run cargo tree for the Candle graph");
        return ExitCode::FAILURE;
    };
    if !output.status.success() {
        eprintln!("cargo tree failed for the Candle graph");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return ExitCode::FAILURE;
    }
    let tree = String::from_utf8_lossy(&output.stdout);
    match analyze_candle_features(&tree) {
        Ok(()) => {
            println!("Candle graph has no forbidden accelerator features");
            ExitCode::SUCCESS
        }
        Err(feature) => {
            eprintln!("Candle graph illegally enables accelerator feature {feature}");
            ExitCode::FAILURE
        }
    }
}

fn analyze_candle_features(tree: &str) -> Result<(), &'static str> {
    if !tree.contains("libm feature \"arch\"") {
        return Err("missing-libm-arch");
    }
    if tree.contains("libm feature \"force-soft-floats\"") {
        return Err("force-soft-floats");
    }
    for feature in [
        "accelerate",
        "cuda",
        "cudnn",
        "flash-attn",
        "metal",
        "metal-debug-labels",
        "mkl",
        "nccl",
    ] {
        if tree.contains(&format!("feature \"{feature}\"")) {
            return Err(feature);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        CandidateWorktree, LLAMA_CANDIDATE_DIFF_ARGUMENTS, LLAMA_CANDIDATE_PATCH_PATH,
        LLAMA_LICENSE_SHA256, LLAMA_SUBMODULE_PATH, LlamaCandidateFacts, LlamaSourceFacts,
        analyze_candle_features, analyze_llama_candidate_facts, analyze_llama_source_facts,
        analyze_reference_libm_features, collect_llama_license_sha256, sha256_hex, workspace,
    };
    use std::fs;
    use std::sync::Mutex;

    static LLAMA_WORKTREE_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn exact_llama_source() -> LlamaSourceFacts {
        LlamaSourceFacts {
            url: "https://github.com/ggml-org/llama.cpp.git".to_owned(),
            head: "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb".to_owned(),
            tree: "17e857349a47a0010e494c4fb8cca692a68bd1e1".to_owned(),
            status: String::new(),
            manifest_sha256: "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1"
                .to_owned(),
            license_sha256: "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"
                .to_owned(),
        }
    }

    fn exact_llama_candidate() -> LlamaCandidateFacts {
        LlamaCandidateFacts {
            patch_sha256: "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017"
                .to_owned(),
            status: " M ggml/src/ggml.c".to_owned(),
            changed_files: "ggml/src/ggml.c".to_owned(),
            diff_sha256: "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017"
                .to_owned(),
            effective_ggml_c_sha256:
                "f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d".to_owned(),
        }
    }

    #[test]
    fn accepts_only_the_exact_clean_llama_source_identity() {
        assert!(analyze_llama_source_facts(&exact_llama_source()).is_ok());

        for field in 0..6 {
            let mut facts = exact_llama_source();
            match field {
                0 => facts.url.push_str(".invalid"),
                1 => facts.head.replace_range(..1, "0"),
                2 => facts.tree.replace_range(..1, "0"),
                3 => facts.status.push_str(" M src/llama.cpp"),
                4 => facts.manifest_sha256.replace_range(..1, "0"),
                5 => facts.license_sha256.replace_range(..1, "0"),
                _ => unreachable!(),
            }
            assert!(analyze_llama_source_facts(&facts).is_err(), "field {field}");
        }
    }

    #[test]
    fn accepts_only_the_exact_candidate_source_identity() {
        assert!(analyze_llama_candidate_facts(&exact_llama_candidate()).is_ok());

        for field in 0..5 {
            let mut facts = exact_llama_candidate();
            match field {
                0 => facts.patch_sha256.replace_range(..1, "0"),
                1 => facts.status.push_str("\n?? unexpected"),
                2 => facts.changed_files.push_str("\nggml/src/other.c"),
                3 => facts.diff_sha256.replace_range(..1, "0"),
                4 => facts.effective_ggml_c_sha256.replace_range(..1, "0"),
                _ => unreachable!(),
            }
            assert!(
                analyze_llama_candidate_facts(&facts).is_err(),
                "field {field}"
            );
        }
    }

    #[test]
    fn candidate_diff_identity_is_independent_of_object_database_abbreviations() {
        for argument in [
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--full-index",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--diff-algorithm=myers",
            "--indent-heuristic",
            "--unified=0",
            "--no-renames",
        ] {
            assert!(
                LLAMA_CANDIDATE_DIFF_ARGUMENTS.contains(&argument),
                "candidate diff must fix {argument}"
            );
        }

        let patch = fs::read_to_string(workspace().join(LLAMA_CANDIDATE_PATCH_PATH)).unwrap();
        let index_line = patch.lines().nth(1).expect("patch has an index line");
        let object_ids = index_line
            .strip_prefix("index ")
            .and_then(|line| line.split_once(' '))
            .map(|(ids, _)| ids)
            .and_then(|ids| ids.split_once(".."))
            .expect("patch index line contains old and new object IDs");
        assert_eq!(object_ids.0.len(), 40, "old object ID must be complete");
        assert_eq!(object_ids.1.len(), 40, "new object ID must be complete");
        assert!(
            object_ids
                .0
                .bytes()
                .chain(object_ids.1.bytes())
                .all(|byte| byte.is_ascii_hexdigit()),
            "object IDs must be hexadecimal"
        );
    }

    #[test]
    fn license_identity_is_independent_of_worktree_line_endings() {
        let _worktree_guard = LLAMA_WORKTREE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let source = workspace().join(LLAMA_SUBMODULE_PATH);
        let worktree_path = std::env::temp_dir().join(format!(
            "inferspec-llama-license-identity-test-{}",
            std::process::id()
        ));
        let worktree = CandidateWorktree::create(&source, &worktree_path).unwrap();
        let license_path = worktree.path.join("LICENSE");
        let lf = fs::read(&license_path).unwrap();
        let crlf = String::from_utf8(lf)
            .unwrap()
            .replace("\r\n", "\n")
            .replace('\n', "\r\n")
            .into_bytes();
        fs::write(&license_path, &crlf).unwrap();

        assert_ne!(sha256_hex(&crlf), LLAMA_LICENSE_SHA256);
        assert_eq!(
            collect_llama_license_sha256(&worktree.path).unwrap(),
            LLAMA_LICENSE_SHA256
        );
    }

    #[test]
    fn candidate_worktree_normalization_restores_canonical_source_bytes() {
        let _worktree_guard = LLAMA_WORKTREE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let source = workspace().join(LLAMA_SUBMODULE_PATH);
        let worktree_path = std::env::temp_dir().join(format!(
            "inferspec-llama-candidate-eol-test-{}",
            std::process::id()
        ));
        let worktree = CandidateWorktree::create(&source, &worktree_path).unwrap();
        let ggml_path = worktree.path.join("ggml/src/ggml.c");
        let canonical = super::git_bytes(
            &worktree.path,
            &["cat-file", "blob", "HEAD:ggml/src/ggml.c"],
        )
        .unwrap();
        let crlf = String::from_utf8(canonical.clone())
            .unwrap()
            .replace("\r\n", "\n")
            .replace('\n', "\r\n")
            .into_bytes();
        fs::write(&ggml_path, &crlf).unwrap();
        assert_ne!(sha256_hex(&crlf), sha256_hex(&canonical));

        super::normalize_candidate_worktree_bytes(&worktree.path).unwrap();

        assert_eq!(
            sha256_hex(&fs::read(&ggml_path).unwrap()),
            sha256_hex(&canonical)
        );
    }

    #[test]
    fn accepts_the_normative_soft_float_graph() {
        let tree = r#"libm v0.2.16
└── libm feature "force-soft-floats""#;
        assert!(analyze_reference_libm_features(tree).is_ok());
    }

    #[test]
    fn rejects_an_arch_contaminated_graph() {
        let tree = r#"libm v0.2.16
├── libm feature "arch"
└── libm feature "force-soft-floats""#;
        assert!(analyze_reference_libm_features(tree).is_err());
    }

    #[test]
    fn rejects_a_graph_without_the_frozen_soft_float_feature() {
        let tree = "libm v0.2.16";
        assert!(analyze_reference_libm_features(tree).is_err());
    }

    #[test]
    fn accepts_a_cpu_only_candle_graph() {
        let tree = "candle-core feature \"default\"\nlibm feature \"arch\"";
        assert!(analyze_candle_features(tree).is_ok());
    }

    #[test]
    fn rejects_a_candle_graph_without_its_isolated_arch_libm() {
        assert_eq!(
            analyze_candle_features("candle-core feature \"default\""),
            Err("missing-libm-arch")
        );
    }

    #[test]
    fn rejects_soft_float_contamination_in_the_candle_graph() {
        let tree = "libm feature \"arch\"\nlibm feature \"force-soft-floats\"";
        assert_eq!(analyze_candle_features(tree), Err("force-soft-floats"));
    }

    #[test]
    fn rejects_each_forbidden_candle_accelerator_feature() {
        for feature in [
            "accelerate",
            "cuda",
            "cudnn",
            "flash-attn",
            "metal",
            "metal-debug-labels",
            "mkl",
            "nccl",
        ] {
            let tree = format!("libm feature \"arch\"\ncandle-core feature \"{feature}\"");
            assert_eq!(analyze_candle_features(&tree), Err(feature));
        }
    }
}
