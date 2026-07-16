//! Exact source verification and portable native-build orchestration.

mod build_path;

use std::env;
use std::ffi::{OsStr, OsString};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use sha2::{Digest, Sha256};

use build_path::effective_source_worktree_path;

const SOURCE_COMMIT: &str = "91c631b21d6e5d09e9c6659efdf6baeef5a44ddb";
const SOURCE_TREE: &str = "17e857349a47a0010e494c4fb8cca692a68bd1e1";
const SOURCE_MANIFEST_SHA256: &str =
    "4b13a1844c322b6caf275dfc31e4e8b69407796956bea662bfe1110e882142d1";
const LICENSE_SHA256: &str = "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d";
const SOURCE_POLICY: &str = "b9986+inferspec.ggml-graph-size-defined-arithmetic.v1";
const SOURCE_PATCH_SHA256: &str =
    "10e4de456e1559b2e7f57fdeca2611d4a6a068ca10fd1f15453fe2b634a2c017";
const EFFECTIVE_GGML_C_SHA256: &str =
    "f0e2091159b5d633d0ff7996cca929630bdd2572ed68126c879c43e32d813f8d";
const EFFECTIVE_SOURCE_CHANGED_FILES: &str = "ggml/src/ggml.c\n";
const SOURCE_PATCH: &str = "patches/ggml-graph-size-defined-arithmetic.patch";
const GENERATOR: &str = "Ninja";

struct EffectiveSource {
    repository: PathBuf,
    path: PathBuf,
    active: bool,
}

struct BridgeEvidence {
    compile_units: usize,
    source_manifest: String,
    source_manifest_sha256: String,
    archive_manifest: String,
    archive_manifest_sha256: String,
    compiler_manifest: String,
    system_link_libraries: String,
    flags: String,
    flags_sha256: String,
}

const DEFINITIONS: &[(&str, &str)] = &[
    ("BUILD_SHARED_LIBS", "OFF"),
    ("CMAKE_BUILD_TYPE", "Release"),
    ("CMAKE_EXPORT_COMPILE_COMMANDS", "ON"),
    ("CMAKE_POSITION_INDEPENDENT_CODE", "ON"),
    ("LLAMA_BUILD_COMMON", "OFF"),
    ("LLAMA_BUILD_TESTS", "OFF"),
    ("LLAMA_BUILD_TOOLS", "OFF"),
    ("LLAMA_BUILD_EXAMPLES", "OFF"),
    ("LLAMA_BUILD_SERVER", "OFF"),
    ("LLAMA_BUILD_APP", "OFF"),
    ("LLAMA_BUILD_UI", "OFF"),
    ("LLAMA_USE_PREBUILT_UI", "OFF"),
    ("LLAMA_OPENSSL", "OFF"),
    ("LLAMA_LLGUIDANCE", "OFF"),
    ("LLAMA_TOOLS_INSTALL", "OFF"),
    ("LLAMA_TESTS_INSTALL", "OFF"),
    ("LLAMA_ALL_WARNINGS", "ON"),
    ("LLAMA_FATAL_WARNINGS", "ON"),
    ("LLAMA_BUILD_NUMBER", "9986"),
    ("LLAMA_BUILD_COMMIT", SOURCE_POLICY),
    ("LLAMA_BUILD_MTMD", "OFF"),
    ("GGML_BUILD_TESTS", "OFF"),
    ("GGML_BUILD_EXAMPLES", "OFF"),
    ("GGML_STATIC", "OFF"),
    ("GGML_BACKEND_DL", "OFF"),
    ("GGML_NATIVE", "OFF"),
    ("GGML_LTO", "OFF"),
    ("GGML_CCACHE", "OFF"),
    ("GGML_CPU", "ON"),
    ("GGML_CPU_HBM", "OFF"),
    ("GGML_CPU_REPACK", "OFF"),
    ("GGML_CPU_KLEIDIAI", "OFF"),
    ("GGML_CPU_ALL_VARIANTS", "OFF"),
    ("GGML_CANN", "OFF"),
    ("GGML_ACCELERATE", "OFF"),
    ("GGML_BLAS", "OFF"),
    ("GGML_LLAMAFILE", "OFF"),
    ("GGML_OPENMP", "OFF"),
    ("GGML_RPC", "OFF"),
    ("GGML_CUDA", "OFF"),
    ("GGML_HIP", "OFF"),
    ("GGML_MUSA", "OFF"),
    ("GGML_METAL", "OFF"),
    ("GGML_VULKAN", "OFF"),
    ("GGML_WEBGPU", "OFF"),
    ("GGML_ZDNN", "OFF"),
    ("GGML_VIRTGPU", "OFF"),
    ("GGML_VIRTGPU_BACKEND", "OFF"),
    ("GGML_SYCL", "OFF"),
    ("GGML_OPENVINO", "OFF"),
    ("GGML_ET", "OFF"),
    ("GGML_OPENCL", "OFF"),
    ("GGML_HEXAGON", "OFF"),
    ("GGML_ZENDNN", "OFF"),
    ("GGML_ALL_WARNINGS", "ON"),
    ("GGML_FATAL_WARNINGS", "ON"),
];

const X86_DEFINITIONS: &[(&str, &str)] = &[
    ("GGML_SSE42", "OFF"),
    ("GGML_AVX", "OFF"),
    ("GGML_AVX_VNNI", "OFF"),
    ("GGML_AVX2", "OFF"),
    ("GGML_BMI2", "OFF"),
    ("GGML_FMA", "OFF"),
    ("GGML_F16C", "OFF"),
    ("GGML_AVX512", "OFF"),
    ("GGML_AVX512_VBMI", "OFF"),
    ("GGML_AVX512_VNNI", "OFF"),
    ("GGML_AVX512_BF16", "OFF"),
    ("GGML_AMX_TILE", "OFF"),
    ("GGML_AMX_INT8", "OFF"),
    ("GGML_AMX_BF16", "OFF"),
];

fn main() {
    let target = native_target();
    emit_rerun_policy(&target);
    reject_ambient_overrides(&target);

    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let source = manifest_dir.join("vendor/llama.cpp");
    let source_patch = manifest_dir.join(SOURCE_PATCH);
    verify_source_and_emit_git_dependencies(&source);

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let effective_source_path = effective_source_worktree_path(&env::temp_dir(), &out_dir, sha256);
    let mut effective_source =
        EffectiveSource::create(&source, &source_patch, &effective_source_path);
    let build_dir = fresh_native_build_directory(&out_dir);

    let sanitizer = sanitizer_mode();
    let definitions = native_definitions(sanitizer);
    let (c_compiler, cxx_compiler) = native_compilers(&target);

    configure(
        effective_source.path(),
        &build_dir,
        &definitions,
        &c_compiler,
        &cxx_compiler,
    );
    build(&build_dir, &c_compiler, &cxx_compiler);
    let cache_path = build_dir.join("CMakeCache.txt");
    let commands_path = build_dir.join("compile_commands.json");
    let cache = fs::read_to_string(&cache_path).expect("read CMake cache");
    audit_cache(&cache, &definitions);
    assert_eq!(
        cache_value(&cache, "CMAKE_GENERATOR"),
        Some(GENERATOR),
        "CMake generator mismatch"
    );
    let commands = fs::read_to_string(&commands_path).expect("read compile commands");
    let (compile_units, compiled_source_manifest_sha256) =
        audit_compile_commands(&commands, effective_source.path(), &build_dir, sanitizer);
    let archive_manifest = audit_static_archives(&build_dir, &target);
    let static_archives = archive_manifest.lines().count();
    let archive_manifest_sha256 = sha256(archive_manifest.as_bytes());
    let compiler_manifest = compiler_manifest(&build_dir, &c_compiler, &cxx_compiler);
    let bridge = compile_bridge(
        &manifest_dir,
        &out_dir,
        &build_dir,
        &target,
        sanitizer,
        &cxx_compiler,
    );

    let cache_digest = normalized_blake3(&cache, effective_source.path(), &build_dir);
    let commands_digest = normalized_json_blake3(&commands, effective_source.path(), &build_dir);
    let cmake_version = output_text(command("cmake").arg("--version"), "cmake version");
    let cmake_version = cmake_version.lines().next().expect("cmake version line");
    let ninja_version = output_text(command("ninja").arg("--version"), "ninja version");
    let ninja_version = ninja_version.lines().next().expect("ninja version line");
    let generated = format!(
        "pub(super) const SOURCE_COMMIT: &str = {SOURCE_COMMIT:?};\n\
         pub(super) const SOURCE_TREE: &str = {SOURCE_TREE:?};\n\
         pub(super) const SOURCE_MANIFEST_SHA256: &str = {SOURCE_MANIFEST_SHA256:?};\n\
         pub(super) const LICENSE_SHA256: &str = {LICENSE_SHA256:?};\n\
         pub(super) const SOURCE_POLICY: &str = {SOURCE_POLICY:?};\n\
         pub(super) const SOURCE_PATCH_SHA256: &str = {SOURCE_PATCH_SHA256:?};\n\
         pub(super) const EFFECTIVE_GGML_C_SHA256: &str = {EFFECTIVE_GGML_C_SHA256:?};\n\
         pub(super) const EFFECTIVE_SOURCE_CHANGED_FILES: &str = {EFFECTIVE_SOURCE_CHANGED_FILES:?};\n\
         pub(super) const BUILD_NUMBER: u32 = 9986;\n\
         pub(super) const CONFIGURATION: &str = \"Release\";\n\
         pub(super) const SANITIZER: &str = {sanitizer:?};\n\
         pub(super) const TARGET: &str = {target:?};\n\
         pub(super) const GENERATOR: &str = {GENERATOR:?};\n\
         pub(super) const NINJA_VERSION: &str = {ninja_version:?};\n\
         pub(super) const STATIC_ARCHIVES: usize = {static_archives};\n\
         pub(super) const COMPILE_UNITS: usize = {compile_units};\n\
         pub(super) const COMPILER_MANIFEST: &str = {compiler_manifest:?};\n\
         pub(super) const COMPILED_SOURCE_MANIFEST_SHA256: &str = {compiled_source_manifest_sha256:?};\n\
         pub(super) const ARCHIVE_MANIFEST: &str = {archive_manifest:?};\n\
         pub(super) const ARCHIVE_MANIFEST_SHA256: &str = {archive_manifest_sha256:?};\n\
         pub(super) const BRIDGE_COMPILE_UNITS: usize = {bridge_compile_units};\n\
         pub(super) const BRIDGE_SOURCE_MANIFEST: &str = {bridge_source_manifest:?};\n\
         pub(super) const BRIDGE_SOURCE_MANIFEST_SHA256: &str = {bridge_source_manifest_sha256:?};\n\
         pub(super) const BRIDGE_ARCHIVE_MANIFEST: &str = {bridge_archive_manifest:?};\n\
         pub(super) const BRIDGE_ARCHIVE_MANIFEST_SHA256: &str = {bridge_archive_manifest_sha256:?};\n\
         pub(super) const BRIDGE_COMPILER_MANIFEST: &str = {bridge_compiler_manifest:?};\n\
         pub(super) const SYSTEM_LINK_LIBRARIES: &str = {system_link_libraries:?};\n\
         pub(super) const BRIDGE_FLAGS: &str = {bridge_flags:?};\n\
         pub(super) const BRIDGE_FLAGS_SHA256: &str = {bridge_flags_sha256:?};\n\
         pub(super) const CACHE_DIGEST: &str = {cache_digest:?};\n\
         pub(super) const COMPILE_COMMANDS_DIGEST: &str = {commands_digest:?};\n\
         pub(super) const CMAKE_VERSION: &str = {cmake_version:?};\n",
        bridge_compile_units = bridge.compile_units,
        bridge_source_manifest = bridge.source_manifest,
        bridge_source_manifest_sha256 = bridge.source_manifest_sha256,
        bridge_archive_manifest = bridge.archive_manifest,
        bridge_archive_manifest_sha256 = bridge.archive_manifest_sha256,
        bridge_compiler_manifest = bridge.compiler_manifest,
        system_link_libraries = bridge.system_link_libraries,
        bridge_flags = bridge.flags,
        bridge_flags_sha256 = bridge.flags_sha256,
    );
    fs::write(out_dir.join("native_build_evidence.rs"), generated)
        .expect("write native build evidence");
    effective_source.remove();
    verify_source(&source);
}

fn native_target() -> String {
    let host = env::var("HOST").expect("host triple");
    let target = env::var("TARGET").expect("target triple");
    assert_eq!(
        host, target,
        "cross-compilation is not admitted by the proof build"
    );
    target
}

fn verify_source_and_emit_git_dependencies(source: &Path) {
    verify_source(source);
    for git_file in ["HEAD", "index", "packed-refs"] {
        let path = git(source, &["rev-parse", "--git-path", git_file]);
        println!("cargo:rerun-if-changed={}", path.trim());
    }
}

fn fresh_native_build_directory(out_dir: &Path) -> PathBuf {
    let build_dir = out_dir.join("llama-build");
    if build_dir.exists() {
        fs::remove_dir_all(&build_dir).expect("remove stale native build directory");
    }
    fs::create_dir_all(&build_dir).expect("create native build directory");
    build_dir
}

fn native_definitions(sanitizer: &str) -> Vec<(&'static str, &'static str)> {
    let mut definitions = DEFINITIONS.to_vec();
    definitions.extend_from_slice(X86_DEFINITIONS);
    definitions.extend_from_slice(sanitizer_definitions(sanitizer));
    definitions
}

impl EffectiveSource {
    fn create(repository: &Path, patch_path: &Path, effective_path: &Path) -> Self {
        let patch_metadata =
            fs::symlink_metadata(patch_path).expect("candidate source patch metadata is readable");
        assert!(
            patch_metadata.is_file() && !patch_metadata.file_type().is_symlink(),
            "candidate source patch is not a real file"
        );
        let patch_bytes = fs::read(patch_path).expect("read candidate source patch");
        assert_eq!(
            sha256(&patch_bytes),
            SOURCE_PATCH_SHA256,
            "wrong candidate source patch"
        );

        prune_worktrees(repository);
        remove_registered_worktree(repository, effective_path);
        if let Ok(metadata) = fs::symlink_metadata(effective_path) {
            assert!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "stale effective source is not a real directory"
            );
            fs::remove_dir_all(effective_path).expect("remove stale effective source directory");
        }
        let parent = effective_path
            .parent()
            .expect("effective source has a parent");
        fs::create_dir_all(parent).expect("create effective source parent");

        let mut add = canonical_effective_source_git_command();
        add.arg("-C")
            .arg(repository)
            .args(["worktree", "add", "--detach"])
            .arg(effective_path)
            .arg(SOURCE_COMMIT);
        output(&mut add, "create effective llama.cpp source");

        let mut effective = Self {
            repository: repository.to_path_buf(),
            path: effective_path.to_path_buf(),
            active: true,
        };
        normalize_effective_source_bytes(&effective.path);
        effective.apply_and_verify(patch_path);
        effective
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn apply_and_verify(&mut self, patch: &Path) {
        let mut check = canonical_effective_source_git_command();
        check
            .arg("-C")
            .arg(&self.path)
            .args(["apply", "--unidiff-zero", "--check"])
            .arg(patch);
        output(&mut check, "check candidate source patch");

        let mut apply = canonical_effective_source_git_command();
        apply
            .arg("-C")
            .arg(&self.path)
            .args(["apply", "--unidiff-zero"])
            .arg(patch);
        output(&mut apply, "apply candidate source patch");

        let status = canonical_effective_source_git(
            &self.path,
            &["status", "--porcelain=v1", "--untracked-files=all"],
        );
        assert_eq!(
            status, " M ggml/src/ggml.c\n",
            "unexpected effective source status"
        );
        let changed_files = canonical_effective_source_git(
            &self.path,
            &[
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--name-only",
                "--no-renames",
            ],
        );
        assert_eq!(
            changed_files, EFFECTIVE_SOURCE_CHANGED_FILES,
            "unexpected effective source changed-file set"
        );
        let diff = output(
            canonical_effective_source_git_command()
                .arg("-C")
                .arg(&self.path)
                .args([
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
                ]),
            "read effective source diff",
        );
        assert_eq!(
            sha256(&diff.stdout),
            SOURCE_PATCH_SHA256,
            "effective source diff does not match the reviewed patch"
        );
        let ggml_c = fs::read(self.path.join("ggml/src/ggml.c"))
            .expect("read corrected effective ggml source");
        assert_eq!(
            sha256(&ggml_c),
            EFFECTIVE_GGML_C_SHA256,
            "wrong corrected ggml source digest"
        );

        let mut diff_check = canonical_effective_source_git_command();
        diff_check.arg("-C").arg(&self.path).args([
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--check",
        ]);
        output(&mut diff_check, "check effective source diff");
    }

    fn remove(&mut self) {
        if !self.active {
            return;
        }
        let mut remove = git_command();
        remove
            .arg("-C")
            .arg(&self.repository)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path);
        output(&mut remove, "remove effective llama.cpp source");
        self.active = false;
        prune_worktrees(&self.repository);
    }
}

impl Drop for EffectiveSource {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let removed = git_command()
            .arg("-C")
            .arg(&self.repository)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .output()
            .is_ok_and(|output| output.status.success());
        if !removed {
            println!(
                "cargo:warning=failed to clean disposable llama.cpp worktree {}",
                self.path.display()
            );
        }
        let _ = git_command()
            .arg("-C")
            .arg(&self.repository)
            .args(["worktree", "prune"])
            .output();
    }
}

fn normalize_effective_source_bytes(path: &Path) {
    let mut checkout = canonical_effective_source_git_command();
    checkout
        .arg("-C")
        .arg(path)
        .args(["checkout-index", "--all", "--force"]);
    output(&mut checkout, "normalize effective llama.cpp source bytes");
}

fn prune_worktrees(repository: &Path) {
    let mut prune = git_command();
    prune.arg("-C").arg(repository).args(["worktree", "prune"]);
    output(&mut prune, "prune llama.cpp worktrees");
}

fn remove_registered_worktree(repository: &Path, path: &Path) {
    let _ = git_command()
        .arg("-C")
        .arg(repository)
        .args(["worktree", "remove", "--force"])
        .arg(path)
        .output();
}

fn sanitizer_definitions(sanitizer: &str) -> &'static [(&'static str, &'static str)] {
    match sanitizer {
        "address" => &[
            (
                "CMAKE_C_FLAGS",
                "-fsanitize=address -fno-omit-frame-pointer -g",
            ),
            (
                "CMAKE_CXX_FLAGS",
                "-fsanitize=address -fno-omit-frame-pointer -g",
            ),
        ],
        "undefined" => &[
            (
                "CMAKE_C_FLAGS",
                "-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g",
            ),
            (
                "CMAKE_CXX_FLAGS",
                "-fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g",
            ),
        ],
        "none" => &[],
        _ => unreachable!("sanitizer mode is validated"),
    }
}

fn compile_bridge(
    manifest: &Path,
    out: &Path,
    build: &Path,
    target: &str,
    sanitizer: &str,
    native_cxx_compiler: &cc::Tool,
) -> BridgeEvidence {
    let source = manifest.join("native/inferspec_llama_bridge.cpp");
    let header = manifest.join("native/inferspec_llama_bridge.h");
    let mut builder = cc::Build::new();
    builder
        .cargo_metadata(false)
        .cpp(true)
        .std("c++17")
        .include(manifest.join("native"))
        .include(manifest.join("vendor/llama.cpp/include"))
        .include(manifest.join("vendor/llama.cpp/ggml/include"))
        .file(&source)
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .opt_level(2)
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("-fno-fast-math")
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("/fp:strict");
    builder.flag(bridge_exception_flag(native_cxx_compiler));
    builder.compiler(native_cxx_compiler.path());
    for (key, value) in native_cxx_compiler.env() {
        builder.env(key, value);
    }
    match sanitizer {
        "address" => {
            builder
                .flag("-fsanitize=address")
                .flag("-fno-omit-frame-pointer")
                .flag("-g");
        }
        "undefined" => {
            builder
                .flag("-fsanitize=undefined")
                .flag("-fno-sanitize-recover=all")
                .flag("-fno-omit-frame-pointer")
                .flag("-g");
        }
        "none" => {}
        _ => unreachable!("sanitizer mode is validated"),
    }
    let tool = builder.get_compiler();
    audit_bridge_exception_arguments(&tool);
    assert_eq!(
        comparable_program_path(tool.path()),
        comparable_program_path(native_cxx_compiler.path()),
        "bridge and upstream C++ compiler mismatch"
    );
    let compiler_manifest = bridge_compiler_manifest(&tool);
    let flags = bridge_flag_manifest(&tool, manifest, out, sanitizer);
    builder.compile("inferspec_llama_bridge");

    let mut source_manifest = String::new();
    for path in [&source, &header] {
        let relative = relative_path(manifest, path);
        let bytes = fs::read(path).expect("read bridge source");
        writeln!(source_manifest, "{relative}\t{}", sha256(&bytes))
            .expect("writing to a String cannot fail");
    }
    let archive_path = bridge_archive_path(out, target);
    let archive = fs::read(&archive_path).expect("read bridge static archive");
    assert!(!archive.is_empty(), "bridge static archive is empty");
    let archive_manifest = format!(
        "{}\t{}\t{}\n",
        archive_path
            .file_name()
            .and_then(OsStr::to_str)
            .expect("bridge archive name is UTF-8"),
        archive.len(),
        sha256(&archive)
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=inferspec_llama_bridge");
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("src").display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("ggml/src").display()
    );
    for library in ["llama", "ggml", "ggml-cpu", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={library}");
    }
    let system_link_libraries = system_link_libraries(target);
    for library in system_link_libraries {
        println!("cargo:rustc-link-lib=dylib={library}");
    }
    let system_link_libraries = format!("{}\n", system_link_libraries.join("\n"));

    BridgeEvidence {
        compile_units: 1,
        source_manifest_sha256: sha256(source_manifest.as_bytes()),
        source_manifest,
        archive_manifest_sha256: sha256(archive_manifest.as_bytes()),
        archive_manifest,
        compiler_manifest,
        system_link_libraries,
        flags_sha256: sha256(flags.as_bytes()),
        flags,
    }
}

fn system_link_libraries(target: &str) -> &'static [&'static str] {
    if target.ends_with("-windows-msvc") {
        &["advapi32"]
    } else if target.contains("apple") || target.contains("freebsd") || target.contains("openbsd") {
        &["c++"]
    } else {
        &["stdc++"]
    }
}

fn bridge_compiler_manifest(tool: &cc::Tool) -> String {
    let mut version = tool.to_command();
    version.arg(if tool.is_like_msvc() {
        "/?"
    } else {
        "--version"
    });
    let output = version.output().expect("query bridge compiler version");
    let mut reported = String::from_utf8(output.stdout).expect("compiler stdout is UTF-8");
    reported.push_str(&String::from_utf8(output.stderr).expect("compiler stderr is UTF-8"));
    assert!(
        !reported.trim().is_empty(),
        "bridge compiler reports its identity"
    );
    format!(
        "path={}\nversion={}\n",
        resolved_program_path(tool.path())
            .to_string_lossy()
            .replace('\\', "/"),
        reported.trim().replace('\r', "").replace('\n', " | ")
    )
}

fn resolved_program_path(program: &Path) -> PathBuf {
    if program.components().count() > 1 {
        return fs::canonicalize(program).unwrap_or_else(|_| program.to_path_buf());
    }
    let extensions = if cfg!(windows) && program.extension().is_none() {
        env::var_os("PATHEXT").map_or_else(
            || vec![".EXE".to_owned()],
            |value| {
                value
                    .to_string_lossy()
                    .split(';')
                    .filter(|extension| !extension.is_empty())
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            },
        )
    } else {
        vec![String::new()]
    };
    let directories = env::var_os("PATH")
        .map(|value| env::split_paths(&value).collect::<Vec<_>>())
        .unwrap_or_default();
    for directory in directories {
        for extension in &extensions {
            let mut name = program.as_os_str().to_owned();
            name.push(extension);
            let candidate = directory.join(name);
            if candidate.is_file() {
                return fs::canonicalize(&candidate).unwrap_or(candidate);
            }
        }
    }
    program.to_path_buf()
}

fn comparable_program_path(program: &Path) -> String {
    let path = resolved_program_path(program)
        .to_string_lossy()
        .replace('\\', "/");
    if cfg!(windows) {
        path.to_ascii_lowercase()
    } else {
        path
    }
}

fn bridge_flag_manifest(tool: &cc::Tool, manifest: &Path, out: &Path, sanitizer: &str) -> String {
    let arguments = tool
        .args()
        .iter()
        .map(|argument| argument.to_string_lossy())
        .collect::<Vec<_>>()
        .join("\n");
    let normalized = normalize_path_text(&arguments, manifest, out);
    format!(
        "sanitizer={sanitizer};c++17;cxx-exceptions;extern-c-may-throw;opt-level=2;warnings;extra-warnings;warnings-as-errors;no-fast-math;\
         fp-contract-off;hidden-visibility\ncompiler-arguments:\n{normalized}\n"
    )
}

fn bridge_exception_flag(tool: &cc::Tool) -> &'static str {
    if tool.is_like_msvc() {
        "/EHs"
    } else {
        "-fexceptions"
    }
}

fn audit_bridge_exception_arguments(tool: &cc::Tool) {
    let arguments = tool
        .args()
        .iter()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let selected = bridge_exception_flag(tool).to_ascii_lowercase();
    for argument in &arguments {
        let argument = argument
            .trim_matches(|character| matches!(character, '"' | '\''))
            .to_ascii_lowercase();
        assert!(
            !argument.starts_with('@'),
            "opaque bridge compiler response files are not admitted"
        );
        let is_option =
            argument.starts_with('-') || tool.is_like_msvc() && argument.starts_with('/');
        assert!(
            !is_option || !argument.contains("exceptions") || argument == selected,
            "bridge exception ABI contains conflicting {argument}"
        );
    }
    if tool.is_like_msvc() {
        assert!(
            arguments
                .iter()
                .any(|argument| argument.eq_ignore_ascii_case("/EHs")),
            "MSVC-compatible bridge builds require /EHs"
        );
        for argument in arguments {
            let argument = argument.to_ascii_lowercase();
            for prefix in ["/eh", "-eh", "/gx", "-gx"] {
                assert!(
                    !argument.starts_with(prefix) || argument == "/ehs",
                    "bridge exception mode contains conflicting {argument}"
                );
            }
        }
    } else {
        assert!(
            arguments.iter().any(|argument| argument == "-fexceptions"),
            "non-MSVC bridge builds require -fexceptions"
        );
    }
}

fn bridge_archive_path(out: &Path, target: &str) -> PathBuf {
    let names: &[&str] = if target.ends_with("-windows-msvc") {
        &["inferspec_llama_bridge.lib"]
    } else {
        &["libinferspec_llama_bridge.a"]
    };
    let matches = names
        .iter()
        .map(|name| out.join(name))
        .filter(|path| path.is_file())
        .collect::<Vec<_>>();
    assert_eq!(matches.len(), 1, "expected one bridge static archive");
    matches.into_iter().next().expect("one bridge archive")
}

fn emit_rerun_policy(target: &str) {
    println!("cargo:rerun-if-changed=vendor/llama.cpp");
    println!("cargo:rerun-if-changed={SOURCE_PATCH}");
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_path.rs");
    println!("cargo:rerun-if-env-changed=INFERSPEC_LLAMA_SANITIZER");
    for variable in [
        "AR",
        "CC",
        "CFLAGS",
        "CMAKE_C_COMPILER_LAUNCHER",
        "CMAKE_CXX_COMPILER_LAUNCHER",
        "CMAKE_GENERATOR",
        "CMAKE_GENERATOR_INSTANCE",
        "CMAKE_GENERATOR_PLATFORM",
        "CMAKE_GENERATOR_TOOLSET",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_PREFIX_PATH",
        "CMAKE_TOOLCHAIN_FILE",
        "CPATH",
        "CPPFLAGS",
        "CPLUS_INCLUDE_PATH",
        "C_INCLUDE_PATH",
        "CXX",
        "CL",
        "DYLD_INSERT_LIBRARIES",
        "INCLUDE",
        "LD_PRELOAD",
        "LDFLAGS",
        "LINK",
        "LIB",
        "LIBPATH",
        "MACOSX_DEPLOYMENT_TARGET",
        "PATH",
        "RANLIB",
        "SDKROOT",
        "_CL_",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    for variable in target_flag_environment_variables(target) {
        println!("cargo:rerun-if-env-changed={variable}");
    }
}

fn sanitizer_mode() -> &'static str {
    match env::var("INFERSPEC_LLAMA_SANITIZER") {
        Ok(value) if value == "address" => "address",
        Ok(value) if value == "undefined" => "undefined",
        Ok(value) if value == "none" => "none",
        Ok(value) => panic!("unsupported INFERSPEC_LLAMA_SANITIZER value {value:?}"),
        Err(env::VarError::NotPresent) => "none",
        Err(env::VarError::NotUnicode(_)) => {
            panic!("INFERSPEC_LLAMA_SANITIZER must be Unicode")
        }
    }
}

fn reject_ambient_overrides(target: &str) {
    for variable in [
        "CMAKE_C_COMPILER_LAUNCHER",
        "CMAKE_CXX_COMPILER_LAUNCHER",
        "CMAKE_GENERATOR",
        "CMAKE_GENERATOR_INSTANCE",
        "CMAKE_GENERATOR_PLATFORM",
        "CMAKE_GENERATOR_TOOLSET",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_PREFIX_PATH",
        "CMAKE_TOOLCHAIN_FILE",
        "CPATH",
        "CPPFLAGS",
        "CPLUS_INCLUDE_PATH",
        "C_INCLUDE_PATH",
        "CFLAGS",
        "CL",
        "DYLD_INSERT_LIBRARIES",
        "LD_PRELOAD",
        "LDFLAGS",
        "LINK",
        "_CL_",
    ] {
        let is_absent = env::var_os(variable).is_none_or(|value| value.is_empty());
        assert!(
            is_absent,
            "ambient {variable} is not admitted by the proof build"
        );
    }
    for variable in target_flag_environment_variables(target) {
        let is_absent = env::var_os(&variable).is_none_or(|value| value.is_empty());
        assert!(
            is_absent,
            "ambient {variable} is not admitted by the proof build"
        );
    }
}

fn target_flag_environment_variables(target: &str) -> Vec<String> {
    let normalized_target = target.replace(['-', '.'], "_");
    let mut variables = vec![
        format!("CXXFLAGS_{target}"),
        format!("CXXFLAGS_{normalized_target}"),
        "HOST_CXXFLAGS".to_owned(),
        "TARGET_CXXFLAGS".to_owned(),
        "CXXFLAGS".to_owned(),
    ];
    variables.sort();
    variables.dedup();
    variables
}

fn verify_source(source: &Path) {
    let metadata = fs::symlink_metadata(source).expect("llama.cpp source metadata is readable");
    assert!(
        metadata.is_dir() && !metadata.file_type().is_symlink(),
        "llama.cpp source is not a real directory"
    );
    assert!(
        source.join("CMakeLists.txt").is_file(),
        "llama.cpp submodule is missing"
    );
    let head = git(source, &["rev-parse", "HEAD"]);
    assert_eq!(head.trim(), SOURCE_COMMIT, "wrong llama.cpp commit");
    let tree = git(source, &["rev-parse", "HEAD^{tree}"]);
    assert_eq!(tree.trim(), SOURCE_TREE, "wrong llama.cpp tree");
    assert!(
        git(
            source,
            &["status", "--porcelain=v1", "--untracked-files=all"]
        )
        .is_empty(),
        "llama.cpp source is dirty"
    );
    let manifest = output(
        git_command().arg("-C").arg(source).args(["ls-files", "-s"]),
        "git manifest",
    );
    assert_eq!(
        sha256(&manifest.stdout),
        SOURCE_MANIFEST_SHA256,
        "wrong source manifest"
    );
    let license = output(
        git_command()
            .arg("-C")
            .arg(source)
            .args(["cat-file", "blob", "HEAD:LICENSE"]),
        "read canonical llama.cpp license blob",
    );
    assert_eq!(
        sha256(&license.stdout),
        LICENSE_SHA256,
        "wrong llama.cpp license"
    );
}

fn native_compilers(target: &str) -> (cc::Tool, cc::Tool) {
    let mut c_build = cc::Build::new();
    c_build.cargo_metadata(false);
    let c_compiler = c_build.get_compiler();

    let mut cxx_build = cc::Build::new();
    cxx_build.cargo_metadata(false).cpp(true);
    let cxx_compiler = cxx_build.get_compiler();

    let target_is_msvc = target.ends_with("-windows-msvc");
    assert_eq!(
        c_compiler.is_like_msvc(),
        target_is_msvc,
        "C compiler ABI is incompatible with target {target}"
    );
    assert_eq!(
        cxx_compiler.is_like_msvc(),
        target_is_msvc,
        "C++ compiler ABI is incompatible with target {target}"
    );
    assert_eq!(
        compiler_family(&c_compiler),
        compiler_family(&cxx_compiler),
        "C and C++ compilers are from different toolchain families"
    );

    (c_compiler, cxx_compiler)
}

fn compiler_family(tool: &cc::Tool) -> &'static str {
    if tool.is_like_msvc() {
        "msvc"
    } else if tool.is_like_clang() {
        "clang"
    } else if tool.is_like_gnu() {
        "gnu"
    } else {
        "other"
    }
}

fn configure(
    source: &Path,
    build_dir: &Path,
    definitions: &[(&str, &str)],
    c_compiler: &cc::Tool,
    cxx_compiler: &cc::Tool,
) {
    let mut cmake = command("cmake");
    cmake
        .args(["-G", GENERATOR])
        .args(["-S"])
        .arg(source)
        .args(["-B"])
        .arg(build_dir)
        .arg("-Wno-dev")
        .arg(cmake_path_definition(
            "-DCMAKE_C_COMPILER=",
            c_compiler.path(),
        ))
        .arg(cmake_path_definition(
            "-DCMAKE_CXX_COMPILER=",
            cxx_compiler.path(),
        ));
    for (key, value) in definitions {
        cmake.arg(format!("-D{key}={value}"));
    }
    apply_compiler_environment(&mut cmake, c_compiler, cxx_compiler);
    output(&mut cmake, "configure llama.cpp");
}

fn build(build_dir: &Path, c_compiler: &cc::Tool, cxx_compiler: &cc::Tool) {
    let mut cmake = command("cmake");
    cmake.args(["--build"]).arg(build_dir).args([
        "--config",
        "Release",
        "--target",
        "llama",
        "--parallel",
        "2",
    ]);
    apply_compiler_environment(&mut cmake, c_compiler, cxx_compiler);
    output(&mut cmake, "build llama.cpp");
}

fn cmake_path_definition(prefix: &str, path: &Path) -> OsString {
    let mut definition = OsString::from(prefix);
    definition.push(path.as_os_str());
    definition
}

fn apply_compiler_environment(
    command: &mut Command,
    c_compiler: &cc::Tool,
    cxx_compiler: &cc::Tool,
) {
    for (key, value) in c_compiler.env() {
        command.env(key, value);
    }
    for (key, value) in cxx_compiler.env() {
        if let Some((_, c_value)) = c_compiler.env().iter().find(|(c_key, _)| c_key == key) {
            assert_eq!(
                c_value,
                value,
                "C and C++ compiler environments disagree for {}",
                key.to_string_lossy()
            );
        }
        command.env(key, value);
    }
}

fn audit_cache(cache: &str, definitions: &[(&str, &str)]) {
    for (key, expected) in definitions {
        let actual = cache_value(cache, key);
        assert_eq!(actual, Some(*expected), "CMake cache mismatch for {key}");
    }
}

fn cache_value<'a>(cache: &'a str, key: &str) -> Option<&'a str> {
    cache.lines().find_map(|line| {
        line.strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(':'))
            .and_then(|rest| rest.split_once('='))
            .map(|(_, value)| value)
    })
}

fn audit_compile_commands(
    commands: &str,
    source: &Path,
    build: &Path,
    sanitizer: &str,
) -> (usize, String) {
    let parsed: Value = serde_json::from_str(commands).expect("valid compile_commands.json");
    let units = parsed.as_array().expect("compile commands array");
    assert!(!units.is_empty(), "no native compile units");
    let mut source_manifest = Vec::with_capacity(units.len());
    for unit in units {
        let arguments = compile_arguments(unit);
        audit_sanitizer_arguments(&arguments, sanitizer);
        for argument in &arguments {
            let argument = argument
                .trim_matches(|character| matches!(character, '"' | '\''))
                .to_ascii_lowercase();
            assert!(
                !argument.starts_with('@'),
                "opaque compiler response files are not admitted"
            );
            let prohibited_prefix = [
                "-march=", "-mtune=", "-mcpu=", "-mavx", "-msse4", "-mfma", "-mf16c", "/arch:",
            ]
            .into_iter()
            .find(|prefix| argument.starts_with(prefix));
            assert!(
                prohibited_prefix.is_none(),
                "prohibited ISA flag {argument}"
            );
            assert!(
                ![
                    "-ffast-math",
                    "-ofast",
                    "-ffp-model=fast",
                    "-ffp-contract=fast",
                    "-funsafe-math-optimizations",
                    "-fassociative-math",
                    "-ffinite-math-only",
                    "-freciprocal-math",
                    "/fp:fast",
                ]
                .contains(&argument.as_str()),
                "prohibited floating-point flag {argument}"
            );
        }

        let directory = unit
            .get("directory")
            .and_then(Value::as_str)
            .expect("compile unit directory");
        let file = unit
            .get("file")
            .and_then(Value::as_str)
            .expect("compile unit file");
        let file = Path::new(file);
        let file = if file.is_absolute() {
            file.to_path_buf()
        } else {
            Path::new(directory).join(file)
        };
        let bytes = fs::read(&file).expect("read compiled source");
        let normalized = normalize_path_text(&file.to_string_lossy(), source, build);
        assert!(
            normalized.starts_with("$SOURCE/") || normalized.starts_with("$BUILD/"),
            "compiled source is outside the audited source and build trees"
        );
        source_manifest.push(format!("{normalized}\t{}\n", sha256(&bytes)));
    }
    source_manifest.sort_unstable();
    (units.len(), sha256(source_manifest.concat().as_bytes()))
}

fn audit_sanitizer_arguments(arguments: &[String], sanitizer: &str) {
    let has = |expected: &str| {
        arguments.iter().any(|argument| {
            argument
                .trim_matches(|character| matches!(character, '"' | '\''))
                .eq_ignore_ascii_case(expected)
        })
    };
    match sanitizer {
        "address" => {
            assert!(
                has("-fsanitize=address"),
                "ASan is missing from a native unit"
            );
            assert!(
                has("-fno-omit-frame-pointer"),
                "ASan frame pointers are missing from a native unit"
            );
            assert!(
                has("-g"),
                "ASan debug locations are missing from a native unit"
            );
        }
        "undefined" => {
            assert!(
                has("-fsanitize=undefined"),
                "UBSan is missing from a native unit"
            );
            assert!(
                has("-fno-sanitize-recover=all"),
                "UBSan recovery is enabled for a native unit"
            );
            assert!(
                has("-fno-omit-frame-pointer"),
                "UBSan frame pointers are missing from a native unit"
            );
            assert!(
                has("-g"),
                "UBSan debug locations are missing from a native unit"
            );
        }
        "none" => assert!(
            !arguments.iter().any(|argument| {
                let argument = argument
                    .trim_matches(|character| matches!(character, '"' | '\''))
                    .to_ascii_lowercase();
                argument.starts_with("-fsanitize=") || argument.starts_with("/fsanitize=")
            }),
            "production native unit unexpectedly enables a sanitizer"
        ),
        _ => unreachable!("sanitizer mode is validated"),
    }
}

fn compile_arguments(unit: &Value) -> Vec<String> {
    if let Some(arguments) = unit.get("arguments").and_then(Value::as_array) {
        return arguments
            .iter()
            .map(|argument| {
                argument
                    .as_str()
                    .expect("compile argument is a string")
                    .to_owned()
            })
            .collect();
    }
    unit.get("command")
        .and_then(Value::as_str)
        .expect("compile unit has command or arguments")
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

fn audit_static_archives(root: &Path, target: &str) -> String {
    let (prefix, suffix) = if target.ends_with("-windows-msvc") {
        ("", "lib")
    } else {
        ("lib", "a")
    };
    let mut expected = [
        root.join(format!("src/{prefix}llama.{suffix}")),
        root.join(format!("ggml/src/{prefix}ggml.{suffix}")),
        root.join(format!("ggml/src/{prefix}ggml-base.{suffix}")),
        root.join(format!("ggml/src/{prefix}ggml-cpu.{suffix}")),
    ]
    .into_iter()
    .map(|path| relative_path(root, &path))
    .collect::<Vec<_>>();
    expected.sort_unstable();

    let mut pending = vec![root.to_path_buf()];
    let mut actual = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read native build directory") {
            let path = entry.expect("native build entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if matches!(path.extension().and_then(OsStr::to_str), Some("a" | "lib")) {
                actual.push(relative_path(root, &path));
            } else {
                assert!(
                    !matches!(
                        path.extension().and_then(OsStr::to_str),
                        Some("dll" | "dylib" | "so")
                    ),
                    "shared native library is not admitted: {}",
                    path.display()
                );
            }
        }
    }
    actual.sort_unstable();
    assert_eq!(actual, expected, "unexpected native static archive closure");

    let mut manifest = String::new();
    for relative in actual {
        let path = root.join(&relative);
        let bytes = fs::read(&path).expect("read native static archive");
        assert!(!bytes.is_empty(), "native static archive is empty");
        writeln!(manifest, "{relative}\t{}\t{}", bytes.len(), sha256(&bytes))
            .expect("writing to a String cannot fail");
    }
    manifest
}

fn relative_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .expect("native output is within build directory")
        .to_string_lossy()
        .replace('\\', "/")
}

fn compiler_manifest(build: &Path, c_compiler: &cc::Tool, cxx_compiler: &cc::Tool) -> String {
    let mut manifest = String::new();
    for (language, file_name, selected) in [
        ("C", "CMakeCCompiler.cmake", c_compiler),
        ("CXX", "CMakeCXXCompiler.cmake", cxx_compiler),
    ] {
        let files = find_named_files(&build.join("CMakeFiles"), file_name);
        assert_eq!(files.len(), 1, "expected one {language} compiler record");
        let record = fs::read_to_string(&files[0]).expect("read CMake compiler record");
        let compiler = cmake_assignment(&record, &format!("CMAKE_{language}_COMPILER"));
        assert_eq!(
            comparable_program_path(Path::new(compiler)),
            comparable_program_path(selected.path()),
            "CMake {language} compiler differs from the selected proof toolchain"
        );
        let compiler_id = cmake_assignment(&record, &format!("CMAKE_{language}_COMPILER_ID"));
        let compiler_version =
            cmake_assignment(&record, &format!("CMAKE_{language}_COMPILER_VERSION"));
        writeln!(
            manifest,
            "{language}\t{compiler}\t{compiler_id}\t{compiler_version}"
        )
        .expect("writing to a String cannot fail");
    }
    manifest
}

fn find_named_files(root: &Path, file_name: &str) -> Vec<PathBuf> {
    let mut pending = vec![root.to_path_buf()];
    let mut matches = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory).expect("read CMake metadata directory") {
            let path = entry.expect("CMake metadata entry").path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().and_then(OsStr::to_str) == Some(file_name) {
                matches.push(path);
            }
        }
    }
    matches.sort_unstable();
    matches
}

fn cmake_assignment<'a>(record: &'a str, key: &str) -> &'a str {
    let prefix = format!("set({key} \"");
    record
        .lines()
        .find_map(|line| line.strip_prefix(&prefix)?.strip_suffix("\")"))
        .unwrap_or_else(|| panic!("missing CMake compiler identity field {key}"))
}

fn normalized_blake3(text: &str, source: &Path, build: &Path) -> String {
    let normalized = normalize_path_text(text, source, build);
    blake3::hash(normalized.as_bytes()).to_hex().to_string()
}

fn normalized_json_blake3(text: &str, source: &Path, build: &Path) -> String {
    let mut value: Value = serde_json::from_str(text).expect("valid JSON for normalization");
    normalize_json_strings(&mut value, source, build);
    let encoded = serde_json::to_vec(&value).expect("serialize normalized JSON");
    blake3::hash(&encoded).to_hex().to_string()
}

fn normalize_json_strings(value: &mut Value, source: &Path, build: &Path) {
    match value {
        Value::String(text) => *text = normalize_path_text(text, source, build),
        Value::Array(values) => {
            for value in values {
                normalize_json_strings(value, source, build);
            }
        }
        Value::Object(values) => {
            for value in values.values_mut() {
                normalize_json_strings(value, source, build);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn normalize_path_text(text: &str, source: &Path, build: &Path) -> String {
    let mut normalized = text.replace('\\', "/");
    let mut paths = [
        (source.to_string_lossy().replace('\\', "/"), "$SOURCE"),
        (build.to_string_lossy().replace('\\', "/"), "$BUILD"),
    ];
    paths.sort_unstable_by(|left, right| right.0.len().cmp(&left.0.len()));
    for (path, replacement) in paths {
        normalized = normalized.replace(&path, replacement);
    }
    normalized
}

fn git(source: &Path, args: &[&str]) -> String {
    output_text(
        git_command().arg("-C").arg(source).args(args),
        "inspect llama.cpp source",
    )
}

fn canonical_effective_source_git(source: &Path, args: &[&str]) -> String {
    output_text(
        canonical_effective_source_git_command()
            .arg("-C")
            .arg(source)
            .args(args),
        "inspect canonical effective llama.cpp source",
    )
}

fn git_command() -> Command {
    let mut git = command("git");
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            git.env_remove(key);
        }
    }
    git
}

fn canonical_effective_source_git_command() -> Command {
    let mut git = git_command();
    git.args(["-c", "core.autocrlf=false", "-c", "core.eol=lf"]);
    git
}

fn command(program: &str) -> Command {
    Command::new(program)
}

fn output(command: &mut Command, operation: &str) -> Output {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{operation}: {error}"));
    assert!(
        output.status.success(),
        "{operation} failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn output_text(command: &mut Command, operation: &str) -> String {
    String::from_utf8(output(command, operation).stdout).expect("tool output is UTF-8")
}

fn sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut encoded = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(encoded, "{byte:02x}").expect("writing to a String cannot fail");
    }
    encoded
}
