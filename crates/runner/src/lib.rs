//! Resource-bounded subprocess host for `InferSpec` adapters.
//!
//! This crate contains adapter process trees and bounds their observable I/O.
//! It does not claim to provide a security sandbox or network isolation.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::Cursor;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread;
use std::time::Duration;

use inferspec_fixture::FixtureBundle;
use inferspec_protocol::{
    ADAPTER_PROTOCOL_VERSION, AdapterErrorCode, BlobRef, ClientMessage, FrameError, PortablePath,
    RequestId, ServerEvent, ServerMessage, read_message, write_message,
};
use inferspec_schema::{BlobDigest, FixtureId};
use processkit::{
    Command, Error as ProcessError, Mechanism, OutputBufferPolicy, OverflowMode, ProcessGroup,
    ProcessGroupOptions, Stdin,
};
use thiserror::Error;

mod replay;

pub use replay::{
    AllowlistMiss, ReviewedAdapterAllowlist, ReviewedExecutionFailure, execute_reviewed,
};

const HANDSHAKE_REQUEST: &str = "handshake";
const EXECUTE_REQUEST: &str = "execute";
const FIXTURE_DIRECTORY: &str = "fixture";
const BLOB_DIRECTORY: &str = "blobs";
const MONITOR_INTERVAL: Duration = Duration::from_millis(10);
const TEMP_ENTRY_ACCOUNTING_BYTES: u64 = 4 * 1024;
const MAX_TEMP_TREE_DEPTH: usize = 64;

/// Invalid runner-limit configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("runner limits must all be nonzero")]
pub struct LimitError;

/// Validated finite limits for one adapter process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunnerLimits {
    wall_time: Duration,
    stdout_bytes: u64,
    stderr_bytes: u64,
    frame_bytes: u64,
    blob_bytes: u64,
    temp_bytes: u64,
    hard_memory_bytes: Option<NonZeroU64>,
}

impl RunnerLimits {
    /// Constructs a finite runner policy.
    ///
    /// # Errors
    ///
    /// Rejects a zero duration or any zero byte ceiling.
    pub const fn new(
        wall_time: Duration,
        stdout_bytes: u64,
        stderr_bytes: u64,
        frame_bytes: u64,
        blob_bytes: u64,
        temp_bytes: u64,
    ) -> Result<Self, LimitError> {
        if wall_time.is_zero()
            || stdout_bytes == 0
            || stderr_bytes == 0
            || frame_bytes == 0
            || blob_bytes == 0
            || temp_bytes == 0
        {
            return Err(LimitError);
        }
        Ok(Self {
            wall_time,
            stdout_bytes,
            stderr_bytes,
            frame_bytes,
            blob_bytes,
            temp_bytes,
            hard_memory_bytes: None,
        })
    }

    /// Requests a kernel-enforced whole-tree memory ceiling.
    ///
    /// Unsupported or unenforceable requests fail before the child executes.
    #[must_use]
    pub const fn with_hard_memory_limit(mut self, bytes: NonZeroU64) -> Self {
        self.hard_memory_bytes = Some(bytes);
        self
    }
}

/// Invalid adapter executable specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("adapter executable path must be absolute")]
pub struct ProgramError;

/// Absolute adapter executable and immutable argument vector.
#[derive(Clone, PartialEq, Eq)]
pub struct AdapterProgram {
    executable: PathBuf,
    arguments: Vec<OsString>,
    cpu_thread_count: Option<NonZeroUsize>,
}

impl fmt::Debug for AdapterProgram {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdapterProgram")
            .field("executable", &"<redacted>")
            .field("argument_count", &self.arguments.len())
            .field(
                "cpu_thread_count_is_fixed",
                &self.cpu_thread_count.is_some(),
            )
            .finish()
    }
}

impl AdapterProgram {
    /// Constructs a shell-free adapter invocation.
    ///
    /// # Errors
    ///
    /// Rejects relative executable paths. The executable is never looked up on
    /// `PATH`; existence and execute permission are reported as spawn failures.
    pub fn new<I, S>(executable: PathBuf, arguments: I) -> Result<Self, ProgramError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        if !executable.is_absolute() {
            return Err(ProgramError);
        }
        Ok(Self {
            executable,
            arguments: arguments
                .into_iter()
                .map(|argument| argument.as_ref().to_os_string())
                .collect(),
            cpu_thread_count: None,
        })
    }

    /// Fixes both supported CPU thread-pool controls for the child process.
    ///
    /// The runner still clears the parent environment. This narrow control
    /// supplies only `RAYON_NUM_THREADS` and `CANDLE_NUM_THREADS`.
    #[must_use]
    pub const fn with_cpu_thread_count(mut self, count: NonZeroUsize) -> Self {
        self.cpu_thread_count = Some(count);
        self
    }

    /// Returns the absolute executable path (crate-local).
    #[must_use]
    pub(crate) fn executable_path(&self) -> &std::path::Path {
        &self.executable
    }

    /// Returns the argument vector (crate-local).
    #[must_use]
    pub(crate) fn arguments(&self) -> &[std::ffi::OsString] {
        &self.arguments
    }
}

/// Output channel whose finite ceiling was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStream {
    /// Raw framed standard output.
    Stdout,
    /// Diagnostic standard error.
    Stderr,
    /// One declared control-frame payload.
    ControlFrame,
}

/// Containment policy that the host could not enforce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentLimit {
    /// Kernel-backed whole-process-tree containment.
    ProcessTree,
    /// Kernel-backed whole-tree memory ceiling.
    Memory,
}

/// Kernel mechanism that contained the adapter process tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentMechanism {
    /// Windows Job Object with kill-on-close.
    JobObject,
    /// Linux cgroup v2.
    CgroupV2,
    /// POSIX process group. A descendant that calls `setsid` can escape it.
    ProcessGroup,
}

/// Stable runner failure classification.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RunFailure {
    /// The adapter could not be started.
    #[error("adapter spawn failed")]
    Spawn,
    /// A requested containment property was unavailable before execution.
    #[error("requested containment is unavailable")]
    ContainmentUnavailable {
        /// Unenforced property.
        limit: ContainmentLimit,
    },
    /// The wall-clock deadline killed the adapter tree.
    #[error("adapter timed out")]
    Timeout,
    /// A bounded output channel exceeded its ceiling.
    #[error("adapter output exceeded its limit")]
    OutputLimit {
        /// Channel that exceeded its ceiling.
        stream: OutputStream,
    },
    /// The runner-owned temporary area exceeded its ceiling.
    #[error("adapter temporary area exceeded its limit")]
    TempLimit,
    /// Temporary-area preparation or monitoring failed.
    #[error("runner temporary area failed")]
    Temp,
    /// The supplied fixture no longer matches its verified identity.
    #[error("verified fixture changed before execution")]
    Fixture,
    /// The process exited unsuccessfully or was killed by a non-timeout signal.
    #[error("adapter crashed")]
    Crash {
        /// Platform exit code when available.
        code: Option<i32>,
        /// Unix signal number when available.
        signal: Option<i32>,
    },
    /// Framing, canonical JSON, handshake, or event sequencing was invalid.
    #[error("adapter returned malformed protocol output")]
    Malformed,
    /// The adapter ended after a valid nonterminal protocol prefix.
    #[error("adapter returned a partial result")]
    Partial,
    /// The adapter returned a typed terminal error.
    #[error("adapter returned a typed error")]
    Adapter {
        /// Stable adapter error code. Free-form adapter text is not re-exposed.
        code: AdapterErrorCode,
    },
    /// Blob output exceeded its aggregate ceiling or failed verification.
    #[error("adapter blob output failed verification or exceeded its limit")]
    Blob,
    /// The private run directory could not be removed.
    #[error("runner cleanup failed")]
    Cleanup,
}

/// Successful protocol execution captured before private-directory cleanup.
#[derive(Clone, PartialEq, Eq)]
pub struct RunSuccess {
    fixture_id: FixtureId,
    containment: ContainmentMechanism,
    handshake: ServerMessage,
    events: Vec<ServerMessage>,
    blobs: BTreeMap<String, Vec<u8>>,
}

impl fmt::Debug for RunSuccess {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunSuccess")
            .field("fixture_id", &self.fixture_id)
            .field("containment", &self.containment)
            .field("handshake", &self.handshake)
            .field("events", &self.events)
            .field("blob_count", &self.blobs.len())
            .finish()
    }
}

impl RunSuccess {
    /// Returns the identity of the verified private fixture copy.
    #[must_use]
    pub const fn fixture_id(&self) -> FixtureId {
        self.fixture_id
    }

    /// Returns the actual process-tree containment mechanism used for this run.
    #[must_use]
    pub const fn containment(&self) -> ContainmentMechanism {
        self.containment
    }

    /// Returns the validated handshake response.
    #[must_use]
    pub const fn handshake(&self) -> &ServerMessage {
        &self.handshake
    }

    /// Returns the complete, monotonically validated execution event stream.
    #[must_use]
    pub fn events(&self) -> &[ServerMessage] {
        &self.events
    }

    /// Returns verified blob bytes keyed by canonical portable path.
    #[must_use]
    pub const fn blobs(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.blobs
    }

    /// Returns verified bytes for a protocol blob reference.
    #[must_use]
    pub fn blob(&self, reference: &BlobRef) -> Option<&[u8]> {
        self.blobs.get(reference.path().as_str()).map(Vec::as_slice)
    }
}

/// Executes one fixture in a private, bounded subprocess area.
#[derive(Debug, Clone, Copy)]
pub struct Runner {
    limits: RunnerLimits,
}

impl Runner {
    /// Constructs a runner from a validated finite policy.
    #[must_use]
    pub const fn new(limits: RunnerLimits) -> Self {
        Self { limits }
    }

    /// Executes one fixture with a fresh adapter process and private directory.
    ///
    /// The child receives no parent environment on Unix. Windows receives only
    /// `SYSTEMROOT`, which is required by the platform loader. This function
    /// provides process-tree containment and finite resource ceilings, not a
    /// network or filesystem sandbox.
    ///
    /// # Errors
    ///
    /// Returns a stable [`RunFailure`] for every pre-execution, containment,
    /// process, protocol, blob, and cleanup failure.
    pub fn execute(
        &self,
        program: &AdapterProgram,
        fixture: &FixtureBundle,
    ) -> Result<RunSuccess, RunFailure> {
        if tokio::runtime::Handle::try_current().is_ok() {
            return thread::scope(|scope| {
                thread::Builder::new()
                    .name("inferspec-runner-sync".to_owned())
                    .spawn_scoped(scope, || self.execute_sync(program, fixture))
                    .map_err(|_| RunFailure::Spawn)?
                    .join()
                    .map_err(|_| RunFailure::Spawn)?
            });
        }
        self.execute_sync(program, fixture)
    }

    fn execute_sync(
        &self,
        program: &AdapterProgram,
        fixture: &FixtureBundle,
    ) -> Result<RunSuccess, RunFailure> {
        let run_directory = tempfile::Builder::new()
            .prefix("inferspec-run-")
            .tempdir()
            .map_err(|_| RunFailure::Temp)?;
        let result = self.execute_in(program, fixture, run_directory.path());
        finish_run(result, || run_directory.close())
    }

    fn execute_in(
        &self,
        program: &AdapterProgram,
        fixture: &FixtureBundle,
        run_directory: &Path,
    ) -> Result<RunSuccess, RunFailure> {
        let fixture_copy = run_directory.join(FIXTURE_DIRECTORY);
        copy_tree(fixture.path(), &fixture_copy, self.limits.temp_bytes)?;
        let copied_fixture = FixtureBundle::open(&fixture_copy).map_err(|_| RunFailure::Fixture)?;
        if copied_fixture.id() != fixture.id() {
            return Err(RunFailure::Fixture);
        }
        let fixture_id = copied_fixture.id();
        fs::create_dir(run_directory.join(BLOB_DIRECTORY)).map_err(|_| RunFailure::Temp)?;
        directory_usage(run_directory, self.limits.temp_bytes, None).map_err(tree_scan_failure)?;

        let group = Arc::new(create_group(self.limits.hard_memory_bytes)?);
        let containment = containment_mechanism(group.mechanism())?;
        let input = protocol_input(self.limits.frame_bytes)?;
        let capture_limit = usize_limit(self.limits.stdout_bytes.max(self.limits.stderr_bytes));
        let policy = OutputBufferPolicy::bounded(usize::MAX)
            .with_max_bytes(capture_limit)
            .with_overflow(OverflowMode::Error);
        let command = Command::new(&program.executable)
            .args(&program.arguments)
            .current_dir(run_directory)
            .env_clear()
            .env("TMPDIR", run_directory)
            .env("TMP", run_directory)
            .env("TEMP", run_directory)
            .stdin(Stdin::from_bytes(input))
            .timeout(self.limits.wall_time)
            .output_buffer(policy);
        let command = apply_cpu_thread_count(command, program.cpu_thread_count);
        #[cfg(windows)]
        let command = command.inherit_env(["SYSTEMROOT"]);

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|_| RunFailure::Spawn)?;
        let monitor = TempMonitor::start(
            run_directory.to_path_buf(),
            self.limits.temp_bytes,
            Arc::clone(&group),
        )?;
        let output = runtime.block_on(async {
            let process = group.start(&command).await?;
            process.output_bytes().await
        });
        let teardown = group.kill_all();
        let monitor_result = monitor.stop();
        let final_usage = directory_usage(run_directory, self.limits.temp_bytes, None);
        if monitor_result == MonitorResult::Limit
            || matches!(&final_usage, Err(TreeScanError::Limit))
        {
            return Err(RunFailure::TempLimit);
        }
        if monitor_result == MonitorResult::Io {
            return Err(RunFailure::Temp);
        }
        final_usage.map_err(tree_scan_failure)?;
        if teardown.is_err() {
            return Err(RunFailure::ContainmentUnavailable {
                limit: ContainmentLimit::ProcessTree,
            });
        }

        let output = output.map_err(|error| classify_process_error(&error))?;
        if output.timed_out() {
            return Err(RunFailure::Timeout);
        }
        if !output.is_success() {
            return Err(RunFailure::Crash {
                code: output.code(),
                signal: output.signal(),
            });
        }
        if u64::try_from(output.stdout().len()).unwrap_or(u64::MAX) > self.limits.stdout_bytes {
            return Err(RunFailure::OutputLimit {
                stream: OutputStream::Stdout,
            });
        }
        if u64::try_from(output.stderr().len()).unwrap_or(u64::MAX) > self.limits.stderr_bytes {
            return Err(RunFailure::OutputLimit {
                stream: OutputStream::Stderr,
            });
        }

        let (handshake, events) = parse_output(output.stdout(), self.limits.frame_bytes)?;
        if directory_payload_size(&run_directory.join(BLOB_DIRECTORY))
            .map_err(|_| RunFailure::Blob)?
            > self.limits.blob_bytes
        {
            return Err(RunFailure::Blob);
        }
        let blobs = capture_blobs(run_directory, &events, self.limits.blob_bytes)?;
        Ok(RunSuccess {
            fixture_id,
            containment,
            handshake,
            events,
            blobs,
        })
    }
}

fn apply_cpu_thread_count(command: Command, count: Option<NonZeroUsize>) -> Command {
    if let Some(count) = count {
        let value = count.get().to_string();
        command
            .env("RAYON_NUM_THREADS", &value)
            .env("CANDLE_NUM_THREADS", value)
    } else {
        command
    }
}

fn finish_run<T>(
    result: Result<T, RunFailure>,
    cleanup: impl FnOnce() -> std::io::Result<()>,
) -> Result<T, RunFailure> {
    cleanup().map_err(|_| RunFailure::Cleanup)?;
    result
}

fn create_group(memory: Option<NonZeroU64>) -> Result<ProcessGroup, RunFailure> {
    let options = memory.map_or_else(ProcessGroupOptions::default, |bytes| {
        ProcessGroupOptions::default().max_memory(bytes.get())
    });
    ProcessGroup::with_options(options).map_err(|error| RunFailure::ContainmentUnavailable {
        limit: if error.limit_kind().is_some() || memory.is_some() {
            ContainmentLimit::Memory
        } else {
            ContainmentLimit::ProcessTree
        },
    })
}

fn protocol_input(frame_limit: u64) -> Result<Vec<u8>, RunFailure> {
    let frame_limit = u32_limit(frame_limit);
    let mut input = Vec::new();
    write_message(
        &mut input,
        &ClientMessage::handshake(RequestId::new(HANDSHAKE_REQUEST).expect("constant request ID")),
        frame_limit,
    )
    .map_err(|_| RunFailure::OutputLimit {
        stream: OutputStream::ControlFrame,
    })?;
    write_message(
        &mut input,
        &ClientMessage::execute(
            RequestId::new(EXECUTE_REQUEST).expect("constant request ID"),
            PortablePath::new(FIXTURE_DIRECTORY).expect("constant portable path"),
            PortablePath::new(BLOB_DIRECTORY).expect("constant portable path"),
        ),
        frame_limit,
    )
    .map_err(|_| RunFailure::OutputLimit {
        stream: OutputStream::ControlFrame,
    })?;
    Ok(input)
}

fn parse_output(
    bytes: &[u8],
    frame_limit: u64,
) -> Result<(ServerMessage, Vec<ServerMessage>), RunFailure> {
    let mut input = Cursor::new(bytes);
    let first = read_server(&mut input, frame_limit)?.ok_or(RunFailure::Partial)?;
    match &first {
        ServerMessage::Handshake {
            protocol_version,
            request_id,
            ..
        } if *protocol_version == ADAPTER_PROTOCOL_VERSION
            && request_id.as_str() == HANDSHAKE_REQUEST => {}
        _ => return Err(RunFailure::Malformed),
    }

    let request = RequestId::new(EXECUTE_REQUEST).expect("constant request ID");
    let mut state = ServerEvent::new(request);
    let mut events = Vec::new();
    loop {
        let Some(message) = read_server(&mut input, frame_limit)? else {
            return Err(RunFailure::Partial);
        };
        state.accept(&message).map_err(|_| RunFailure::Malformed)?;
        let terminal = message.is_terminal();
        if let ServerMessage::Error { code, .. } = message {
            if read_server(&mut input, frame_limit)?.is_some() {
                return Err(RunFailure::Malformed);
            }
            return Err(RunFailure::Adapter { code });
        }
        events.push(message);
        if terminal {
            if read_server(&mut input, frame_limit)?.is_some() {
                return Err(RunFailure::Malformed);
            }
            return Ok((first, events));
        }
    }
}

fn read_server(
    input: &mut Cursor<&[u8]>,
    frame_limit: u64,
) -> Result<Option<ServerMessage>, RunFailure> {
    read_message(input, u32_limit(frame_limit)).map_err(|error| match error {
        FrameError::FrameTooLarge { .. } => RunFailure::OutputLimit {
            stream: OutputStream::ControlFrame,
        },
        _ => RunFailure::Malformed,
    })
}

fn capture_blobs(
    run_directory: &Path,
    events: &[ServerMessage],
    limit: u64,
) -> Result<BTreeMap<String, Vec<u8>>, RunFailure> {
    let mut references = BTreeMap::new();
    for event in events {
        let reference = match event {
            ServerMessage::Observation { values, .. } => values,
            ServerMessage::Complete { token_ids, .. } => token_ids,
            ServerMessage::Handshake { .. } | ServerMessage::Error { .. } => {
                return Err(RunFailure::Malformed);
            }
        };
        let path = reference.path().as_str();
        if !path.starts_with("blobs/") {
            return Err(RunFailure::Blob);
        }
        if let Some(existing) = references.insert(path.to_owned(), reference)
            && existing != reference
        {
            return Err(RunFailure::Blob);
        }
    }

    let mut total = 0_u64;
    let mut blobs = BTreeMap::new();
    for (path, reference) in references {
        let host_path = confined_regular_file(run_directory, reference.path())?;
        let metadata = fs::symlink_metadata(&host_path).map_err(|_| RunFailure::Blob)?;
        let length = metadata.len();
        total = total.checked_add(length).ok_or(RunFailure::Blob)?;
        if total > limit || length != reference.byte_length() {
            return Err(RunFailure::Blob);
        }
        let bytes = fs::read(&host_path).map_err(|_| RunFailure::Blob)?;
        if BlobDigest::digest(&bytes) != reference.digest() {
            return Err(RunFailure::Blob);
        }
        blobs.insert(path, bytes);
    }
    Ok(blobs)
}

fn confined_regular_file(root: &Path, path: &PortablePath) -> Result<PathBuf, RunFailure> {
    let mut current = root.to_path_buf();
    let components = path.as_str().split('/').collect::<Vec<_>>();
    for (index, component) in components.iter().enumerate() {
        current.push(component);
        let metadata = fs::symlink_metadata(&current).map_err(|_| RunFailure::Blob)?;
        if metadata.file_type().is_symlink()
            || (index + 1 == components.len() && !metadata.file_type().is_file())
            || (index + 1 != components.len() && !metadata.file_type().is_dir())
        {
            return Err(RunFailure::Blob);
        }
    }
    Ok(current)
}

fn containment_mechanism(mechanism: Mechanism) -> Result<ContainmentMechanism, RunFailure> {
    match mechanism {
        Mechanism::JobObject => Ok(ContainmentMechanism::JobObject),
        Mechanism::CgroupV2 => Ok(ContainmentMechanism::CgroupV2),
        Mechanism::ProcessGroup => Ok(ContainmentMechanism::ProcessGroup),
        _ => Err(RunFailure::ContainmentUnavailable {
            limit: ContainmentLimit::ProcessTree,
        }),
    }
}

fn classify_process_error(error: &ProcessError) -> RunFailure {
    match error {
        ProcessError::OutputTooLarge { total_lines, .. } => RunFailure::OutputLimit {
            stream: if *total_lines == 0 {
                OutputStream::Stdout
            } else {
                OutputStream::Stderr
            },
        },
        ProcessError::NotFound { .. } | ProcessError::Spawn { .. } => RunFailure::Spawn,
        ProcessError::ResourceLimit { .. } => RunFailure::ContainmentUnavailable {
            limit: ContainmentLimit::Memory,
        },
        _ => RunFailure::Crash {
            code: None,
            signal: None,
        },
    }
}

fn copy_tree(source: &Path, destination: &Path, limit: u64) -> Result<(), RunFailure> {
    let metadata = fs::symlink_metadata(source).map_err(|_| RunFailure::Temp)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(RunFailure::Temp);
    }
    let mut budget = TempBudget::new(limit);
    copy_tree_accumulated(source, destination, 0, &mut budget)
}

fn copy_tree_accumulated(
    source: &Path,
    destination: &Path,
    depth: usize,
    budget: &mut TempBudget,
) -> Result<(), RunFailure> {
    if depth > MAX_TEMP_TREE_DEPTH {
        return Err(RunFailure::TempLimit);
    }
    fs::create_dir(destination).map_err(|_| RunFailure::Temp)?;
    let mut entries = Vec::new();
    for entry in fs::read_dir(source).map_err(|_| RunFailure::Temp)? {
        budget.charge_entry()?;
        entries.push(entry.map_err(|_| RunFailure::Temp)?);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let kind = entry.file_type().map_err(|_| RunFailure::Temp)?;
        let target = destination.join(entry.file_name());
        if kind.is_dir() {
            copy_tree_accumulated(&entry.path(), &target, depth + 1, budget)?;
        } else if kind.is_file() {
            budget.charge_file(entry.metadata().map_err(|_| RunFailure::Temp)?.len())?;
            fs::copy(entry.path(), target).map_err(|_| RunFailure::Temp)?;
        } else {
            return Err(RunFailure::Temp);
        }
    }
    Ok(())
}

#[derive(Debug)]
struct TempBudget {
    used: u64,
    entries: u64,
    limit: u64,
    entry_limit: u64,
    entry_charge: u64,
}

impl TempBudget {
    const fn new(limit: u64) -> Self {
        Self {
            used: 0,
            entries: 0,
            limit,
            entry_limit: limit.div_ceil(TEMP_ENTRY_ACCOUNTING_BYTES),
            entry_charge: if limit < TEMP_ENTRY_ACCOUNTING_BYTES {
                limit
            } else {
                TEMP_ENTRY_ACCOUNTING_BYTES
            },
        }
    }

    fn charge_entry(&mut self) -> Result<(), RunFailure> {
        self.entries = self.entries.checked_add(1).ok_or(RunFailure::TempLimit)?;
        if self.entries > self.entry_limit {
            return Err(RunFailure::TempLimit);
        }
        self.used = self
            .used
            .checked_add(self.entry_charge)
            .ok_or(RunFailure::TempLimit)?;
        self.check_limit()
    }

    fn charge_file(&mut self, length: u64) -> Result<(), RunFailure> {
        self.used = self
            .used
            .checked_add(length.saturating_sub(self.entry_charge))
            .ok_or(RunFailure::TempLimit)?;
        self.check_limit()
    }

    fn check_limit(&self) -> Result<(), RunFailure> {
        (self.used <= self.limit)
            .then_some(())
            .ok_or(RunFailure::TempLimit)
    }
}

#[derive(Debug, Clone, Copy)]
enum TreeScanError {
    Io,
    Limit,
    Cancelled,
}

fn directory_usage(
    root: &Path,
    limit: u64,
    stop: Option<&AtomicBool>,
) -> Result<u64, TreeScanError> {
    let mut budget = TempBudget::new(limit);
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    while let Some((directory, depth)) = pending.pop() {
        if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(TreeScanError::Cancelled);
        }
        if depth > MAX_TEMP_TREE_DEPTH {
            return Err(TreeScanError::Limit);
        }
        for entry in fs::read_dir(directory).map_err(|_| TreeScanError::Io)? {
            if stop.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(TreeScanError::Cancelled);
            }
            let entry = entry.map_err(|_| TreeScanError::Io)?;
            budget.charge_entry().map_err(|_| TreeScanError::Limit)?;
            let kind = entry.file_type().map_err(|_| TreeScanError::Io)?;
            if kind.is_dir() {
                pending.push((entry.path(), depth + 1));
            } else if kind.is_file() {
                budget
                    .charge_file(entry.metadata().map_err(|_| TreeScanError::Io)?.len())
                    .map_err(|_| TreeScanError::Limit)?;
            } else {
                return Err(TreeScanError::Io);
            }
        }
    }
    Ok(budget.used)
}

fn directory_payload_size(root: &Path) -> std::io::Result<u64> {
    let mut total = 0_u64;
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(directory)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                total = total
                    .checked_add(entry.metadata()?.len())
                    .ok_or_else(|| std::io::Error::other("directory size overflow"))?;
            } else {
                return Err(std::io::Error::other("nonregular run-directory entry"));
            }
        }
    }
    Ok(total)
}

const fn tree_scan_failure(error: TreeScanError) -> RunFailure {
    match error {
        TreeScanError::Limit => RunFailure::TempLimit,
        TreeScanError::Io | TreeScanError::Cancelled => RunFailure::Temp,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use inferspec_protocol::{
        BlobRef, DType, Layout, PortablePath, RequestId, ServerMessage, StorageKind,
    };
    use inferspec_schema::BlobDigest;

    use super::{RunFailure, capture_blobs, directory_payload_size, finish_run};

    #[test]
    fn cleanup_failure_is_typed_and_overrides_the_run_outcome() {
        for result in [Ok(()), Err(RunFailure::Malformed)] {
            assert_eq!(
                finish_run(result, || Err(std::io::Error::other(
                    "injected cleanup failure"
                ))),
                Err(RunFailure::Cleanup)
            );
        }
    }

    #[test]
    fn duplicate_blob_paths_require_identical_metadata() {
        let blob = |bytes: &[u8]| {
            BlobRef::new(
                BlobDigest::digest(bytes),
                8,
                DType::F64,
                vec![1],
                Layout::RowMajor,
                StorageKind::File,
                PortablePath::new("blobs/shared.f64le").unwrap(),
            )
            .unwrap()
        };
        let events = [
            ServerMessage::observation(
                RequestId::new("execute").unwrap(),
                0,
                "logits",
                0,
                blob(&0_f64.to_le_bytes()),
            ),
            ServerMessage::observation(
                RequestId::new("execute").unwrap(),
                1,
                "filtered_logits",
                0,
                blob(&1_f64.to_le_bytes()),
            ),
        ];
        let run_directory = tempfile::tempdir().unwrap();
        assert_eq!(
            capture_blobs(run_directory.path(), &events, 16),
            Err(RunFailure::Blob)
        );
    }

    #[test]
    fn blob_payload_accounting_counts_bytes_without_entry_overhead() {
        let root = tempfile::tempdir().unwrap();
        fs::create_dir(root.path().join("nested")).unwrap();
        fs::write(root.path().join("first"), b"1234").unwrap();
        fs::write(root.path().join("nested/second"), b"56789").unwrap();
        assert_eq!(directory_payload_size(root.path()).unwrap(), 9);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MonitorResult {
    Clean,
    Limit,
    Io,
}

struct TempMonitor {
    stop: Arc<AtomicBool>,
    result: Arc<AtomicU8>,
    thread: thread::JoinHandle<()>,
}

impl TempMonitor {
    fn start(root: PathBuf, limit: u64, group: Arc<ProcessGroup>) -> Result<Self, RunFailure> {
        let stop = Arc::new(AtomicBool::new(false));
        let result = Arc::new(AtomicU8::new(0));
        let stop_for_thread = Arc::clone(&stop);
        let result_for_thread = Arc::clone(&result);
        let thread = thread::Builder::new()
            .name("inferspec-temp-monitor".to_owned())
            .spawn(move || {
                let mut consecutive_errors = 0_u8;
                while !stop_for_thread.load(Ordering::Acquire) {
                    match directory_usage(&root, limit, Some(&stop_for_thread)) {
                        Err(TreeScanError::Limit) => {
                            result_for_thread.store(1, Ordering::Release);
                            let _ = group.kill_all();
                            return;
                        }
                        Err(TreeScanError::Cancelled) => return,
                        Err(TreeScanError::Io) => {
                            consecutive_errors = consecutive_errors.saturating_add(1);
                            if consecutive_errors >= 3 {
                                result_for_thread.store(2, Ordering::Release);
                                let _ = group.kill_all();
                                return;
                            }
                            thread::sleep(MONITOR_INTERVAL);
                        }
                        Ok(_) => {
                            consecutive_errors = 0;
                            thread::sleep(MONITOR_INTERVAL);
                        }
                    }
                }
            })
            .map_err(|_| RunFailure::Temp)?;
        Ok(Self {
            stop,
            result,
            thread,
        })
    }

    fn stop(self) -> MonitorResult {
        self.stop.store(true, Ordering::Release);
        let joined = self.thread.join();
        if joined.is_err() {
            return MonitorResult::Io;
        }
        match self.result.load(Ordering::Acquire) {
            0 => MonitorResult::Clean,
            1 => MonitorResult::Limit,
            _ => MonitorResult::Io,
        }
    }
}

fn u32_limit(value: u64) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn usize_limit(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}
