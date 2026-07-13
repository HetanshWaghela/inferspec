//! Deliberately hostile subprocess used only by the F-08 acceptance suite.

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::process::Command;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use inferspec_protocol::{
    AdapterErrorCode, BlobRef, DType, Layout, PortablePath, RequestId, ServerMessage, StorageKind,
    write_message,
};
use inferspec_schema::BlobDigest;

const FRAME_LIMIT: u32 = 1024 * 1024;

#[expect(
    clippy::too_many_lines,
    reason = "one explicit match keeps every hostile acceptance behavior inspectable"
)]
fn main() -> ExitCode {
    let mode = env::args().nth(1).unwrap_or_default();
    let mut output = BufWriter::new(io::stdout().lock());
    match mode.as_str() {
        "crash" => ExitCode::from(23),
        "hang" => {
            thread::sleep(Duration::from_secs(60));
            ExitCode::SUCCESS
        }
        "memory-flood" => {
            let marker = env::args().nth(2).unwrap();
            let mut chunks = Vec::new();
            for allocated_mib in 1..=256_u64 {
                chunks.push(vec![0xa5_u8; 1024 * 1024]);
                fs::write(&marker, allocated_mib.to_string()).unwrap();
                std::hint::black_box(&chunks);
            }
            thread::sleep(Duration::from_secs(60));
            ExitCode::SUCCESS
        }
        "spawn-marker" => {
            fs::write(env::args().nth(2).unwrap(), b"spawned").unwrap();
            ExitCode::SUCCESS
        }
        "reference" => inferspec_reference_adapter::serve_stdio(),
        "stdout-flood" => {
            let bytes = vec![b'x'; 4 * 1024 * 1024];
            output.write_all(&bytes).unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "stderr-flood" => {
            let mut error = io::stderr().lock();
            for _ in 0..32_768 {
                error.write_all(b"hostile-stderr-line\n").unwrap();
            }
            error.flush().unwrap();
            ExitCode::SUCCESS
        }
        "oversized-prefix" => {
            output.write_all(&u32::MAX.to_be_bytes()).unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "malformed-frame" => {
            output.write_all(&2_u32.to_be_bytes()).unwrap();
            output.write_all(b"{}").unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "partial" => {
            handshake(&mut output);
            let bytes = 0_f64.to_le_bytes();
            let blob = BlobRef::new(
                BlobDigest::digest(&bytes),
                8,
                DType::F64,
                vec![1],
                Layout::RowMajor,
                StorageKind::File,
                PortablePath::new("blobs/partial.f64le").unwrap(),
            )
            .unwrap();
            write_message(
                &mut output,
                &ServerMessage::observation(
                    RequestId::new("execute").unwrap(),
                    0,
                    "logits",
                    0,
                    blob,
                ),
                FRAME_LIMIT,
            )
            .unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "credential-check" => {
            handshake(&mut output);
            let leaked = [
                "PATH",
                "HOME",
                "USERPROFILE",
                "AWS_ACCESS_KEY_ID",
                "GITHUB_TOKEN",
                "HF_TOKEN",
                "OPENAI_API_KEY",
            ]
            .iter()
            .any(|name| env::var_os(name).is_some());
            let message = if leaked {
                "parent environment leaked"
            } else {
                "credential absent"
            };
            let code = if leaked {
                AdapterErrorCode::Internal
            } else {
                AdapterErrorCode::InvalidRequest
            };
            write_message(
                &mut output,
                &ServerMessage::error(RequestId::new("execute").unwrap(), 0, code, message),
                FRAME_LIMIT,
            )
            .unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "controlled-thread-environment" => {
            handshake(&mut output);
            let credential_leaked = [
                "PATH",
                "HOME",
                "USERPROFILE",
                "AWS_ACCESS_KEY_ID",
                "GITHUB_TOKEN",
                "HF_TOKEN",
                "OPENAI_API_KEY",
            ]
            .iter()
            .any(|name| env::var_os(name).is_some());
            let controlled = env::var_os("RAYON_NUM_THREADS").as_deref()
                == Some(std::ffi::OsStr::new("1"))
                && env::var_os("CANDLE_NUM_THREADS").as_deref() == Some(std::ffi::OsStr::new("1"));
            let (code, message) = if controlled && !credential_leaked {
                (
                    AdapterErrorCode::InvalidRequest,
                    "controlled environment present",
                )
            } else {
                (AdapterErrorCode::Internal, "controlled environment invalid")
            };
            write_message(
                &mut output,
                &ServerMessage::error(RequestId::new("execute").unwrap(), 0, code, message),
                FRAME_LIMIT,
            )
            .unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "adapter-error" => {
            handshake(&mut output);
            write_message(
                &mut output,
                &ServerMessage::error(
                    RequestId::new("execute").unwrap(),
                    0,
                    AdapterErrorCode::InvalidFixture,
                    "seeded adapter error",
                ),
                FRAME_LIMIT,
            )
            .unwrap();
            output.flush().unwrap();
            ExitCode::SUCCESS
        }
        "temp-flood" => {
            if let Some(marker) = env::args().nth(2) {
                fs::write(marker, env::temp_dir().to_string_lossy().as_bytes()).unwrap();
            }
            fs::write(
                env::temp_dir().join("temp-flood.bin"),
                vec![0_u8; 4 * 1024 * 1024],
            )
            .unwrap();
            thread::sleep(Duration::from_secs(60));
            ExitCode::SUCCESS
        }
        "temp-entry-flood" => {
            if let Some(marker) = env::args().nth(2) {
                fs::write(marker, env::temp_dir().to_string_lossy().as_bytes()).unwrap();
            }
            for index in 0..1024_u32 {
                fs::write(env::temp_dir().join(format!("empty-{index}")), []).unwrap();
            }
            thread::sleep(Duration::from_secs(60));
            ExitCode::SUCCESS
        }
        "descendant" => {
            let run_marker = env::args().nth(2).unwrap();
            let heartbeat = env::args().nth(3).unwrap();
            fs::write(
                run_marker,
                env::current_dir().unwrap().to_string_lossy().as_bytes(),
            )
            .unwrap();
            let mut child = Command::new(env::current_exe().unwrap())
                .arg("child-heartbeat")
                .arg(heartbeat)
                .spawn()
                .unwrap();
            thread::sleep(Duration::from_secs(60));
            let _ = child.kill();
            let _ = child.wait();
            ExitCode::SUCCESS
        }
        "child-heartbeat" => {
            let heartbeat = env::args().nth(2).unwrap();
            for counter in 0_u64.. {
                fs::write(&heartbeat, counter.to_string()).unwrap();
                thread::sleep(Duration::from_millis(20));
            }
            unreachable!()
        }
        #[cfg(unix)]
        "symlink-escape" => {
            use std::os::unix::fs::symlink;

            let escape = env::args().nth(2).unwrap();
            fs::remove_dir("blobs").unwrap();
            symlink(escape, "blobs").unwrap();
            thread::sleep(Duration::from_secs(60));
            ExitCode::SUCCESS
        }
        _ => ExitCode::from(64),
    }
}

fn handshake(output: &mut impl Write) {
    write_message(
        output,
        &ServerMessage::reference_handshake(
            RequestId::new("handshake").unwrap(),
            inferspec_protocol::ImplementationId::new("inferspec.hostile-test.v1").unwrap(),
        ),
        FRAME_LIMIT,
    )
    .unwrap();
}
