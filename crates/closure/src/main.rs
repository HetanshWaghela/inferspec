//! Launcher-side closure resolution entry point.
//!
//! Prints one canonical JSON object describing the resolved closure of the
//! subject path given as the only argument. The output carries opaque
//! digests, component kinds, statuses, and the format — never a path. It is
//! evidence data for the launcher-owned collector; it grants no authority
//! and never executes the subject.

use std::process::ExitCode;

#[derive(serde::Serialize)]
struct ComponentReport {
    kind: inferspec_provenance::ClosureComponentKind,
    status: inferspec_provenance::ClosureStatus,
    identity: String,
}

#[derive(serde::Serialize)]
struct ClosureReport {
    format: inferspec_provenance::ClosureManifestFormat,
    components: Vec<ComponentReport>,
    error: Option<String>,
}

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    let Some(subject) = arguments.next() else {
        eprintln!("closure-resolve: exactly one subject path argument is required");
        return ExitCode::from(2);
    };
    if arguments.next().is_some() {
        eprintln!("closure-resolve: exactly one subject path argument is required");
        return ExitCode::from(2);
    }

    let resolved =
        inferspec_closure::AppleDyldV0Resolver::new(std::path::Path::new(&subject)).resolve();
    let report = match resolved {
        Ok(resolved) => ClosureReport {
            format: inferspec_provenance::ClosureManifestFormat::AppleDyldV0,
            components: resolved
                .report_rows()
                .into_iter()
                .map(|(kind, status, identity)| ComponentReport {
                    kind,
                    status,
                    identity,
                })
                .collect(),
            error: None,
        },
        Err(error) => ClosureReport {
            format: inferspec_provenance::ClosureManifestFormat::AppleDyldV0,
            components: Vec::new(),
            error: Some(error.to_string()),
        },
    };

    match serde_json::to_string(&report) {
        Ok(text) => {
            println!("{text}");
            if report.error.is_some() {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(_) => ExitCode::FAILURE,
    }
}
