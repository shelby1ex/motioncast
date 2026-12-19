//! MotionCast command-line interface.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser, Debug)]
#[command(
    name = "motioncast",
    version,
    about = "MotionCast: native Rust video-to-rig pipeline (port of MOV2RIG)",
    long_about = "MotionCast turns a full-body motion video into a solved motion capture and a 3D robot rig.\n\nThis is the native Rust port. Pose model rewriting is available now; video pipeline stages are still being ported from the Python reference in scripts/."
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Rewrite a MediaPipe TFLite model into a tract-compatible TFLite FlatBuffer.
    RewriteModel {
        /// Input .tflite model (for example pose_detection.tflite).
        input: PathBuf,
        /// Output path for the rewritten .tflite model.
        output: PathBuf,
    },
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::RewriteModel { input, output } => {
            let data = fs::read(&input).with_context(|| format!("reading {}", input.display()))?;
            if data.starts_with(b"PK") {
                bail!(
                    "{} is a zip/wheel; extract the .tflite model first",
                    input.display()
                );
            }
            let rewritten = motioncast_core::pose::rewrite_tflite(&data)
                .with_context(|| format!("rewriting {}", input.display()))?;
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&output, &rewritten)
                .with_context(|| format!("writing {}", output.display()))?;
            println!(
                "{} -> {} ({} bytes)",
                input.display(),
                output.display(),
                rewritten.len()
            );
        }
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run(Cli::parse()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}
