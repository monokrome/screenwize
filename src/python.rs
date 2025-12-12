//! Python backend interface - spawns Python for training-related tasks

use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result};

/// Find the Python executable (checks venv first, then system)
pub fn find_python() -> Result<String> {
    // Check for venv Python first (relative to current working directory)
    let venv_paths = if cfg!(windows) {
        vec![".venv\\Scripts\\python.exe", ".venv/Scripts/python.exe", "venv\\Scripts\\python.exe"]
    } else {
        vec![".venv/bin/python", "venv/bin/python"]
    };

    for venv_path in &venv_paths {
        let path = std::path::Path::new(venv_path);
        if path.exists() {
            return Ok(venv_path.to_string());
        }
    }

    // Fall back to system Python
    let system_cmds = if cfg!(windows) {
        vec!["python", "py", "python3"]
    } else {
        vec!["python3", "python"]
    };

    for cmd in &system_cmds {
        if Command::new(cmd)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return Ok(cmd.to_string());
        }
    }

    anyhow::bail!("Python not found. Create a venv with: python -m venv .venv")
}

/// Run a Python module command
fn run_python_module(args: &[&str]) -> Result<()> {
    let python = find_python()?;

    let status = Command::new(&python)
        .arg("-m")
        .arg("screenwize.cli")
        .args(args)
        .env("PYTHONIOENCODING", "utf-8")  // Fix Windows emoji output issues
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("Failed to spawn Python process")?;

    if !status.success() {
        anyhow::bail!("Python command failed with exit code: {:?}", status.code());
    }

    Ok(())
}

/// Train a model on labeled data
pub fn run_train(
    data: &Path,
    output: &Path,
    epochs: u32,
    batch_size: u32,
    lr: f32,
    gpu: bool,
    multi_label: bool,
) -> Result<()> {
    let epochs_str = epochs.to_string();
    let batch_str = batch_size.to_string();
    let lr_str = lr.to_string();

    let mut args = vec![
        "train",
        "-d", data.to_str().unwrap(),
        "-o", output.to_str().unwrap(),
        "--epochs", &epochs_str,
        "--batch-size", &batch_str,
        "--lr", &lr_str,
    ];

    if gpu {
        args.push("--gpu");
    }
    if multi_label {
        args.push("--multi-label");
    }

    run_python_module(&args)
}

/// Export model to ONNX
pub fn run_export(model: &Path, output: &Path) -> Result<()> {
    run_python_module(&[
        "export",
        "-m", model.to_str().unwrap(),
        "-o", output.to_str().unwrap(),
    ])
}

/// Extract frames from videos
pub fn run_extract(
    videos: &[std::path::PathBuf],
    output: &Path,
    fps: f32,
    resize: Option<u32>,
) -> Result<()> {
    let fps_str = fps.to_string();
    let resize_str = resize.map(|r| r.to_string());

    let mut args = vec!["extract"];

    // Add video paths
    let video_strs: Vec<&str> = videos.iter().map(|v| v.to_str().unwrap()).collect();
    args.extend(video_strs.iter());

    args.push("-o");
    args.push(output.to_str().unwrap());
    args.push("--fps");
    args.push(&fps_str);

    if let Some(ref r) = resize_str {
        args.push("--resize");
        args.push(r);
    }

    run_python_module(&args)
}

/// Interactive labeling
pub fn run_label(frames: &Path, output: &Path, labels: &[String]) -> Result<()> {
    let mut args = vec![
        "label",
        "-f", frames.to_str().unwrap(),
        "-o", output.to_str().unwrap(),
    ];

    if !labels.is_empty() {
        args.push("-l");
        for label in labels {
            args.push(label);
        }
    }

    run_python_module(&args)
}

/// Review existing labels
pub fn run_review(data: &Path, labels: &[String]) -> Result<()> {
    let mut args = vec![
        "review",
        "-d", data.to_str().unwrap(),
    ];

    if !labels.is_empty() {
        args.push("-l");
        for label in labels {
            args.push(label);
        }
    }

    run_python_module(&args)
}

/// Watch mode (Python-based, for compatibility)
pub fn run_watch(model: &Path, fps: f32, threshold: f32, gpu: bool, show: bool) -> Result<()> {
    let fps_str = fps.to_string();
    let threshold_str = threshold.to_string();

    let mut args = vec![
        "watch",
        "-m", model.to_str().unwrap(),
        "--fps", &fps_str,
        "--threshold", &threshold_str,
    ];

    if gpu {
        args.push("--gpu");
    }
    if show {
        args.push("--show");
    }

    run_python_module(&args)
}

/// Spawn the training daemon (used internally by overlay)
pub fn spawn_daemon(
    model: &Path,
    data: &Path,
    host: &str,
    port: u16,
    retrain_every: u32,
    gpu: bool,
) -> Result<std::process::Child> {
    let python = find_python()?;

    let port_str = port.to_string();
    let retrain_str = retrain_every.to_string();

    let mut cmd = Command::new(&python);
    cmd.arg("-m")
        .arg("screenwize.cli")
        .arg("daemon")
        .arg("-m").arg(model)
        .arg("-d").arg(data)
        .arg("--host").arg(host)
        .arg("--port").arg(&port_str)
        .arg("--retrain-every").arg(&retrain_str);

    if gpu {
        cmd.arg("--gpu");
    }

    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let child = cmd.spawn().context("Failed to spawn Python daemon")?;

    Ok(child)
}
