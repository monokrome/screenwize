//! Screenwize - Real-time screen state classifier with active learning
//!
//! A tool for classifying game states in real-time using machine learning,
//! with support for active learning to improve the model while playing.

mod config;
mod daemon;
mod hotkeys;
mod inference;
mod input;
mod overlay;
mod python;
mod ui;

use config::CategoryConfig;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

/// Default share directory structure
const SHARE_DIR: &str = "share";

/// Get the models directory
fn models_dir() -> PathBuf {
    PathBuf::from(SHARE_DIR).join("models")
}

/// Get the frames directory
fn frames_dir() -> PathBuf {
    PathBuf::from(SHARE_DIR).join("frames")
}

/// Get the datasets directory
fn datasets_dir() -> PathBuf {
    PathBuf::from(SHARE_DIR).join("datasets")
}

/// Get model path for a category
fn model_path(category: &str, ext: &str) -> PathBuf {
    models_dir().join(format!("{}.{}", category, ext))
}

/// Get frames path for a category
fn frames_path(category: &str) -> PathBuf {
    frames_dir().join(category)
}

/// Get dataset path for a category
fn dataset_path(category: &str) -> PathBuf {
    datasets_dir().join(category)
}

#[derive(Parser)]
#[command(name = "screenwize")]
#[command(about = "Real-time screen state classifier with active learning")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run live overlay for real-time inference and training
    Live {
        /// Category name (e.g., destiny2, valorant) - REQUIRED
        /// Uses share/models/{category}.onnx and share/datasets/{category}/
        #[arg(short, long)]
        category: String,

        /// Enable training mode (spawns daemon, enables hotkeys)
        #[arg(short, long)]
        train: bool,

        /// Override model path (default: share/models/{category}.onnx)
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Override data directory (default: share/datasets/{category}/)
        #[arg(short, long)]
        data: Option<PathBuf>,

        /// Force CPU (GPU is default, or set device="cpu" in config)
        #[arg(long)]
        cpu: bool,

        /// Daemon port for IPC
        #[arg(long, default_value = "9998")]
        port: u16,

        /// Target type: "window" (default) or "monitor"
        #[arg(long, default_value = "window")]
        target_type: String,

        /// Target title to match (substring, case-insensitive)
        #[arg(long)]
        target_title: Option<String>,

        /// Target executable to match (substring, case-insensitive, window only)
        #[arg(long)]
        target_exe: Option<String>,
    },

    /// Train a model on labeled data
    Train {
        /// Category name - uses share/datasets/{category}/ and outputs to share/models/{category}.pt
        #[arg(short, long)]
        category: String,

        /// Override data directory (default: share/datasets/{category}/)
        #[arg(short, long)]
        data: Option<PathBuf>,

        /// Override output model path (default: share/models/{category}.pt)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Number of training epochs
        #[arg(long, default_value = "10")]
        epochs: u32,

        /// Batch size
        #[arg(long, default_value = "32")]
        batch_size: u32,

        /// Learning rate
        #[arg(long, default_value = "0.001")]
        lr: f32,

        /// Force CPU for training (GPU is default)
        #[arg(long)]
        cpu: bool,

        /// Multi-label classification mode
        #[arg(long)]
        multi_label: bool,
    },

    /// Export a trained model to ONNX format
    Export {
        /// Category name - converts share/models/{category}.pt to share/models/{category}.onnx
        #[arg(short, long)]
        category: String,

        /// Override input model path
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Override output ONNX path
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Extract frames from video files
    Extract {
        /// Video files to process
        #[arg(required = true)]
        videos: Vec<PathBuf>,

        /// Category name - outputs to share/frames/{category}/
        #[arg(short, long)]
        category: String,

        /// Override output directory
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Frames per second to extract
        #[arg(long, default_value = "1")]
        fps: f32,

        /// Resize frames to NxN
        #[arg(long)]
        resize: Option<u32>,
    },

    /// Interactively label extracted frames
    Label {
        /// Category name - reads from share/frames/{category}/, outputs to share/datasets/{category}/
        #[arg(short, long)]
        category: String,

        /// Override frames directory
        #[arg(short, long)]
        frames: Option<PathBuf>,

        /// Override output directory for labeled data
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Label key bindings (e.g., a=gameplay j=boss)
        #[arg(short = 'L', long)]
        labels: Vec<String>,
    },

    /// Review and edit existing labels
    Review {
        /// Category name - uses share/datasets/{category}/
        #[arg(short, long)]
        category: String,

        /// Override data directory
        #[arg(short, long)]
        data: Option<PathBuf>,

        /// Label key bindings (auto-detected if omitted)
        #[arg(short = 'L', long)]
        labels: Vec<String>,
    },

    /// Run inference on screen (watch mode, no training)
    Watch {
        /// Category name - uses share/models/{category}.onnx
        #[arg(short, long)]
        category: String,

        /// Override model path
        #[arg(short, long)]
        model: Option<PathBuf>,

        /// Inference rate (FPS)
        #[arg(long, default_value = "10")]
        fps: f32,

        /// Confidence threshold
        #[arg(long, default_value = "0.5")]
        threshold: f32,

        /// Force CPU (GPU is default)
        #[arg(long)]
        cpu: bool,

        /// Show captured frame with predictions
        #[arg(long)]
        show: bool,
    },

    /// Initialize the share directory structure
    Init,

    /// Create or show category configuration
    Config {
        /// Category name
        #[arg(short, long)]
        category: String,

        /// Create default config if it doesn't exist
        #[arg(long)]
        create: bool,
    },

    /// Preview UI layout with fake data (no model or training)
    Layout {
        /// Category name - uses etc/{category}.toml for layout config
        #[arg(short, long)]
        category: String,

        /// Simulate check-in prompt being active
        #[arg(long)]
        check_in: bool,

        /// Simulate label hints being shown (as if ALT held)
        #[arg(long)]
        hints: bool,

        /// Simulate a status message
        #[arg(long)]
        status: Option<String>,

        /// Simulate an error message
        #[arg(long)]
        error: Option<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Init => {
            // Create directory structure
            std::fs::create_dir_all(models_dir())?;
            std::fs::create_dir_all(frames_dir())?;
            std::fs::create_dir_all(datasets_dir())?;
            std::fs::create_dir_all("etc")?;
            println!("Created directory structure:");
            println!("  share/models/   - trained models (.pt, .onnx)");
            println!("  share/frames/   - extracted video frames");
            println!("  share/datasets/ - labeled training data");
            println!("  etc/            - category config files");
        }

        Commands::Config { category, create } => {
            let share = PathBuf::from(SHARE_DIR);
            let config_path = CategoryConfig::config_path(&category, &share);

            if create {
                if config_path.exists() {
                    println!("Config already exists: {}", config_path.display());
                    let content = std::fs::read_to_string(&config_path)?;
                    println!("\n{}", content);
                } else {
                    CategoryConfig::create_default(&category, &share)?;
                    let content = std::fs::read_to_string(&config_path)?;
                    println!("\n{}", content);
                }
            } else if config_path.exists() {
                let content = std::fs::read_to_string(&config_path)?;
                println!("{}", content);
            } else {
                println!("No config found for '{}'", category);
                println!("Create one with: screenwize config -c {} --create", category);
            }
        }

        Commands::Live {
            category,
            train,
            model,
            data,
            cpu,
            port,
            target_type,
            target_title,
            target_exe,
        } => {
            let share = PathBuf::from(SHARE_DIR);
            let mut config = CategoryConfig::load(&category, &share);

            let model = model.unwrap_or_else(|| model_path(&category, "onnx"));
            let data = data.unwrap_or_else(|| dataset_path(&category));

            // --cpu flag overrides config (GPU is default)
            let use_gpu = !cpu && config.use_gpu();

            // CLI args override config
            if target_type != "window" {
                config.target.target_type = match target_type.as_str() {
                    "monitor" => config::TargetType::Monitor,
                    _ => config::TargetType::Window,
                };
            }
            if target_title.is_some() {
                config.target.title = target_title;
            }
            if target_exe.is_some() {
                config.target.executable = target_exe;
            }

            println!("Category: {}", category);
            println!("Model: {}", model.display());
            println!("Data: {}", data.display());
            println!("Device: {}", if use_gpu { "GPU" } else { "CPU" });
            println!("Target: {:?}", config.target.target_type);
            if let Some(ref t) = config.target.title {
                println!("  title: {}", t);
            }
            if let Some(ref e) = config.target.executable {
                println!("  executable: {}", e);
            }

            overlay::run(model, train, data, use_gpu, port, config, &category)?;
        }

        Commands::Train {
            category,
            data,
            output,
            epochs,
            batch_size,
            lr,
            cpu,
            multi_label,
        } => {
            let share = PathBuf::from(SHARE_DIR);
            let config = CategoryConfig::load(&category, &share);
            let data = data.unwrap_or_else(|| dataset_path(&category));
            let output = output.unwrap_or_else(|| model_path(&category, "pt"));

            // --cpu flag overrides config (GPU is default)
            let use_gpu = !cpu && config.use_gpu();

            println!("Category: {}", category);
            println!("Data: {}", data.display());
            println!("Output: {}", output.display());
            println!("Device: {}", if use_gpu { "GPU" } else { "CPU" });

            // Ensure output directory exists
            if let Some(parent) = output.parent() {
                std::fs::create_dir_all(parent)?;
            }

            python::run_train(&data, &output, epochs, batch_size, lr, use_gpu, multi_label)?;
        }

        Commands::Export { category, model, output } => {
            let model = model.unwrap_or_else(|| model_path(&category, "pt"));
            let output = output.unwrap_or_else(|| model_path(&category, "onnx"));

            println!("Category: {}", category);
            println!("Input: {}", model.display());
            println!("Output: {}", output.display());

            python::run_export(&model, &output)?;
        }

        Commands::Extract {
            videos,
            category,
            output,
            fps,
            resize,
        } => {
            let output = output.unwrap_or_else(|| frames_path(&category));

            println!("Category: {}", category);
            println!("Output: {}", output.display());

            // Ensure output directory exists
            std::fs::create_dir_all(&output)?;

            python::run_extract(&videos, &output, fps, resize)?;
        }

        Commands::Label {
            category,
            frames,
            output,
            labels,
        } => {
            let frames = frames.unwrap_or_else(|| frames_path(&category));
            let output = output.unwrap_or_else(|| dataset_path(&category));

            println!("Category: {}", category);
            println!("Frames: {}", frames.display());
            println!("Output: {}", output.display());

            // Ensure output directory exists
            std::fs::create_dir_all(&output)?;

            python::run_label(&frames, &output, &labels)?;
        }

        Commands::Review { category, data, labels } => {
            let data = data.unwrap_or_else(|| dataset_path(&category));

            println!("Category: {}", category);
            println!("Data: {}", data.display());

            python::run_review(&data, &labels)?;
        }

        Commands::Watch {
            category,
            model,
            fps,
            threshold,
            cpu,
            show,
        } => {
            let share = PathBuf::from(SHARE_DIR);
            let config = CategoryConfig::load(&category, &share);
            let model = model.unwrap_or_else(|| model_path(&category, "onnx"));

            // --cpu flag overrides config (GPU is default)
            let use_gpu = !cpu && config.use_gpu();

            println!("Category: {}", category);
            println!("Model: {}", model.display());
            println!("Device: {}", if use_gpu { "GPU" } else { "CPU" });

            python::run_watch(&model, fps, threshold, use_gpu, show)?;
        }

        Commands::Layout {
            category,
            check_in,
            hints,
            status,
            error,
        } => {
            let share = PathBuf::from(SHARE_DIR);
            let config = CategoryConfig::load(&category, &share);

            println!("Layout preview for: {}", category);
            println!("Config: etc/{}.toml", category);

            overlay::run_layout_preview(config, check_in, hints, status, error)?;
        }
    }

    Ok(())
}
