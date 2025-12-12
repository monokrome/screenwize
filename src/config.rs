//! Category configuration loader

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Deserializer, Serialize};

/// Category-specific configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CategoryConfig {
    /// Capture target configuration
    #[serde(default)]
    pub target: TargetConfig,

    /// Label configuration (keys and multi-label mode)
    #[serde(default)]
    pub labels: LabelsConfig,

    /// Training configuration
    #[serde(default)]
    pub training: TrainingConfig,

    /// Layout configuration
    #[serde(default)]
    pub layout: LayoutConfig,

    /// VLM suggestion configuration
    #[serde(default)]
    pub suggest: SuggestConfig,
}

/// Training configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// Training thresholds for triggering retrain
    #[serde(default)]
    pub thresholds: TrainingThresholds,
}

/// Training thresholds
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingThresholds {
    /// Retrain after this many new frames
    #[serde(default = "default_frames_threshold")]
    pub frames: u32,

    /// Retrain after this duration (e.g., "30m", "1h", "2h30m")
    #[serde(default, deserialize_with = "deserialize_duration_opt")]
    pub time: Option<Duration>,
}

impl Default for TrainingThresholds {
    fn default() -> Self {
        Self {
            frames: default_frames_threshold(),
            time: None,
        }
    }
}

fn default_frames_threshold() -> u32 {
    50
}

/// Deserialize duration from string like "30m", "1h", "2h30m"
fn deserialize_duration_opt<'de, D>(deserializer: D) -> Result<Option<Duration>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<String> = Option::deserialize(deserializer)?;
    match opt {
        None => Ok(None),
        Some(s) => parse_duration(&s)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

/// Parse duration string like "30m", "1h", "2h30m", "90s"
fn parse_duration(s: &str) -> Result<Duration, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty duration".to_string());
    }

    let mut total_secs: u64 = 0;
    let mut num_start = 0;
    let chars: Vec<char> = s.chars().collect();

    for (i, &c) in chars.iter().enumerate() {
        if c.is_ascii_digit() {
            continue;
        }
        if num_start < i {
            let num: u64 = s[num_start..i]
                .parse()
                .map_err(|_| format!("invalid number in duration: {}", s))?;
            let multiplier = match c {
                's' => 1,
                'm' => 60,
                'h' => 3600,
                'd' => 86400,
                _ => return Err(format!("invalid duration unit '{}' in: {}", c, s)),
            };
            total_secs += num * multiplier;
        }
        num_start = i + 1;
    }

    if total_secs == 0 {
        return Err(format!("invalid duration: {}", s));
    }

    Ok(Duration::from_secs(total_secs))
}

/// Label configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LabelsConfig {
    /// Multi-label classification mode (can have multiple labels per frame)
    #[serde(default = "default_multi_label")]
    pub multi_label: bool,

    /// Label key mappings (key -> label name)
    #[serde(default)]
    pub mappings: Vec<LabelMapping>,
}

/// A single label key mapping
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelMapping {
    /// Single character key (a-z, 0-9)
    pub key: char,
    /// Label name
    pub label: String,
}

/// VLM suggestion configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuggestConfig {
    /// Custom prompt for VLM (use {category} as placeholder)
    #[serde(default)]
    pub prompt: Option<String>,
}

/// Capture target type
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TargetType {
    #[default]
    Window,
    Monitor,
}

/// Capture target configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TargetConfig {
    /// Target type: "window" or "monitor"
    #[serde(default, rename = "type")]
    pub target_type: TargetType,

    /// Window/monitor title to match (substring, case-insensitive)
    #[serde(default)]
    pub title: Option<String>,

    /// Executable name to match (substring, case-insensitive)
    #[serde(default)]
    pub executable: Option<String>,
}

fn default_multi_label() -> bool {
    true
}

/// Layout configuration for overlay positioning
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutConfig {
    /// Prediction overlay position (live indicator)
    #[serde(default)]
    pub prediction: Position,

    /// Check-in overlay position
    #[serde(default = "default_check_in_position")]
    pub check_in: Position,

    /// Label hints overlay position (alt-menu)
    #[serde(default = "default_label_hints_position")]
    pub label_hints: Position,

    /// Style settings for overlay windows
    #[serde(default)]
    pub style: StyleConfig,
}

/// Style configuration for overlay appearance
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StyleConfig {
    /// Background opacity (0.0 = transparent, 1.0 = opaque)
    #[serde(default = "default_bg_opacity")]
    pub background_opacity: f32,

    /// Show border around overlay windows
    #[serde(default = "default_show_border")]
    pub show_border: bool,

    /// Border opacity (0.0 = transparent, 1.0 = opaque)
    #[serde(default = "default_border_opacity")]
    pub border_opacity: f32,

    /// Corner rounding in pixels
    #[serde(default = "default_rounding")]
    pub rounding: f32,
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            background_opacity: default_bg_opacity(),
            show_border: default_show_border(),
            border_opacity: default_border_opacity(),
            rounding: default_rounding(),
        }
    }
}

fn default_bg_opacity() -> f32 {
    0.78  // ~200/255
}

fn default_show_border() -> bool {
    true
}

fn default_border_opacity() -> f32 {
    0.12  // subtle border
}

fn default_rounding() -> f32 {
    8.0
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            prediction: Position::default(),
            check_in: default_check_in_position(),
            label_hints: default_label_hints_position(),
            style: StyleConfig::default(),
        }
    }
}

fn default_check_in_position() -> Position {
    Position {
        anchor: Anchor::TopRight,
        offset_x: 20.0,
        offset_y_percent: 20.0,
    }
}

fn default_label_hints_position() -> Position {
    Position {
        anchor: Anchor::TopCenter,
        offset_x: 0.0,
        offset_y_percent: 0.0,
    }
}

/// Position specification for overlay elements
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Position {
    /// Anchor point on screen
    #[serde(default)]
    pub anchor: Anchor,

    /// X offset from anchor (pixels)
    #[serde(default)]
    pub offset_x: f32,

    /// Y offset as percentage of screen height
    #[serde(default)]
    pub offset_y_percent: f32,
}

impl Default for Position {
    fn default() -> Self {
        Self {
            anchor: Anchor::TopLeft,
            offset_x: 10.0,
            offset_y_percent: 0.0,
        }
    }
}

/// Anchor point for positioning
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Anchor {
    #[default]
    TopLeft,
    TopCenter,
    TopRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
    Center,
}

impl CategoryConfig {
    /// Load config for a category, or return defaults if not found
    pub fn load(category: &str, share_dir: &Path) -> Self {
        let config_path = Self::config_path(category, share_dir);

        if config_path.exists() {
            match std::fs::read_to_string(&config_path) {
                Ok(content) => {
                    match toml::from_str(&content) {
                        Ok(config) => {
                            println!("Loaded config: {}", config_path.display());
                            return config;
                        }
                        Err(e) => {
                            eprintln!("Failed to parse config {}: {}", config_path.display(), e);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Failed to read config {}: {}", config_path.display(), e);
                }
            }
        }

        Self::default()
    }

    /// Get the config file path for a category
    pub fn config_path(category: &str, _share_dir: &Path) -> PathBuf {
        PathBuf::from("etc").join(format!("{}.toml", category))
    }

    /// Save config to file
    pub fn save(&self, category: &str, share_dir: &Path) -> Result<()> {
        let config_path = Self::config_path(category, share_dir);

        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let content = toml::to_string_pretty(self)?;
        std::fs::write(&config_path, content)?;

        Ok(())
    }

    /// Create a default config file with comments
    pub fn create_default(category: &str, share_dir: &Path) -> Result<()> {
        let config_path = Self::config_path(category, share_dir);

        if let Some(parent) = config_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let content = format!(r#"# Screenwize configuration for {}

# Capture target (what to capture frames from)
# type = "window" (default) or "monitor"
# title = window/monitor name substring
# executable = process name substring (window only)
[target]
# type = "window"
# title = "Destiny 2"
# executable = "destiny2.exe"

# Training configuration
# frames = retrain after this many new labeled frames
# time = retrain after this duration (e.g., "30m", "1h", "2h30m")
[training.thresholds]
frames = 50
# time = "30m"

# Label configuration
# multi_label = allow multiple labels per frame
# mappings = key bindings for labels (ALT+key to capture with that label)
[labels]
multi_label = true
# Example: mappings = [{{ key = "a", label = "gameplay" }}, {{ key = "j", label = "boss" }}]
mappings = []

# Layout configuration
[layout.prediction]
anchor = "top_left"
offset_x = 10.0
offset_y_percent = 0.0

[layout.check_in]
anchor = "top_right"
offset_x = 20.0
offset_y_percent = 20.0

[layout.label_hints]
anchor = "top_center"
offset_x = 0.0
offset_y_percent = 0.0

# Style settings
[layout.style]
background_opacity = 0.78   # 0.0 = transparent, 1.0 = opaque
show_border = true
border_opacity = 0.12
rounding = 8.0

# VLM suggestion settings
[suggest]
# prompt = "What is happening in this screenshot of {{category}}?"
"#, category);

        std::fs::write(&config_path, content)?;
        println!("Created config: {}", config_path.display());

        Ok(())
    }
}
