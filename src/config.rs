//! Category configuration loader

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Deserializer, Serialize};

/// Category-specific configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CategoryConfig {
    /// Device for inference/training: "gpu" (default) or "cpu"
    #[serde(default = "default_device")]
    pub device: String,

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

    /// Daemon configuration
    #[serde(default)]
    pub daemon: DaemonConfig,
}

fn default_device() -> String {
    "gpu".to_string()
}

/// Daemon configuration
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DaemonConfig {
    /// Logger configurations (e.g., "stdout:info", "share/logs/error.json:error,warning")
    #[serde(default)]
    pub logger: Vec<String>,
}

impl DaemonConfig {
    /// Parse logger configs into structured format
    pub fn parsed_loggers(&self) -> Vec<LoggerEntry> {
        self.logger.iter().filter_map(|s| LoggerEntry::parse(s)).collect()
    }
}

/// Parsed logger entry
#[derive(Debug, Clone)]
pub struct LoggerEntry {
    pub destination: LogDestination,
    pub levels: Vec<LogLevel>,
    pub format: LogFormat,
}

#[derive(Debug, Clone)]
pub enum LogDestination {
    Stdout,
    Stderr,
    File(PathBuf),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LogLevel {
    Debug,
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LogFormat {
    Text,
    Json,
}

impl LoggerEntry {
    pub fn parse(s: &str) -> Option<Self> {
        let parts: Vec<&str> = s.splitn(2, ':').collect();
        if parts.len() != 2 {
            return None;
        }

        let dest_str = parts[0].trim();
        let levels_str = parts[1].trim();

        let destination = match dest_str.to_lowercase().as_str() {
            "stdout" => LogDestination::Stdout,
            "stderr" => LogDestination::Stderr,
            path => LogDestination::File(PathBuf::from(path)),
        };

        let format = match &destination {
            LogDestination::File(p) => {
                if p.extension().map(|e| e == "json").unwrap_or(false) {
                    LogFormat::Json
                } else {
                    LogFormat::Text
                }
            }
            _ => LogFormat::Text,
        };

        let levels: Vec<LogLevel> = levels_str
            .split(',')
            .filter_map(|l| match l.trim().to_lowercase().as_str() {
                "debug" => Some(LogLevel::Debug),
                "info" => Some(LogLevel::Info),
                "warning" | "warn" => Some(LogLevel::Warning),
                "error" | "err" => Some(LogLevel::Error),
                _ => None,
            })
            .collect();

        if levels.is_empty() {
            return None;
        }

        Some(LoggerEntry { destination, levels, format })
    }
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

    /// Automatic suggestion interval (e.g. "5m", "300s")
    #[serde(default)]
    pub interval: Option<String>,
}

impl SuggestConfig {
    /// Parse interval string to seconds
    pub fn interval_secs(&self) -> Option<u64> {
        let s = self.interval.as_ref()?;
        let s = s.trim();
        if s.ends_with('m') {
            s[..s.len()-1].parse::<u64>().ok().map(|m| m * 60)
        } else if s.ends_with('s') {
            s[..s.len()-1].parse::<u64>().ok()
        } else {
            s.parse::<u64>().ok()
        }
    }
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

    /// Suggestion panel position (VLM suggestions)
    #[serde(default = "default_suggestion_position")]
    pub suggestion: Position,

    /// Submission preview position (after labeling)
    #[serde(default = "default_submission_position")]
    pub submission: Position,

    /// Status message position
    #[serde(default = "default_status_position")]
    pub status: Position,

    /// Style settings for overlay windows
    #[serde(default)]
    pub style: StyleConfig,

    /// Panel-specific configurations
    #[serde(default)]
    pub panels: PanelConfigs,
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

    /// Font size in pixels (negative for character height)
    #[serde(default = "default_font_size")]
    pub font_size: i32,

    /// Default padding for panels
    #[serde(default = "default_padding")]
    pub padding: i32,
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            background_opacity: default_bg_opacity(),
            show_border: default_show_border(),
            border_opacity: default_border_opacity(),
            rounding: default_rounding(),
            font_size: default_font_size(),
            padding: default_padding(),
        }
    }
}

fn default_font_size() -> i32 {
    16
}

fn default_padding() -> i32 {
    12
}

/// RGB color configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Color {
    pub fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Panel-specific configurations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelConfigs {
    /// Check-in panel settings
    #[serde(default)]
    pub check_in: PanelConfig,

    /// Submission preview settings
    #[serde(default = "default_submission_panel")]
    pub submission: PanelConfig,

    /// Suggestion panel settings
    #[serde(default = "default_suggestion_panel")]
    pub suggestion: PanelConfig,

    /// Label hints panel settings
    #[serde(default = "default_label_hints_panel")]
    pub label_hints: PanelConfig,
}

impl Default for PanelConfigs {
    fn default() -> Self {
        Self {
            check_in: PanelConfig::default(),
            submission: default_submission_panel(),
            suggestion: default_suggestion_panel(),
            label_hints: default_label_hints_panel(),
        }
    }
}

/// Configuration for a specific panel type
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelConfig {
    /// Panel width (0 = auto-size)
    #[serde(default)]
    pub width: i32,

    /// Panel height (0 = auto-size)
    #[serde(default)]
    pub height: i32,

    /// Preview image width (for panels with image preview)
    #[serde(default = "default_preview_width")]
    pub preview_width: i32,

    /// Preview image height
    #[serde(default = "default_preview_height")]
    pub preview_height: i32,

    /// Panel padding
    #[serde(default = "default_padding")]
    pub padding: i32,

    /// Background color
    #[serde(default = "default_panel_bg")]
    pub background: Color,

    /// Border color
    #[serde(default = "default_panel_border")]
    pub border: Color,

    /// Text color
    #[serde(default = "default_text_color")]
    pub text: Color,

    /// Accent color (for labels, highlights)
    #[serde(default = "default_accent_color")]
    pub accent: Color,

    /// Duration to show panel (seconds, 0 = permanent)
    #[serde(default)]
    pub timeout_secs: u32,
}

impl Default for PanelConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            preview_width: default_preview_width(),
            preview_height: default_preview_height(),
            padding: default_padding(),
            background: default_panel_bg(),
            border: default_panel_border(),
            text: default_text_color(),
            accent: default_accent_color(),
            timeout_secs: 0,
        }
    }
}

fn default_preview_width() -> i32 {
    280
}

fn default_preview_height() -> i32 {
    158
}

fn default_panel_bg() -> Color {
    Color::new(30, 30, 30)
}

fn default_panel_border() -> Color {
    Color::new(255, 255, 255)
}

fn default_text_color() -> Color {
    Color::new(255, 255, 255)
}

fn default_accent_color() -> Color {
    Color::new(59, 130, 246) // Blue
}

fn default_submission_panel() -> PanelConfig {
    PanelConfig {
        width: 0,
        height: 0,
        preview_width: 200,
        preview_height: 112,
        padding: 8,
        background: Color::new(20, 40, 20),
        border: Color::new(34, 197, 94), // Green
        text: Color::new(34, 197, 94),
        accent: Color::new(34, 197, 94),
        timeout_secs: 2,
    }
}

fn default_suggestion_panel() -> PanelConfig {
    PanelConfig {
        width: 300,
        height: 50,
        preview_width: 0,
        preview_height: 0,
        padding: 12,
        background: Color::new(20, 30, 50),
        border: Color::new(59, 130, 246), // Blue
        text: Color::new(150, 150, 150),
        accent: Color::new(59, 130, 246),
        timeout_secs: 30,
    }
}

fn default_label_hints_panel() -> PanelConfig {
    PanelConfig {
        width: 0,
        height: 0,
        preview_width: 0,
        preview_height: 0,
        padding: 5,
        background: Color::new(40, 40, 40),
        border: Color::new(255, 255, 255),
        text: Color::new(255, 255, 255),
        accent: Color::new(59, 130, 246),
        timeout_secs: 0,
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
            suggestion: default_suggestion_position(),
            submission: default_submission_position(),
            status: default_status_position(),
            style: StyleConfig::default(),
            panels: PanelConfigs::default(),
        }
    }
}

fn default_check_in_position() -> Position {
    Position {
        anchor: Anchor::TopRight,
        offset_x: 20.0,
        offset_y_percent: 20.0,
        offset_x_percent: None,
    }
}

fn default_label_hints_position() -> Position {
    Position {
        anchor: Anchor::TopCenter,
        offset_x: 0.0,
        offset_y_percent: 0.0,
        offset_x_percent: None,
    }
}

fn default_suggestion_position() -> Position {
    Position {
        anchor: Anchor::BottomLeft,
        offset_x: 0.0,
        offset_y_percent: -5.0, // Slight offset from bottom
        offset_x_percent: Some(30.0), // 30% across screen
    }
}

fn default_submission_position() -> Position {
    Position {
        anchor: Anchor::BottomRight,
        offset_x: 0.0,
        offset_y_percent: -5.0,
        offset_x_percent: Some(70.0), // 70% across screen
    }
}

fn default_status_position() -> Position {
    Position {
        anchor: Anchor::BottomLeft,
        offset_x: 14.0,
        offset_y_percent: -3.0, // Near bottom
        offset_x_percent: None,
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

    /// X position as percentage of screen width (overrides anchor X if set)
    #[serde(default)]
    pub offset_x_percent: Option<f32>,
}

impl Default for Position {
    fn default() -> Self {
        Self {
            anchor: Anchor::TopLeft,
            offset_x: 10.0,
            offset_y_percent: 0.0,
            offset_x_percent: None,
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
    /// Load config for a category, inheriting from defaults.toml
    pub fn load(category: &str, share_dir: &Path) -> Self {
        let defaults_path = PathBuf::from("etc").join("defaults.toml");
        let config_path = Self::config_path(category, share_dir);

        // Start with defaults.toml if it exists
        let mut base_value: toml::Value = if defaults_path.exists() {
            match std::fs::read_to_string(&defaults_path) {
                Ok(content) => {
                    match toml::from_str(&content) {
                        Ok(v) => {
                            println!("Loaded defaults: {}", defaults_path.display());
                            v
                        }
                        Err(e) => {
                            eprintln!("Failed to parse defaults {}: {}", defaults_path.display(), e);
                            toml::Value::Table(toml::map::Map::new())
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Failed to read defaults {}: {}", defaults_path.display(), e);
                    toml::Value::Table(toml::map::Map::new())
                }
            }
        } else {
            toml::Value::Table(toml::map::Map::new())
        };

        // Merge category-specific config on top
        if config_path.exists() {
            match std::fs::read_to_string(&config_path) {
                Ok(content) => {
                    match toml::from_str::<toml::Value>(&content) {
                        Ok(category_value) => {
                            println!("Loaded config: {}", config_path.display());
                            Self::merge_toml(&mut base_value, category_value);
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

        // Deserialize merged config
        match base_value.try_into() {
            Ok(config) => config,
            Err(e) => {
                eprintln!("Failed to deserialize merged config: {}", e);
                Self::default()
            }
        }
    }

    /// Deep merge two TOML values, with overlay taking precedence
    fn merge_toml(base: &mut toml::Value, overlay: toml::Value) {
        match (base, overlay) {
            (toml::Value::Table(base_table), toml::Value::Table(overlay_table)) => {
                for (key, overlay_val) in overlay_table {
                    if let Some(base_val) = base_table.get_mut(&key) {
                        Self::merge_toml(base_val, overlay_val);
                    } else {
                        base_table.insert(key, overlay_val);
                    }
                }
            }
            (base, overlay) => {
                *base = overlay;
            }
        }
    }

    /// Get the config file path for a category
    pub fn config_path(category: &str, _share_dir: &Path) -> PathBuf {
        PathBuf::from("etc").join(format!("{}.toml", category))
    }

    /// Check if GPU should be used (based on config)
    pub fn use_gpu(&self) -> bool {
        self.device.to_lowercase() != "cpu"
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

# Daemon logging configuration
# Format: "destination:levels" where:
#   destination = stdout, stderr, or a file path
#   levels = comma-separated list of: debug, info, warning, error
# File format is auto-detected from extension (.json = JSON, otherwise text)
[daemon]
# logger = ["stdout:info", "share/logs/{{}}.json:error,warning"]
"#, category);

        std::fs::write(&config_path, content)?;
        println!("Created config: {}", config_path.display());

        Ok(())
    }
}
