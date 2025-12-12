//! Screen capture source abstraction

use anyhow::Result;
use image::RgbaImage;

use crate::config::{TargetConfig, TargetType};

pub enum CaptureSource {
    Window(xcap::Window),
    Monitor(xcap::Monitor),
}

impl CaptureSource {
    pub fn position(&self) -> (i32, i32) {
        match self {
            CaptureSource::Window(w) => (w.x(), w.y()),
            CaptureSource::Monitor(m) => (m.x(), m.y()),
        }
    }

    pub fn size(&self) -> (u32, u32) {
        match self {
            CaptureSource::Window(w) => (w.width(), w.height()),
            CaptureSource::Monitor(m) => (m.width(), m.height()),
        }
    }

    pub fn capture_image(&self) -> Result<RgbaImage> {
        match self {
            CaptureSource::Window(w) => w.capture_image().map_err(|e| anyhow::anyhow!("{}", e)),
            CaptureSource::Monitor(m) => m.capture_image().map_err(|e| anyhow::anyhow!("{}", e)),
        }
    }

    pub fn name(&self) -> String {
        match self {
            CaptureSource::Window(w) => w.title().to_string(),
            CaptureSource::Monitor(m) => m.name().to_string(),
        }
    }

    pub fn find(target: &TargetConfig) -> Result<Self> {
        match target.target_type {
            TargetType::Window => {
                let windows = xcap::Window::all()
                    .map_err(|e| anyhow::anyhow!("Failed to enumerate windows: {}", e))?;

                let title_lower = target.title.as_ref().map(|t| t.to_lowercase());
                let exe_lower = target.executable.as_ref().map(|e| e.to_lowercase());

                if title_lower.is_none() && exe_lower.is_none() {
                    println!("No window target specified, using primary monitor");
                    return Ok(CaptureSource::Monitor(get_primary_monitor()?));
                }

                let matched = windows.into_iter().find(|w| {
                    let title_match = title_lower.as_ref()
                        .map(|t| w.title().to_lowercase().contains(t))
                        .unwrap_or(true);
                    let exe_match = exe_lower.as_ref()
                        .map(|e| w.app_name().to_lowercase().contains(e))
                        .unwrap_or(true);
                    title_match && exe_match
                });

                match matched {
                    Some(w) => {
                        println!("Found window: \"{}\" [{}] ({}x{})", w.title(), w.app_name(), w.width(), w.height());
                        Ok(CaptureSource::Window(w))
                    }
                    None => {
                        let filter_desc = match (&target.title, &target.executable) {
                            (Some(t), Some(e)) => format!("title=\"{}\" exe=\"{}\"", t, e),
                            (Some(t), None) => format!("title=\"{}\"", t),
                            (None, Some(e)) => format!("exe=\"{}\"", e),
                            (None, None) => unreachable!(),
                        };
                        eprintln!("No window matching {} found.", filter_desc);
                        anyhow::bail!("Target window not found: {}", filter_desc);
                    }
                }
            }
            TargetType::Monitor => {
                let monitors = xcap::Monitor::all()
                    .map_err(|e| anyhow::anyhow!("Failed to enumerate monitors: {}", e))?;

                let monitor = if let Some(ref title) = target.title {
                    let title_lower = title.to_lowercase();
                    monitors.iter()
                        .find(|m| m.name().to_lowercase().contains(&title_lower))
                        .cloned()
                } else {
                    None
                };

                let monitor = monitor
                    .or_else(|| monitors.iter().find(|m| m.is_primary()).cloned())
                    .or_else(|| monitors.into_iter().next());

                match monitor {
                    Some(m) => {
                        println!("Using monitor: {} ({}x{})", m.name(), m.width(), m.height());
                        Ok(CaptureSource::Monitor(m))
                    }
                    None => anyhow::bail!("No monitors found"),
                }
            }
        }
    }
}

pub fn get_primary_monitor() -> Result<xcap::Monitor> {
    let monitors = xcap::Monitor::all()
        .map_err(|e| anyhow::anyhow!("Failed to enumerate monitors: {}", e))?;

    monitors.iter()
        .find(|m| m.is_primary())
        .cloned()
        .or_else(|| monitors.into_iter().next())
        .ok_or_else(|| anyhow::anyhow!("No monitors found"))
}
