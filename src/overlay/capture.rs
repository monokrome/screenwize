//! Screen capture source abstraction

use anyhow::Result;
use image::RgbaImage;

use crate::config::{TargetConfig, TargetType};

/// Get the executable filename for a process ID (Windows only)
#[cfg(target_os = "windows")]
fn get_exe_name(pid: u32) -> Option<String> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::ProcessStatus::GetModuleFileNameExW;
    use windows::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ};

    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, false, pid).ok()?;
        let mut buffer = [0u16; 260];
        let len = GetModuleFileNameExW(handle, None, &mut buffer);
        let _ = CloseHandle(handle);

        if len == 0 {
            return None;
        }

        let path = OsString::from_wide(&buffer[..len as usize]);
        let path_str = path.to_string_lossy();
        path_str.rsplit('\\').next().map(|s| s.to_string())
    }
}

#[cfg(not(target_os = "windows"))]
fn get_exe_name(_pid: u32) -> Option<String> {
    None
}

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
                        .map(|e| {
                            get_exe_name(w.process_id())
                                .map(|exe| exe.to_lowercase().contains(e))
                                .unwrap_or(false)
                        })
                        .unwrap_or(true);
                    title_match && exe_match
                });

                match matched {
                    Some(w) => {
                        let exe = get_exe_name(w.process_id()).unwrap_or_default();
                        println!("Found window: \"{}\" [{}] ({}x{})", w.title(), exe, w.width(), w.height());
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

                        // Show available windows for debugging
                        let all_windows = xcap::Window::all().unwrap_or_default();
                        eprintln!("\nAvailable windows:");
                        for w in all_windows.iter().filter(|w| !w.title().is_empty()) {
                            let exe = get_exe_name(w.process_id()).unwrap_or_default();
                            eprintln!("  \"{}\" [{}]", w.title(), exe);
                        }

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
