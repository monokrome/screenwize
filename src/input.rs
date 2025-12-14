//! Input processing - handles hotkey events and updates application state
//!
//! This module decouples input handling from rendering, providing a single
//! source of truth for how hotkey events affect application state.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use image::RgbaImage;

use crate::daemon::DaemonManager;
use crate::hotkeys::{HotkeyEvent, HotkeyManager};
use crate::overlay::{AppState, CheckInState};

/// Process all pending hotkey events and update application state
///
/// This is the central input handler - both GDI and eframe overlays
/// should call this function to process hotkeys consistently.
pub fn process_hotkeys(
    hotkeys: &HotkeyManager,
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
    data_dir: &Path,
) {
    for event in hotkeys.poll_events() {
        handle_hotkey_event(event, state, current_frame, daemon, data_dir);
    }
}

/// Handle a single hotkey event
fn handle_hotkey_event(
    event: HotkeyEvent,
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
    data_dir: &Path,
) {
    match event {
        HotkeyEvent::AltPressed => {
            if let Ok(mut s) = state.lock() {
                s.show_label_hints = true;
            }
        }

        HotkeyEvent::AltReleased => {
            if let Ok(mut s) = state.lock() {
                s.show_label_hints = false;
            }
        }

        HotkeyEvent::InstantCapture(label) => {
            handle_instant_capture(&label, true, state, current_frame, daemon);
        }

        HotkeyEvent::NegativeCapture(label) => {
            handle_instant_capture(&label, false, state, current_frame, daemon);
        }

        HotkeyEvent::ConfirmCorrect => {
            handle_check_in_response(true, state, daemon);
        }

        HotkeyEvent::ConfirmWrong => {
            handle_check_in_response(false, state, daemon);
        }

        HotkeyEvent::Undo => {
            if let Some(daemon) = daemon {
                if daemon.send_undo().is_ok() {
                    if let Ok(mut s) = state.lock() {
                        s.status_message = Some(("Undone".to_string(), Instant::now()));
                    }
                }
            }
        }

        HotkeyEvent::SaveAndSuggest => {
            handle_save_and_suggest(state, current_frame, daemon, data_dir);
        }

        HotkeyEvent::NewLabelChar(c) => {
            if let Ok(mut s) = state.lock() {
                s.new_label_buffer.push(c);
                s.status_message = Some((format!("New label: {}_", s.new_label_buffer), Instant::now()));
            }
        }

        HotkeyEvent::NewLabelBackspace => {
            if let Ok(mut s) = state.lock() {
                s.new_label_buffer.pop();
                s.status_message = Some((format!("New label: {}_", s.new_label_buffer), Instant::now()));
            }
        }

        HotkeyEvent::NewLabelConfirm => {
            handle_new_label_confirm(state, current_frame, daemon);
        }

        HotkeyEvent::NewLabelCancel => {
            if let Ok(mut s) = state.lock() {
                s.new_label_mode = false;
                s.new_label_buffer.clear();
                s.status_message = Some(("Cancelled".to_string(), Instant::now()));
            }
        }
    }
}

/// Handle instant capture (positive or negative label)
fn handle_instant_capture(
    label: &str,
    positive: bool,
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
) {
    let frame = current_frame.lock().ok().and_then(|f| f.clone());
    let (Some(daemon), Some(frame)) = (daemon, frame) else {
        return;
    };

    let prefixed_label = if positive {
        format!("+{}", label)
    } else {
        format!("-{}", label)
    };

    if daemon.send_labeled_frame(&frame, vec![prefixed_label.clone()]).is_ok() {
        if let Ok(mut s) = state.lock() {
            s.last_submission = Some((frame, vec![prefixed_label.clone()], Instant::now()));
            s.status_message = Some((prefixed_label, Instant::now()));
        }
    }
}

/// Handle check-in or suggestion confirmation/rejection
fn handle_check_in_response(
    correct: bool,
    state: &Arc<Mutex<AppState>>,
    daemon: Option<&DaemonManager>,
) {
    if let Ok(mut s) = state.lock() {
        // First check for active check-in
        if s.check_in.active {
            if correct {
                // Prediction is correct - save the frame with predicted labels
                if let (Some(daemon), Some(ref frame), Some(ref pred)) =
                    (daemon, &s.check_in.frame, &s.check_in.prediction)
                {
                    let labels: Vec<String> = pred.labels.iter()
                        .map(|l| format!("+{}", l))
                        .collect();

                    if !labels.is_empty() {
                        let _ = daemon.send_labeled_frame(frame, labels);
                    }
                }
                s.status_message = Some(("Confirmed".to_string(), Instant::now()));
            } else {
                s.status_message = Some(("Rejected".to_string(), Instant::now()));
            }
            s.check_in = CheckInState::default();
            return;
        }

        // Then check for active suggestion
        if let Some((ref label, ref image_path, _)) = s.last_suggestion.clone() {
            if correct {
                // Load the saved image and send with the suggested label
                if let Some(daemon) = daemon {
                    if let Ok(img) = image::open(image_path) {
                        let rgba = img.to_rgba8();
                        let _ = daemon.send_labeled_frame(&rgba, vec![format!("+{}", label)]);
                        s.status_message = Some((format!("+{}", label), Instant::now()));
                    }
                }
            } else {
                s.status_message = Some(("Suggestion rejected".to_string(), Instant::now()));
            }
            s.last_suggestion = None;
        }
    }
}

/// Handle save and suggest (VLM suggestion request)
fn handle_save_and_suggest(
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
    data_dir: &Path,
) {
    let frame = current_frame.lock().ok().and_then(|f| f.clone());
    if let Some(frame) = frame {
        let filename = format!(
            "suggest_{}.png",
            chrono::Utc::now().format("%Y%m%d_%H%M%S")
        );
        let path = data_dir.join("suggest").join(&filename);

        // Ensure suggest directory exists
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }

        // Save frame
        if frame.save(&path).is_ok() {
            // Send suggest request to daemon
            if let Some(daemon) = daemon {
                let _ = daemon.send_suggest(&path);
            }

            if let Ok(mut s) = state.lock() {
                s.status_message = Some((format!("Queued: {}", filename), Instant::now()));
            }
        }
    }
}

/// Handle new label confirmation
fn handle_new_label_confirm(
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
) {
    let label = {
        let s = state.lock().ok();
        s.map(|s| s.new_label_buffer.clone()).unwrap_or_default()
    };

    if !label.is_empty() {
        let frame = current_frame.lock().ok().and_then(|f| f.clone());
        if let (Some(daemon), Some(frame)) = (daemon, frame) {
            if daemon.send_labeled_frame(&frame, vec![label.clone()]).is_ok() {
                if let Ok(mut s) = state.lock() {
                    s.status_message = Some((format!("Saved [{}]", label), Instant::now()));
                }
            }
        }
    }

    if let Ok(mut s) = state.lock() {
        s.new_label_mode = false;
        s.new_label_buffer.clear();
    }
}
