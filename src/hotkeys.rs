//! Global hotkey handling for live capture and check-in responses

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use crossbeam_channel::{Receiver, Sender, bounded};
use parking_lot::Mutex;
use rdev::{listen, Event, EventType, Key};

/// Hotkey events sent to the main application
#[derive(Debug, Clone)]
pub enum HotkeyEvent {
    /// ALT pressed - show label hints
    AltPressed,
    /// ALT released - hide label hints
    AltReleased,
    /// ALT+[label key] - Instant capture with single label
    InstantCapture(String),
    /// ALT+L - Arm capture mode for multi-label
    ArmCapture,
    /// ALT+SHIFT+L - Enter new label mode (type custom label)
    NewLabelMode,
    /// ALT+SHIFT+Y - Confirm check-in (prediction correct)
    ConfirmCorrect,
    /// ALT+SHIFT+N - Reject check-in (prediction wrong)
    ConfirmWrong,
    /// ALT+SHIFT+U - Undo last submission
    Undo,
    /// ALT+SHIFT+S - Save frame and queue VLM suggestion
    SaveAndSuggest,
    /// Label key pressed while armed - toggle label on/off
    ToggleLabel(String),
    /// Enter while armed - submit capture
    ArmedSubmit,
    /// Escape while armed - cancel without submitting
    ArmedCancel,
    /// Backspace while armed - clear all labels
    ArmedClear,
    /// Character typed in new label mode
    NewLabelChar(char),
    /// Enter pressed in new label mode
    NewLabelConfirm,
    /// Escape pressed in new label mode
    NewLabelCancel,
    /// Backspace in new label mode
    NewLabelBackspace,
}

/// State of hotkey system
#[derive(Debug, Clone, Default)]
pub struct HotkeyState {
    pub armed: bool,
    pub new_label_mode: bool,
    pub pending_labels: HashSet<String>,
    pub new_label_buffer: String,
}

/// Label key mapping (key -> label name)
#[derive(Debug, Clone)]
pub struct LabelKey {
    pub key: char,
    pub label: String,
}

impl LabelKey {
    pub fn new(key: char, label: impl Into<String>) -> Self {
        Self { key, label: label.into() }
    }
}

/// Manages global hotkey listening
pub struct HotkeyManager {
    event_rx: Receiver<HotkeyEvent>,
    state: Arc<Mutex<HotkeyState>>,
    running: Arc<AtomicBool>,
    labels: Arc<Vec<LabelKey>>,
}

impl HotkeyManager {
    /// Create a new hotkey manager with the given label mappings
    pub fn new(labels: Vec<LabelKey>) -> Self {
        let (event_tx, event_rx) = bounded::<HotkeyEvent>(100);
        let state = Arc::new(Mutex::new(HotkeyState::default()));
        let running = Arc::new(AtomicBool::new(true));
        let labels = Arc::new(labels);

        let state_clone = Arc::clone(&state);
        let running_clone = Arc::clone(&running);
        let labels_clone = Arc::clone(&labels);

        thread::spawn(move || {
            hotkey_listener_thread(event_tx, state_clone, running_clone, labels_clone);
        });

        Self {
            event_rx,
            state,
            running,
            labels,
        }
    }

    /// Poll for hotkey events (non-blocking)
    pub fn poll_events(&self) -> Vec<HotkeyEvent> {
        let mut events = Vec::new();
        while let Ok(event) = self.event_rx.try_recv() {
            events.push(event);
        }
        events
    }

    /// Get current state
    pub fn state(&self) -> HotkeyState {
        self.state.lock().clone()
    }

    /// Set armed state
    pub fn set_armed(&self, armed: bool) {
        self.state.lock().armed = armed;
    }

    /// Set new label mode
    pub fn set_new_label_mode(&self, mode: bool) {
        let mut s = self.state.lock();
        s.new_label_mode = mode;
        if !mode {
            s.new_label_buffer.clear();
        }
    }

    /// Add a pending label
    pub fn add_pending_label(&self, label: &str) {
        self.state.lock().pending_labels.insert(label.to_string());
    }

    /// Clear pending labels
    pub fn clear_pending_labels(&self) {
        self.state.lock().pending_labels.clear();
    }

    /// Get pending labels
    pub fn pending_labels(&self) -> Vec<String> {
        self.state.lock().pending_labels.iter().cloned().collect()
    }

    /// Get label for a key
    pub fn label_for_key(&self, key: char) -> Option<&str> {
        self.labels.iter().find(|lk| lk.key == key).map(|lk| lk.label.as_str())
    }

    /// Get all label mappings for UI display
    pub fn label_keys(&self) -> &[LabelKey] {
        &self.labels
    }

    /// Check if there are any labels configured
    pub fn has_labels(&self) -> bool {
        !self.labels.is_empty()
    }
}

impl Drop for HotkeyManager {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
    }
}

fn hotkey_listener_thread(
    event_tx: Sender<HotkeyEvent>,
    state: Arc<Mutex<HotkeyState>>,
    running: Arc<AtomicBool>,
    labels: Arc<Vec<LabelKey>>,
) {
    let alt_held = Arc::new(AtomicBool::new(false));
    let shift_held = Arc::new(AtomicBool::new(false));

    let alt_held_clone = Arc::clone(&alt_held);
    let shift_held_clone = Arc::clone(&shift_held);
    let state_clone = Arc::clone(&state);
    let event_tx_clone = event_tx.clone();
    let labels_clone = Arc::clone(&labels);

    let callback = move |event: Event| {
        // Helper to find label for a key
        let label_for_key = |key: char| -> Option<String> {
            labels_clone.iter().find(|lk| lk.key == key).map(|lk| lk.label.clone())
        };
        if !running.load(Ordering::SeqCst) {
            return;
        }

        match event.event_type {
            EventType::KeyPress(key) => {
                // Track modifiers
                match key {
                    Key::Alt | Key::AltGr => {
                        if !alt_held_clone.load(Ordering::SeqCst) {
                            alt_held_clone.store(true, Ordering::SeqCst);
                            let _ = event_tx_clone.send(HotkeyEvent::AltPressed);
                        }
                    }
                    Key::ShiftLeft | Key::ShiftRight => shift_held_clone.store(true, Ordering::SeqCst),
                    _ => {}
                }

                let alt = alt_held_clone.load(Ordering::SeqCst);
                let shift = shift_held_clone.load(Ordering::SeqCst);
                let s = state_clone.lock();

                // New label mode input (typing custom label)
                if s.new_label_mode {
                    drop(s);
                    match key {
                        Key::Return => {
                            let _ = event_tx_clone.send(HotkeyEvent::NewLabelConfirm);
                        }
                        Key::Escape => {
                            let _ = event_tx_clone.send(HotkeyEvent::NewLabelCancel);
                        }
                        Key::Backspace => {
                            let _ = event_tx_clone.send(HotkeyEvent::NewLabelBackspace);
                        }
                        _ => {
                            if let Some(c) = key_to_char(key) {
                                let _ = event_tx_clone.send(HotkeyEvent::NewLabelChar(c));
                            }
                        }
                    }
                    return;
                }

                // Armed mode input
                if s.armed {
                    drop(s);
                    match key {
                        Key::Return => {
                            let _ = event_tx_clone.send(HotkeyEvent::ArmedSubmit);
                        }
                        Key::Escape => {
                            let _ = event_tx_clone.send(HotkeyEvent::ArmedCancel);
                        }
                        Key::Backspace => {
                            let _ = event_tx_clone.send(HotkeyEvent::ArmedClear);
                        }
                        _ => {
                            // Toggle label keys
                            if let Some(c) = key_to_char(key) {
                                if let Some(label) = label_for_key(c) {
                                    let _ = event_tx_clone.send(HotkeyEvent::ToggleLabel(label));
                                }
                            }
                        }
                    }
                    return;
                }
                drop(s);

                // ALT+SHIFT combinations
                if alt && shift {
                    if let Some(c) = key_to_char(key) {
                        match c {
                            'l' => {
                                let _ = event_tx_clone.send(HotkeyEvent::NewLabelMode);
                                return;
                            }
                            'y' => {
                                let _ = event_tx_clone.send(HotkeyEvent::ConfirmCorrect);
                                return;
                            }
                            'n' => {
                                let _ = event_tx_clone.send(HotkeyEvent::ConfirmWrong);
                                return;
                            }
                            'u' => {
                                let _ = event_tx_clone.send(HotkeyEvent::Undo);
                                return;
                            }
                            's' => {
                                let _ = event_tx_clone.send(HotkeyEvent::SaveAndSuggest);
                                return;
                            }
                            _ => {}
                        }
                    }
                }

                // ALT+key combinations (no shift)
                if alt && !shift {
                    if let Some(c) = key_to_char(key) {
                        // ALT+L = arm for multi-label
                        if c == 'l' {
                            let _ = event_tx_clone.send(HotkeyEvent::ArmCapture);
                            return;
                        }
                        // ALT+[label key] = instant capture with that label
                        if let Some(label) = label_for_key(c) {
                            let _ = event_tx_clone.send(HotkeyEvent::InstantCapture(label));
                            return;
                        }
                    }
                }
            }

            EventType::KeyRelease(key) => {
                // Track modifiers
                match key {
                    Key::Alt | Key::AltGr => {
                        if alt_held_clone.load(Ordering::SeqCst) {
                            alt_held_clone.store(false, Ordering::SeqCst);
                            let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                        }
                    }
                    Key::ShiftLeft | Key::ShiftRight => shift_held_clone.store(false, Ordering::SeqCst),
                    _ => {}
                }
            }

            _ => {}
        }
    };

    // This blocks, but we're in a dedicated thread
    if let Err(e) = listen(callback) {
        eprintln!("Hotkey listener error: {:?}", e);
    }
}

fn key_to_char(key: Key) -> Option<char> {
    match key {
        Key::KeyA => Some('a'),
        Key::KeyB => Some('b'),
        Key::KeyC => Some('c'),
        Key::KeyD => Some('d'),
        Key::KeyE => Some('e'),
        Key::KeyF => Some('f'),
        Key::KeyG => Some('g'),
        Key::KeyH => Some('h'),
        Key::KeyI => Some('i'),
        Key::KeyJ => Some('j'),
        Key::KeyK => Some('k'),
        Key::KeyL => Some('l'),
        Key::KeyM => Some('m'),
        Key::KeyN => Some('n'),
        Key::KeyO => Some('o'),
        Key::KeyP => Some('p'),
        Key::KeyQ => Some('q'),
        Key::KeyR => Some('r'),
        Key::KeyS => Some('s'),
        Key::KeyT => Some('t'),
        Key::KeyU => Some('u'),
        Key::KeyV => Some('v'),
        Key::KeyW => Some('w'),
        Key::KeyX => Some('x'),
        Key::KeyY => Some('y'),
        Key::KeyZ => Some('z'),
        Key::Num0 => Some('0'),
        Key::Num1 => Some('1'),
        Key::Num2 => Some('2'),
        Key::Num3 => Some('3'),
        Key::Num4 => Some('4'),
        Key::Num5 => Some('5'),
        Key::Num6 => Some('6'),
        Key::Num7 => Some('7'),
        Key::Num8 => Some('8'),
        Key::Num9 => Some('9'),
        Key::Minus => Some('-'),
        Key::Equal => Some('='),
        Key::Space => Some(' '),
        _ => None,
    }
}
