//! Global hotkey handling for live capture and check-in responses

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
    /// ALT+[label key] - "This IS [label]" (positive)
    InstantCapture(String),
    /// ALT+SHIFT+[label key] - "This is NOT [label]" (negative)
    NegativeCapture(String),
    /// ALT+SHIFT+Y - Confirm check-in (prediction correct)
    ConfirmCorrect,
    /// ALT+SHIFT+N - Reject check-in (prediction wrong)
    ConfirmWrong,
    /// ALT+SHIFT+U - Undo last submission
    Undo,
    /// ALT+SHIFT+S - Save frame and queue VLM suggestion
    SaveAndSuggest,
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
    pub new_label_mode: bool,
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

    /// Set new label mode
    pub fn set_new_label_mode(&self, mode: bool) {
        let mut s = self.state.lock();
        s.new_label_mode = mode;
        if !mode {
            s.new_label_buffer.clear();
        }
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
    use std::collections::HashSet;

    let alt_held = Arc::new(AtomicBool::new(false));
    let shift_held = Arc::new(AtomicBool::new(false));
    let ctrl_held = Arc::new(AtomicBool::new(false));
    // Track keys held before ALT was pressed (to ignore them for labels)
    let keys_held: Arc<Mutex<HashSet<Key>>> = Arc::new(Mutex::new(HashSet::new()));
    let keys_before_alt: Arc<Mutex<HashSet<Key>>> = Arc::new(Mutex::new(HashSet::new()));

    let alt_held_clone = Arc::clone(&alt_held);
    let shift_held_clone = Arc::clone(&shift_held);
    let ctrl_held_clone = Arc::clone(&ctrl_held);
    let keys_held_clone = Arc::clone(&keys_held);
    let keys_before_alt_clone = Arc::clone(&keys_before_alt);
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
                // Track all held keys (for detecting keys held before ALT)
                keys_held_clone.lock().insert(key);

                // Track modifiers
                match key {
                    Key::Alt | Key::AltGr => {
                        if !alt_held_clone.load(Ordering::SeqCst) {
                            alt_held_clone.store(true, Ordering::SeqCst);
                            // Snapshot currently held keys - these should be ignored for labels
                            let held = keys_held_clone.lock();
                            *keys_before_alt_clone.lock() = held.clone();
                            // Only show hints if CTRL is not held
                            if !ctrl_held_clone.load(Ordering::SeqCst) {
                                let _ = event_tx_clone.send(HotkeyEvent::AltPressed);
                            }
                        }
                    }
                    Key::ShiftLeft | Key::ShiftRight => shift_held_clone.store(true, Ordering::SeqCst),
                    Key::ControlLeft | Key::ControlRight => {
                        ctrl_held_clone.store(true, Ordering::SeqCst);
                        // Hide hints when CTRL is pressed while ALT is held
                        if alt_held_clone.load(Ordering::SeqCst) {
                            let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                        }
                    }
                    _ => {}
                }

                // Detect alt-tab or escape: reset ALT state because we may not receive the release event
                // Also handles alt+escape, alt+F4, etc.
                if alt_held_clone.load(Ordering::SeqCst) {
                    if matches!(key, Key::Tab | Key::Escape | Key::F4) {
                        alt_held_clone.store(false, Ordering::SeqCst);
                        let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                        return;
                    }
                }

                let alt = alt_held_clone.load(Ordering::SeqCst);
                let shift = shift_held_clone.load(Ordering::SeqCst);
                let ctrl = ctrl_held_clone.load(Ordering::SeqCst);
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
                drop(s);

                // CTRL+ALT combinations (system commands)
                if ctrl && alt && !shift {
                    if let Some(c) = key_to_char(key) {
                        match c {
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

                // Check if this key was held before ALT (should be ignored for labels)
                let was_before_alt = keys_before_alt_clone.lock().contains(&key);

                // ALT+SHIFT combinations (negative labels)
                if alt && shift && !ctrl && !was_before_alt {
                    if let Some(c) = key_to_char(key) {
                        // ALT+SHIFT+[label key] = "this is NOT [label]" (negative)
                        if let Some(label) = label_for_key(c) {
                            let _ = event_tx_clone.send(HotkeyEvent::NegativeCapture(label));
                            // Hide hints immediately after label selection
                            let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                            return;
                        }
                    }
                }

                // ALT+key combinations (positive labels, no shift or ctrl)
                if alt && !shift && !ctrl && !was_before_alt {
                    if let Some(c) = key_to_char(key) {
                        // ALT+[label key] = "this IS [label]" (positive)
                        if let Some(label) = label_for_key(c) {
                            let _ = event_tx_clone.send(HotkeyEvent::InstantCapture(label));
                            // Hide hints immediately after label selection
                            let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                            return;
                        }
                    }
                }
            }

            EventType::KeyRelease(key) => {
                // Remove from held keys
                keys_held_clone.lock().remove(&key);

                // Track modifiers
                match key {
                    Key::Alt | Key::AltGr => {
                        if alt_held_clone.load(Ordering::SeqCst) {
                            alt_held_clone.store(false, Ordering::SeqCst);
                            // Clear the pre-ALT keys snapshot
                            keys_before_alt_clone.lock().clear();
                            let _ = event_tx_clone.send(HotkeyEvent::AltReleased);
                        }
                    }
                    Key::ShiftLeft | Key::ShiftRight => shift_held_clone.store(false, Ordering::SeqCst),
                    Key::ControlLeft | Key::ControlRight => {
                        ctrl_held_clone.store(false, Ordering::SeqCst);
                        // Show hints again if ALT is still held
                        if alt_held_clone.load(Ordering::SeqCst) {
                            let _ = event_tx_clone.send(HotkeyEvent::AltPressed);
                        }
                    }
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
