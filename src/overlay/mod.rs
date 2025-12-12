//! Screenwize Overlay - Transparent overlay with live capture and active learning

#[cfg(target_os = "windows")]
pub mod gdi;
pub mod capture;

pub use capture::CaptureSource;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use eframe::egui;
use image::RgbaImage;

use crate::config::{CategoryConfig, LayoutConfig};
use crate::inference::Prediction;
use crate::ui::OverlayUI;

/// Application mode
#[derive(Debug, Clone, PartialEq)]
pub enum AppMode {
    /// Just watching, no training
    Watch,
    /// Training mode with daemon connection
    Train,
}

/// Check-in state for active learning
#[derive(Debug, Clone)]
pub struct CheckInState {
    pub active: bool,
    pub frame: Option<RgbaImage>,
    pub prediction: Option<Prediction>,
    pub timeout: Option<Instant>,
}

impl Default for CheckInState {
    fn default() -> Self {
        Self {
            active: false,
            frame: None,
            prediction: None,
            timeout: None,
        }
    }
}

/// Shared state between threads and UI
#[derive(Clone)]
pub struct AppState {
    pub mode: AppMode,
    pub prediction: Option<Prediction>,
    pub fps: f32,
    pub model_loaded: bool,
    pub error: Option<String>,

    // Training state (from daemon)
    pub daemon_connected: bool,
    pub total_frames: u32,
    pub frames_since_retrain: u32,
    pub trust_score: f32,
    pub is_training: bool,

    // Capture state (from hotkeys)
    pub armed: bool,
    pub new_label_mode: bool,
    pub pending_labels: Vec<String>,
    pub new_label_buffer: String,
    pub show_label_hints: bool,

    // Check-in state
    pub check_in: CheckInState,

    // Status message
    pub status_message: Option<(String, Instant)>,

    // Layout config for UI (includes style and positions)
    pub layout: LayoutConfig,

    // Label key mappings for UI display
    pub label_keys: Vec<(char, String)>,

    // Target rect (window or screen position and size for positioning)
    pub target_x: f32,
    pub target_y: f32,
    pub target_width: f32,
    pub target_height: f32,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            mode: AppMode::Watch,
            prediction: None,
            fps: 0.0,
            model_loaded: false,
            error: None,
            daemon_connected: false,
            total_frames: 0,
            frames_since_retrain: 0,
            trust_score: 0.0,
            is_training: false,
            armed: false,
            new_label_mode: false,
            pending_labels: Vec::new(),
            new_label_buffer: String::new(),
            show_label_hints: false,
            check_in: CheckInState::default(),
            status_message: None,
            layout: LayoutConfig::default(),
            label_keys: Vec::new(),
            target_x: 0.0,
            target_y: 0.0,
            target_width: 1920.0,
            target_height: 1080.0,
        }
    }
}

#[cfg(not(target_os = "windows"))]
struct OverlayApp {
    state: Arc<Mutex<AppState>>,
    ui: OverlayUI,
    last_frame: Instant,
    hotkeys: Option<HotkeyManager>,
    daemon: Option<DaemonManager>,
    current_frame: Arc<Mutex<Option<RgbaImage>>>,
    data_dir: PathBuf,
    window_configured: bool,
    window_title: String,
}

#[cfg(not(target_os = "windows"))]
impl OverlayApp {
    fn new(
        cc: &eframe::CreationContext<'_>,
        state: Arc<Mutex<AppState>>,
        hotkeys: Option<HotkeyManager>,
        daemon: Option<DaemonManager>,
        current_frame: Arc<Mutex<Option<RgbaImage>>>,
        data_dir: PathBuf,
        window_title: String,
    ) -> Self {
        // Configure visuals for overlay
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = egui::Color32::TRANSPARENT;
        visuals.panel_fill = egui::Color32::TRANSPARENT;
        cc.egui_ctx.set_visuals(visuals);

        Self {
            state,
            ui: OverlayUI::default(),
            last_frame: Instant::now(),
            hotkeys,
            daemon,
            current_frame,
            data_dir,
            window_configured: false,
            window_title,
        }
    }

    fn process_hotkeys(&mut self) {
        let Some(ref hotkeys) = self.hotkeys else { return };

        for event in hotkeys.poll_events() {
            match event {
                HotkeyEvent::AltPressed => {
                    let mut s = self.state.lock().unwrap();
                    s.show_label_hints = true;
                }

                HotkeyEvent::AltReleased => {
                    let mut s = self.state.lock().unwrap();
                    s.show_label_hints = false;
                }

                HotkeyEvent::InstantCapture(label) => {
                    // ALT+[label key] = instant capture with single label
                    let frame = self.current_frame.lock().unwrap().clone();
                    if let (Some(ref daemon), Some(frame)) = (&self.daemon, frame) {
                        if daemon.send_labeled_frame(&frame, vec![label.clone()]).is_ok() {
                            let mut s = self.state.lock().unwrap();
                            s.status_message = Some((format!("Saved [{}]", label), Instant::now()));
                        }
                    }
                }

                HotkeyEvent::ArmCapture => {
                    let mut s = self.state.lock().unwrap();
                    if !s.armed && !s.new_label_mode {
                        s.armed = true;
                        s.pending_labels.clear();
                        s.status_message = Some(("ARMED - toggle labels, Enter to save".to_string(), Instant::now()));
                    }
                    drop(s);
                    hotkeys.set_armed(true);
                }

                HotkeyEvent::ToggleLabel(label) => {
                    let mut s = self.state.lock().unwrap();
                    if s.armed {
                        if s.pending_labels.contains(&label) {
                            s.pending_labels.retain(|l| l != &label);
                        } else {
                            s.pending_labels.push(label);
                        }
                        let labels = if s.pending_labels.is_empty() {
                            "none".to_string()
                        } else {
                            s.pending_labels.join(", ")
                        };
                        s.status_message = Some((format!("ARMED [{}]", labels), Instant::now()));
                    }
                }

                HotkeyEvent::ArmedSubmit => {
                    let mut s = self.state.lock().unwrap();
                    if s.armed && !s.pending_labels.is_empty() {
                        let labels = s.pending_labels.clone();
                        let frame = self.current_frame.lock().unwrap().clone();

                        if let (Some(ref daemon), Some(frame)) = (&self.daemon, frame) {
                            if daemon.send_labeled_frame(&frame, labels.clone()).is_ok() {
                                s.status_message = Some((format!("Saved [{}]", labels.join(", ")), Instant::now()));
                            }
                        }

                        s.armed = false;
                        s.pending_labels.clear();
                        drop(s);
                        hotkeys.set_armed(false);
                    } else if s.armed {
                        s.status_message = Some(("No labels selected".to_string(), Instant::now()));
                    }
                }

                HotkeyEvent::ArmedCancel => {
                    let mut s = self.state.lock().unwrap();
                    if s.armed {
                        s.armed = false;
                        s.pending_labels.clear();
                        s.status_message = Some(("Cancelled".to_string(), Instant::now()));
                        drop(s);
                        hotkeys.set_armed(false);
                    }
                }

                HotkeyEvent::ArmedClear => {
                    let mut s = self.state.lock().unwrap();
                    if s.armed {
                        s.pending_labels.clear();
                        s.status_message = Some(("ARMED [none]".to_string(), Instant::now()));
                    }
                }

                HotkeyEvent::NewLabelMode => {
                    let mut s = self.state.lock().unwrap();
                    s.new_label_mode = true;
                    s.new_label_buffer.clear();
                    s.armed = false;
                    s.status_message = Some(("Type new label...".to_string(), Instant::now()));
                    drop(s);
                    hotkeys.set_new_label_mode(true);
                    hotkeys.set_armed(false);
                }

                HotkeyEvent::NewLabelChar(c) => {
                    let mut s = self.state.lock().unwrap();
                    s.new_label_buffer.push(c);
                    s.status_message = Some((format!("New label: {}_", s.new_label_buffer), Instant::now()));
                }

                HotkeyEvent::NewLabelBackspace => {
                    let mut s = self.state.lock().unwrap();
                    s.new_label_buffer.pop();
                    s.status_message = Some((format!("New label: {}_", s.new_label_buffer), Instant::now()));
                }

                HotkeyEvent::NewLabelConfirm => {
                    let mut s = self.state.lock().unwrap();
                    let label = s.new_label_buffer.clone();
                    if !label.is_empty() {
                        let frame = self.current_frame.lock().unwrap().clone();
                        if let (Some(ref daemon), Some(frame)) = (&self.daemon, frame) {
                            if daemon.send_labeled_frame(&frame, vec![label.clone()]).is_ok() {
                                s.status_message = Some((format!("Saved [{}]", label), Instant::now()));
                            }
                        }
                    }
                    s.new_label_mode = false;
                    s.new_label_buffer.clear();
                    drop(s);
                    hotkeys.set_new_label_mode(false);
                }

                HotkeyEvent::NewLabelCancel => {
                    let mut s = self.state.lock().unwrap();
                    s.new_label_mode = false;
                    s.new_label_buffer.clear();
                    s.status_message = Some(("Cancelled".to_string(), Instant::now()));
                    drop(s);
                    hotkeys.set_new_label_mode(false);
                }

                HotkeyEvent::ConfirmCorrect => {
                    let mut s = self.state.lock().unwrap();
                    if s.check_in.active {
                        if let (Some(ref daemon), Some(ref frame), Some(ref pred)) =
                            (&self.daemon, &s.check_in.frame, &s.check_in.prediction)
                        {
                            let _ = daemon.send_check_in_response(true, None, None);
                            let _ = daemon.send_labeled_frame(frame, pred.labels.clone());
                            s.status_message = Some(("Confirmed correct".to_string(), Instant::now()));
                        }
                        s.check_in = CheckInState::default();
                    }
                }

                HotkeyEvent::ConfirmWrong => {
                    let mut s = self.state.lock().unwrap();
                    if s.check_in.active {
                        if let Some(ref daemon) = &self.daemon {
                            let _ = daemon.send_check_in_response(false, None, None);
                            s.status_message = Some(("Marked wrong, discarded".to_string(), Instant::now()));
                        }
                        s.check_in = CheckInState::default();
                    }
                }

                HotkeyEvent::Undo => {
                    if let Some(ref daemon) = &self.daemon {
                        if daemon.send_undo().is_ok() {
                            let mut s = self.state.lock().unwrap();
                            s.status_message = Some(("Undo: removed last frame".to_string(), Instant::now()));
                        }
                    }
                }

                HotkeyEvent::SaveAndSuggest => {
                    // Capture current frame and queue for VLM suggestion
                    let frame = self.current_frame.lock().unwrap().clone();
                    if let Some(frame) = frame {
                        let filename = format!("suggest_{}.png", chrono::Utc::now().format("%Y%m%d_%H%M%S"));
                        let path = self.data_dir.join("suggest").join(&filename);

                        // Ensure suggest directory exists
                        if let Some(parent) = path.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }

                        // Save frame
                        if frame.save(&path).is_ok() {
                            // Send suggest request to daemon
                            if let Some(ref daemon) = &self.daemon {
                                let _ = daemon.send_suggest(&path);
                            }

                            let mut s = self.state.lock().unwrap();
                            s.status_message = Some((format!("Queued: {}", filename), Instant::now()));
                        }
                    }
                }
            }
        }
    }

    fn process_daemon_messages(&mut self) {
        let Some(ref daemon) = self.daemon else { return };

        // Update state from daemon
        let daemon_state = daemon.state();
        {
            let mut s = self.state.lock().unwrap();
            s.daemon_connected = daemon_state.connected;
            s.total_frames = daemon_state.total_frames;
            s.frames_since_retrain = daemon_state.frames_since_retrain;
            s.trust_score = daemon_state.trust_score;
            s.is_training = daemon_state.is_training;
        }

        // Process individual messages
        for msg in daemon.poll_messages() {
            match msg {
                IncomingMessage::TrainingComplete { .. } => {
                    let mut s = self.state.lock().unwrap();
                    s.status_message = Some(("Model updated! Reloading...".to_string(), Instant::now()));
                }
                IncomingMessage::TrainingFailed { error } => {
                    let mut s = self.state.lock().unwrap();
                    s.status_message = Some((format!("Training failed: {}", error), Instant::now()));
                }
                _ => {}
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
impl eframe::App for OverlayApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        // Fully transparent - let the Frame backgrounds show through
        [0.0, 0.0, 0.0, 0.0]
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Mark window as configured on first update
        if !self.window_configured {
            self.window_configured = true;
        }

        // Calculate FPS
        let now = Instant::now();
        let delta = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;

        if let Ok(mut state) = self.state.lock() {
            state.fps = 1.0 / delta;

            // Clear old status messages
            if let Some((_, time)) = &state.status_message {
                if time.elapsed() > Duration::from_secs(3) {
                    state.status_message = None;
                }
            }

            // Check for check-in timeout
            if state.check_in.active {
                if let Some(timeout) = state.check_in.timeout {
                    if Instant::now() > timeout {
                        state.check_in = CheckInState::default();
                        state.status_message = Some(("Check-in timeout".to_string(), Instant::now()));
                    }
                }
            }
        }

        // Process hotkeys and daemon messages
        self.process_hotkeys();
        self.process_daemon_messages();

        // Render overlay UI
        self.ui.render(ctx, &self.state);

        ctx.request_repaint_after(Duration::from_millis(16));
    }
}

/// Run the overlay application
pub fn run(
    model_path: PathBuf,
    train_mode: bool,
    data_dir: PathBuf,
    use_gpu: bool,
    daemon_port: u16,
    config: CategoryConfig,
    category: &str,
) -> Result<()> {
    // On Windows, use GDI overlay for proper click-through support
    #[cfg(target_os = "windows")]
    {
        return gdi::run(
            model_path,
            train_mode,
            data_dir,
            use_gpu,
            daemon_port,
            config,
            category,
        );
    }

    // On other platforms, use eframe (which supports click-through properly)
    #[cfg(not(target_os = "windows"))]
    {
        run_eframe(model_path, train_mode, data_dir, use_gpu, daemon_port, config, category)
    }
}

/// Run the overlay using eframe (Linux/macOS)
#[cfg(not(target_os = "windows"))]
fn run_eframe(
    model_path: PathBuf,
    train_mode: bool,
    data_dir: PathBuf,
    use_gpu: bool,
    daemon_port: u16,
    config: CategoryConfig,
    category: &str,
) -> Result<()> {
    // Ensure data directory exists in train mode
    if train_mode {
        std::fs::create_dir_all(&data_dir)?;
    }

    println!("Screenwize Overlay");
    println!("==================");
    println!("Model: {}", model_path.display());
    println!("Mode: {}", if train_mode { "Train" } else { "Watch" });
    if train_mode {
        println!("Data: {}", data_dir.display());
    }
    println!();

    // Find capture target BEFORE starting overlay - fail early if not found
    let capture_source = CaptureSource::find(&config.target)?;
    let (target_x, target_y) = capture_source.position();
    let (target_w, target_h) = capture_source.size();
    println!("Target: {}x{} at ({}, {})", target_w, target_h, target_x, target_y);

    // Convert config labels to (char, String) for UI
    let label_keys_for_state: Vec<(char, String)> = config.labels.mappings.iter()
        .map(|m| (m.key, m.label.clone()))
        .collect();

    // Shared state
    let state = Arc::new(Mutex::new(AppState {
        mode: if train_mode { AppMode::Train } else { AppMode::Watch },
        layout: config.layout.clone(),
        label_keys: label_keys_for_state,
        target_x: target_x as f32,
        target_y: target_y as f32,
        target_width: target_w as f32,
        target_height: target_h as f32,
        ..Default::default()
    }));

    let current_frame = Arc::new(Mutex::new(None::<RgbaImage>));

    // Start hotkey listener (only in train mode)
    let hotkeys = if train_mode {
        // Convert config labels to LabelKey for hotkeys
        let label_keys: Vec<crate::hotkeys::LabelKey> = config.labels.mappings.iter()
            .map(|m| crate::hotkeys::LabelKey::new(m.key, &m.label))
            .collect();

        if label_keys.is_empty() {
            println!("Starting hotkey listener (no labels configured)...");
        } else {
            println!("Starting hotkey listener...");
            println!("  Hold ALT      = show label keys");
            for lk in &label_keys {
                println!("  ALT+{} = {}", lk.key.to_uppercase(), lk.label);
            }
        }
        println!("  ALT+L         = multi-label mode (toggle keys, Enter to save, Esc to cancel)");
        println!("  ALT+SHIFT+L   = type custom label");
        println!("  ALT+SHIFT+Y   = confirm check-in");
        println!("  ALT+SHIFT+N   = reject check-in");
        println!("  ALT+SHIFT+U   = undo last submission");
        println!();

        Some(HotkeyManager::new(label_keys))
    } else {
        None
    };

    // Start daemon (only in train mode)
    let daemon = if train_mode {
        println!("Starting training daemon...");
        match DaemonManager::new(
            &model_path.with_extension("pt"),
            &data_dir,
            "127.0.0.1",
            daemon_port,
            config.training.thresholds.frames,
            use_gpu,
            category,
            config.suggest.prompt.as_deref(),
        ) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("Failed to start daemon: {}", e);
                None
            }
        }
    } else {
        None
    };

    // Spawn inference thread
    let state_clone = Arc::clone(&state);
    let current_frame_clone = Arc::clone(&current_frame);
    let model_path_clone = model_path.clone();
    let daemon_for_inference = daemon.as_ref().map(|_| ());  // Just check if we have daemon
    let target_config = config.target.clone();

    std::thread::spawn(move || {
        run_inference_loop(
            state_clone,
            current_frame_clone,
            model_path_clone,
            daemon_for_inference.is_some(),
            target_config,
        );
    });

    // Get screen dimensions for overlay window
    let (screen_width, screen_height) = match xcap::Monitor::all() {
        Ok(monitors) => {
            monitors.iter()
                .find(|m| m.is_primary())
                .or_else(|| monitors.first())
                .map(|m| (m.width() as f32, m.height() as f32))
                .unwrap_or((1920.0, 1080.0))
        }
        Err(_) => (1920.0, 1080.0),
    };

    // Window options - transparent overlay
    // Note: mouse_passthrough breaks window visibility on Windows
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top()
            .with_position([0.0, 0.0])
            .with_inner_size([screen_width, screen_height]),
        ..Default::default()
    };

    println!("Creating overlay window ({}x{})...", screen_width, screen_height);

    let data_dir_clone = data_dir.clone();
    let window_title = "Screenwize".to_string();
    let window_title_clone = window_title.clone();
    let result = eframe::run_native(
        &window_title,
        options,
        Box::new(move |cc| {
            println!("Initializing app...");
            Ok(Box::new(OverlayApp::new(
                cc,
                state,
                hotkeys,
                daemon,
                current_frame,
                data_dir_clone,
                window_title_clone,
            )))
        }),
    );

    println!("Window closed or error: {:?}", result.is_ok());
    result.map_err(|e| anyhow::anyhow!("eframe error: {}", e))
}

#[cfg(not(target_os = "windows"))]
fn run_inference_loop(
    state: Arc<Mutex<AppState>>,
    current_frame: Arc<Mutex<Option<RgbaImage>>>,
    model_path: PathBuf,
    train_mode: bool,
    target: TargetConfig,
) {
    // Load model
    let mut classifier = match Classifier::new(&model_path) {
        Ok(c) => {
            if let Ok(mut s) = state.lock() {
                s.model_loaded = true;
            }
            c
        }
        Err(e) => {
            if let Ok(mut s) = state.lock() {
                s.error = Some(format!("Failed to load model: {}", e));
            }
            return;
        }
    };

    // Screen capture setup based on target config
    let capture_source: CaptureSource = match target.target_type {
        TargetType::Window => {
            // Find window by title and/or executable
            let windows = match xcap::Window::all() {
                Ok(w) => w,
                Err(e) => {
                    if let Ok(mut s) = state.lock() {
                        s.error = Some(format!("Failed to enumerate windows: {}", e));
                    }
                    return;
                }
            };

            let title_lower = target.title.as_ref().map(|t| t.to_lowercase());
            let exe_lower = target.executable.as_ref().map(|e| e.to_lowercase());

            // If no filters, use primary monitor as fallback
            if title_lower.is_none() && exe_lower.is_none() {
                println!("No window target specified, using primary monitor");
                match get_primary_monitor() {
                    Ok(m) => CaptureSource::Monitor(m),
                    Err(e) => {
                        if let Ok(mut s) = state.lock() {
                            s.error = Some(e.to_string());
                        }
                        return;
                    }
                }
            } else {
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
                        CaptureSource::Window(w)
                    }
                    None => {
                        let filter_desc = match (&target.title, &target.executable) {
                            (Some(t), Some(e)) => format!("title=\"{}\" exe=\"{}\"", t, e),
                            (Some(t), None) => format!("title=\"{}\"", t),
                            (None, Some(e)) => format!("exe=\"{}\"", e),
                            (None, None) => unreachable!(),
                        };
                        println!("No window matching {} found. Available windows:", filter_desc);
                        if let Ok(windows) = xcap::Window::all() {
                            for w in windows.iter().take(20) {
                                if !w.title().is_empty() {
                                    println!("  - \"{}\" [{}]", w.title(), w.app_name());
                                }
                            }
                        }
                        if let Ok(mut s) = state.lock() {
                            s.error = Some(format!("No window matching {}", filter_desc));
                        }
                        return;
                    }
                }
            }
        }
        TargetType::Monitor => {
            // Find monitor by title if specified, otherwise primary
            let monitors = match xcap::Monitor::all() {
                Ok(m) => m,
                Err(e) => {
                    if let Ok(mut s) = state.lock() {
                        s.error = Some(format!("Failed to enumerate monitors: {}", e));
                    }
                    return;
                }
            };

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
                    CaptureSource::Monitor(m)
                }
                None => {
                    if let Ok(mut s) = state.lock() {
                        s.error = Some("No monitors found".to_string());
                    }
                    return;
                }
            }
        }
    };

    // Set target position and dimensions for UI positioning
    let (target_x, target_y) = capture_source.position();
    let (target_w, target_h) = capture_source.size();
    {
        let mut s = state.lock().unwrap();
        s.target_x = target_x as f32;
        s.target_y = target_y as f32;
        s.target_width = target_w as f32;
        s.target_height = target_h as f32;
    }
    println!("Target: {}x{} at ({}, {})", target_w, target_h, target_x, target_y);

    // Track for check-ins
    let mut frames_since_check_in = 0u32;
    let mut last_model_check = Instant::now();

    loop {
        let start = Instant::now();

        // Capture screen/window
        let capture = match capture_source.capture_image() {
            Ok(img) => img,
            Err(_) => {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
        };

        // Store current frame for capture
        *current_frame.lock().unwrap() = Some(capture.clone());

        // Run inference
        match classifier.predict(&capture) {
            Ok(prediction) => {
                let mut s = state.lock().unwrap();
                s.prediction = Some(prediction.clone());
                s.error = None;

                // Check-in logic (only in train mode, after enough frames collected)
                // Wait until we have at least 20 frames before asking for check-ins
                if train_mode && s.total_frames >= 20 && !s.check_in.active && !s.armed && !s.new_label_mode {
                    frames_since_check_in += 1;

                    // Adaptive check-in rate based on trust (much less frequent)
                    let check_in_interval = if s.trust_score < 0.3 {
                        300  // Low trust: every 30 seconds
                    } else if s.trust_score < 0.7 {
                        600  // Medium trust: every minute
                    } else {
                        1500 // High trust: every 2.5 minutes
                    };

                    if frames_since_check_in >= check_in_interval {
                        s.check_in = CheckInState {
                            active: true,
                            frame: Some(capture.clone()),
                            prediction: Some(prediction),
                            timeout: None,
                        };
                        frames_since_check_in = 0;
                    }
                }
            }
            Err(e) => {
                if let Ok(mut s) = state.lock() {
                    s.error = Some(format!("Inference error: {}", e));
                }
            }
        }

        // Check for model updates (hot-reload every 5 seconds)
        if last_model_check.elapsed() > Duration::from_secs(5) {
            last_model_check = Instant::now();
            match classifier.reload_if_changed() {
                Ok(true) => {
                    println!("Model reloaded!");
                    if let Ok(mut s) = state.lock() {
                        s.status_message = Some(("Model updated!".to_string(), Instant::now()));
                    }
                }
                Ok(false) => {}  // No change
                Err(e) => {
                    eprintln!("Failed to reload model: {}", e);
                }
            }
        }

        // Target ~10 FPS for inference
        let elapsed = start.elapsed();
        if elapsed < Duration::from_millis(100) {
            std::thread::sleep(Duration::from_millis(100) - elapsed);
        }
    }
}

/// Simple app for layout preview - no inference, no daemon
struct LayoutPreviewApp {
    state: Arc<Mutex<AppState>>,
    ui: OverlayUI,
    window_configured: bool,
    window_title: String,
}

impl LayoutPreviewApp {
    fn new(cc: &eframe::CreationContext<'_>, state: Arc<Mutex<AppState>>, window_title: String) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = egui::Color32::TRANSPARENT;
        visuals.panel_fill = egui::Color32::TRANSPARENT;
        cc.egui_ctx.set_visuals(visuals);

        Self {
            state,
            ui: OverlayUI::default(),
            window_configured: false,
            window_title,
        }
    }
}

impl eframe::App for LayoutPreviewApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Mark window as configured on first update
        if !self.window_configured {
            self.window_configured = true;
        }

        self.ui.render(ctx, &self.state);
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

/// Run layout preview with fake data
pub fn run_layout_preview(
    config: CategoryConfig,
    show_check_in: bool,
    show_hints: bool,
    status_msg: Option<String>,
    error_msg: Option<String>,
) -> Result<()> {
    use crate::inference::Prediction;

    // Get primary monitor position and dimensions
    let (mon_x, mon_y, width, height) = match xcap::Monitor::all() {
        Ok(monitors) => {
            monitors.iter()
                .find(|m| m.is_primary())
                .or_else(|| monitors.first())
                .map(|m| (m.x() as f32, m.y() as f32, m.width() as f32, m.height() as f32))
                .unwrap_or((0.0, 0.0, 1920.0, 1080.0))
        }
        Err(_) => (0.0, 0.0, 1920.0, 1080.0),
    };

    println!("Target: {}x{} at ({}, {})", width, height, mon_x, mon_y);
    println!();
    println!("Press Escape or close window to exit");

    // Create a mock gradient image for check-in preview
    let mock_frame = if show_check_in {
        let mut img = RgbaImage::new(320, 180);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            // Purple gradient
            let r = (128.0 + (x as f32 / 320.0) * 80.0) as u8;
            let g = (50.0 + (y as f32 / 180.0) * 50.0) as u8;
            let b = (180.0 + (x as f32 / 320.0) * 75.0) as u8;
            *pixel = image::Rgba([r, g, b, 255]);
        }
        Some(img)
    } else {
        None
    };

    // Create fake state
    let state = Arc::new(Mutex::new(AppState {
        mode: AppMode::Train,
        prediction: Some(Prediction {
            labels: vec!["gameplay".to_string(), "boss".to_string()],
            confidences: vec![
                ("gameplay".to_string(), 0.92),
                ("boss".to_string(), 0.87),
                ("dps".to_string(), 0.34),
            ],
            multi_label: true,
        }),
        model_loaded: true,
        show_label_hints: show_hints,
        check_in: if show_check_in {
            CheckInState {
                active: true,
                frame: mock_frame,
                prediction: Some(Prediction {
                    labels: vec!["menu".to_string()],
                    confidences: vec![("menu".to_string(), 0.95)],
                    multi_label: true,
                }),
                timeout: None,
            }
        } else {
            CheckInState::default()
        },
        status_message: status_msg.map(|msg| (msg, Instant::now())),
        error: error_msg,
        layout: config.layout.clone(),
        target_x: mon_x,
        target_y: mon_y,
        target_width: width,
        target_height: height,
        ..Default::default()
    }));

    // Window options - transparent overlay
    // Note: mouse_passthrough breaks window visibility on Windows
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top()
            .with_position([0.0, 0.0])
            .with_inner_size([width, height]),
        ..Default::default()
    };

    let window_title = "Screenwize Layout Preview".to_string();
    let window_title_clone = window_title.clone();
    eframe::run_native(
        &window_title,
        options,
        Box::new(move |cc| {
            Ok(Box::new(LayoutPreviewApp::new(cc, state, window_title_clone)))
        }),
    ).map_err(|e| anyhow::anyhow!("eframe error: {}", e))
}
