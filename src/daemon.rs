//! Python daemon process management and WebSocket IPC

use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result};

use crate::python::find_python;
use base64::Engine;
use crossbeam_channel::{Receiver, Sender, bounded};
use image::RgbaImage;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tungstenite::{connect, Message, WebSocket, stream::MaybeTlsStream};

/// Messages sent to the daemon
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum OutgoingMessage {
    #[serde(rename = "labeled_frame")]
    LabeledFrame {
        image: String,  // base64
        labels: Vec<String>,
    },
    #[serde(rename = "check_in_response")]
    CheckInResponse {
        correct: bool,
        labels: Option<Vec<String>>,
        image: Option<String>,
    },
    #[serde(rename = "force_retrain")]
    ForceRetrain,
    #[serde(rename = "get_state")]
    GetState,
    #[serde(rename = "ping")]
    Ping,
    #[serde(rename = "undo_last")]
    UndoLast,
    #[serde(rename = "suggest")]
    Suggest {
        image_path: String,
    },
}

/// Messages received from the daemon
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum IncomingMessage {
    #[serde(rename = "state")]
    State {
        total_frames: u32,
        frames_since_retrain: u32,
        retrain_threshold: u32,
        trust_score: f32,
        is_training: bool,
        classes: Vec<String>,
        model_path: String,
    },
    #[serde(rename = "frame_saved")]
    FrameSaved {
        total_frames: u32,
        frames_since_retrain: u32,
    },
    #[serde(rename = "trust_updated")]
    TrustUpdated {
        trust_score: f32,
    },
    #[serde(rename = "training_started")]
    TrainingStarted,
    #[serde(rename = "training_complete")]
    TrainingComplete {
        model_path: String,
    },
    #[serde(rename = "training_failed")]
    TrainingFailed {
        error: String,
    },
    #[serde(rename = "pong")]
    Pong,
    #[serde(rename = "frame_undone")]
    FrameUndone {
        filename: String,
        total_frames: u32,
        frames_since_retrain: u32,
    },
    #[serde(rename = "undo_failed")]
    UndoFailed {
        reason: String,
    },
}

/// Daemon state shared with UI
#[derive(Debug, Clone, Default)]
pub struct DaemonState {
    pub connected: bool,
    pub total_frames: u32,
    pub frames_since_retrain: u32,
    pub retrain_threshold: u32,
    pub trust_score: f32,
    pub is_training: bool,
    pub classes: Vec<String>,
    pub model_updated: bool,  // Flag to trigger hot-reload
    pub last_error: Option<String>,
}

/// Manages the Python daemon process and WebSocket connection
pub struct DaemonManager {
    state: Arc<Mutex<DaemonState>>,
    outgoing_tx: Sender<OutgoingMessage>,
    incoming_rx: Receiver<IncomingMessage>,
    running: Arc<AtomicBool>,
}

/// Check if a port is already in use
fn is_port_in_use(host: &str, port: u16) -> bool {
    TcpListener::bind((host, port)).is_err()
}

impl DaemonManager {
    /// Spawn daemon and connect
    pub fn new(
        model_path: &Path,
        data_dir: &Path,
        host: &str,
        port: u16,
        retrain_every: u32,
        use_gpu: bool,
        category: &str,
        suggest_prompt: Option<&str>,
    ) -> Result<Self> {
        // Check if port is already in use
        if is_port_in_use(host, port) {
            anyhow::bail!(
                "Port {} is already in use. Another daemon may be running.\n\
                 Kill it with: taskkill /F /PID $(netstat -ano | findstr :{} | awk '{{print $5}}')\n\
                 Or use a different port with --port",
                port, port
            );
        }

        let state = Arc::new(Mutex::new(DaemonState::default()));
        let running = Arc::new(AtomicBool::new(true));

        let (outgoing_tx, outgoing_rx) = bounded::<OutgoingMessage>(100);
        let (incoming_tx, incoming_rx) = bounded::<IncomingMessage>(100);

        // Spawn daemon process manager thread
        let state_clone = Arc::clone(&state);
        let running_clone = Arc::clone(&running);
        let model_path = model_path.to_path_buf();
        let data_dir = data_dir.to_path_buf();
        let host = host.to_string();
        let category = category.to_string();
        let suggest_prompt = suggest_prompt.map(|s| s.to_string());

        thread::spawn(move || {
            daemon_manager_thread(
                state_clone,
                running_clone,
                outgoing_rx,
                incoming_tx,
                model_path,
                data_dir,
                host,
                port,
                retrain_every,
                use_gpu,
                category,
                suggest_prompt,
            );
        });

        Ok(Self {
            state,
            outgoing_tx,
            incoming_rx,
            running,
        })
    }

    /// Get current daemon state
    pub fn state(&self) -> DaemonState {
        self.state.lock().clone()
    }

    /// Check for incoming messages (non-blocking)
    pub fn poll_messages(&self) -> Vec<IncomingMessage> {
        let mut messages = Vec::new();
        while let Ok(msg) = self.incoming_rx.try_recv() {
            messages.push(msg);
        }
        messages
    }

    /// Send a labeled frame to the daemon
    pub fn send_labeled_frame(&self, image: &RgbaImage, labels: Vec<String>) -> Result<()> {
        let mut png_data = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png_data);
        image.write_with_encoder(encoder)?;

        let image_b64 = base64::engine::general_purpose::STANDARD.encode(&png_data);

        self.outgoing_tx.send(OutgoingMessage::LabeledFrame {
            image: image_b64,
            labels,
        })?;

        Ok(())
    }

    /// Undo the last submitted frame
    pub fn send_undo(&self) -> Result<()> {
        self.outgoing_tx.send(OutgoingMessage::UndoLast)?;
        Ok(())
    }

    /// Queue a frame for VLM suggestion
    pub fn send_suggest(&self, image_path: &Path) -> Result<()> {
        self.outgoing_tx.send(OutgoingMessage::Suggest {
            image_path: image_path.to_string_lossy().to_string(),
        })?;
        Ok(())
    }

    /// Send check-in response
    pub fn send_check_in_response(
        &self,
        correct: bool,
        labels: Option<Vec<String>>,
        image: Option<&RgbaImage>,
    ) -> Result<()> {
        let image_b64 = image.map(|img| {
            let mut png_data = Vec::new();
            let encoder = image::codecs::png::PngEncoder::new(&mut png_data);
            img.write_with_encoder(encoder).ok();
            base64::engine::general_purpose::STANDARD.encode(&png_data)
        });

        self.outgoing_tx.send(OutgoingMessage::CheckInResponse {
            correct,
            labels,
            image: image_b64,
        })?;

        Ok(())
    }

    /// Request retraining
    pub fn force_retrain(&self) -> Result<()> {
        self.outgoing_tx.send(OutgoingMessage::ForceRetrain)?;
        Ok(())
    }

    /// Clear the model_updated flag after hot-reload
    pub fn clear_model_updated(&self) {
        self.state.lock().model_updated = false;
    }

    /// Check if model was updated
    pub fn model_updated(&self) -> bool {
        self.state.lock().model_updated
    }
}

impl Drop for DaemonManager {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
    }
}

fn daemon_manager_thread(
    state: Arc<Mutex<DaemonState>>,
    running: Arc<AtomicBool>,
    outgoing_rx: Receiver<OutgoingMessage>,
    incoming_tx: Sender<IncomingMessage>,
    model_path: std::path::PathBuf,
    data_dir: std::path::PathBuf,
    host: String,
    port: u16,
    retrain_every: u32,
    use_gpu: bool,
    category: String,
    suggest_prompt: Option<String>,
) {
    let mut daemon_process: Option<Child> = None;
    let mut ws: Option<WebSocket<MaybeTlsStream<TcpStream>>> = None;

    while running.load(Ordering::SeqCst) {
        // Ensure daemon is running
        let daemon_alive = daemon_process
            .as_mut()
            .map(|p| p.try_wait().ok().flatten().is_none())
            .unwrap_or(false);

        if !daemon_alive {
            // Kill old process if exists
            if let Some(mut p) = daemon_process.take() {
                let _ = p.kill();
            }

            // Spawn new daemon
            println!("Starting Python daemon...");
            match spawn_daemon(&model_path, &data_dir, &host, port, retrain_every, use_gpu, &category, suggest_prompt.as_deref()) {
                Ok(p) => {
                    daemon_process = Some(p);
                    // Wait for daemon to start
                    thread::sleep(Duration::from_secs(2));
                }
                Err(e) => {
                    state.lock().last_error = Some(format!("Failed to spawn daemon: {}", e));
                    thread::sleep(Duration::from_secs(5));
                    continue;
                }
            }
        }

        // Ensure WebSocket is connected
        if ws.is_none() {
            let url = format!("ws://{}:{}", host, port);
            match connect(&url) {
                Ok((socket, _)) => {
                    println!("Connected to daemon at {}", url);
                    ws = Some(socket);
                    state.lock().connected = true;

                    // Request initial state
                    if let Some(ref mut socket) = ws {
                        let msg = serde_json::to_string(&OutgoingMessage::GetState).unwrap();
                        let _ = socket.send(Message::Text(msg));
                    }
                }
                Err(e) => {
                    state.lock().connected = false;
                    state.lock().last_error = Some(format!("WebSocket connect failed: {}", e));
                    thread::sleep(Duration::from_secs(2));
                    continue;
                }
            }
        }

        // Handle outgoing messages
        while let Ok(msg) = outgoing_rx.try_recv() {
            if let Some(ref mut socket) = ws {
                let json = serde_json::to_string(&msg).unwrap();
                if socket.send(Message::Text(json)).is_err() {
                    ws = None;
                    state.lock().connected = false;
                    break;
                }
            }
        }

        // Handle incoming messages
        if let Some(ref mut socket) = ws {
            // Set non-blocking for read
            if let MaybeTlsStream::Plain(ref s) = socket.get_ref() {
                let _ = s.set_nonblocking(true);
            }

            match socket.read() {
                Ok(Message::Text(text)) => {
                    if let Ok(msg) = serde_json::from_str::<IncomingMessage>(&text) {
                        // Update state based on message
                        match &msg {
                            IncomingMessage::State {
                                total_frames,
                                frames_since_retrain,
                                retrain_threshold,
                                trust_score,
                                is_training,
                                classes,
                                ..
                            } => {
                                let mut s = state.lock();
                                s.total_frames = *total_frames;
                                s.frames_since_retrain = *frames_since_retrain;
                                s.retrain_threshold = *retrain_threshold;
                                s.trust_score = *trust_score;
                                s.is_training = *is_training;
                                s.classes = classes.clone();
                            }
                            IncomingMessage::FrameSaved {
                                total_frames,
                                frames_since_retrain,
                            } => {
                                let mut s = state.lock();
                                s.total_frames = *total_frames;
                                s.frames_since_retrain = *frames_since_retrain;
                            }
                            IncomingMessage::TrustUpdated { trust_score } => {
                                state.lock().trust_score = *trust_score;
                            }
                            IncomingMessage::TrainingStarted => {
                                state.lock().is_training = true;
                            }
                            IncomingMessage::TrainingComplete { .. } => {
                                let mut s = state.lock();
                                s.is_training = false;
                                s.model_updated = true;
                            }
                            IncomingMessage::TrainingFailed { error } => {
                                let mut s = state.lock();
                                s.is_training = false;
                                s.last_error = Some(error.clone());
                            }
                            IncomingMessage::FrameUndone {
                                total_frames,
                                frames_since_retrain,
                                ..
                            } => {
                                let mut s = state.lock();
                                s.total_frames = *total_frames;
                                s.frames_since_retrain = *frames_since_retrain;
                            }
                            IncomingMessage::UndoFailed { reason } => {
                                state.lock().last_error = Some(reason.clone());
                            }
                            _ => {}
                        }

                        let _ = incoming_tx.send(msg);
                    }
                }
                Ok(Message::Close(_)) => {
                    ws = None;
                    state.lock().connected = false;
                }
                Err(tungstenite::Error::Io(ref e))
                    if e.kind() == std::io::ErrorKind::WouldBlock =>
                {
                    // No data available, that's fine
                }
                Err(_) => {
                    ws = None;
                    state.lock().connected = false;
                }
                _ => {}
            }
        }

        thread::sleep(Duration::from_millis(10));
    }

    // Cleanup
    if let Some(mut p) = daemon_process {
        let _ = p.kill();
    }
}

fn spawn_daemon(
    model_path: &Path,
    data_dir: &Path,
    host: &str,
    port: u16,
    retrain_every: u32,
    use_gpu: bool,
    category: &str,
    suggest_prompt: Option<&str>,
) -> Result<Child> {
    let python = find_python().context("Failed to find Python for daemon")?;

    let mut cmd = Command::new(&python);
    cmd.arg("-m")
        .arg("screenwize.cli")
        .arg("daemon")
        .arg("-m").arg(model_path)
        .arg("-d").arg(data_dir)
        .arg("-c").arg(category)
        .arg("--host").arg(host)
        .arg("--port").arg(port.to_string())
        .arg("--retrain-every").arg(retrain_every.to_string())
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");

    if let Some(prompt) = suggest_prompt {
        cmd.arg("--suggest-prompt").arg(prompt);
    }

    if use_gpu {
        cmd.arg("--gpu");
    }

    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().context("Failed to spawn Python daemon")?;

    // Spawn thread to print daemon output
    if let Some(stdout) = child.stdout.take() {
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                println!("[daemon] {}", line);
            }
        });
    }

    if let Some(stderr) = child.stderr.take() {
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                eprintln!("[daemon] {}", line);
            }
        });
    }

    Ok(child)
}
