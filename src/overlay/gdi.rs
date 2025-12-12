//! GDI-based overlay for transparent click-through rendering
//!
//! Uses Win32 layered windows with GDI for proper click-through support.

#![cfg(target_os = "windows")]

use std::mem::zeroed;
use std::sync::{Arc, Mutex};
use std::ffi::c_void;

use anyhow::{Context, Result};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION, CreateCompatibleDC, CreateDIBSection,
    CreateFontW, DeleteDC, DeleteObject, GetTextMetricsW, SelectObject, SetBkMode, SetTextColor,
    TextOutW, GetTextExtentPoint32W, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
    HBITMAP, HDC, HFONT, TEXTMETRICW, TRANSPARENT, FW_NORMAL, FW_BOLD, DEFAULT_CHARSET,
    OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, FF_MODERN,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, GetWindowRect, LoadCursorW,
    PeekMessageW, PostQuitMessage, RegisterClassW, SetWindowPos, ShowWindow,
    TranslateMessage, UpdateLayeredWindow, CS_HREDRAW, CS_VREDRAW, HWND_TOPMOST, IDC_ARROW,
    MSG, PM_REMOVE, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SW_SHOWNOACTIVATE,
    ULW_ALPHA, WM_DESTROY, WM_MOUSEACTIVATE, WM_NCHITTEST, MA_NOACTIVATE, HTTRANSPARENT,
    WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::overlay::{AppMode, AppState, CaptureSource};

/// GDI overlay window with per-pixel alpha
pub struct GdiOverlay {
    hwnd: HWND,
    width: i32,
    height: i32,
    state: Arc<Mutex<AppState>>,
    bitmap: HBITMAP,
    pixels: *mut u32,
    dc: HDC,
    font: HFONT,
    font_bold: HFONT,
    font_ascent: i32,
    font_bold_ascent: i32,
}

unsafe impl Send for GdiOverlay {}
unsafe impl Sync for GdiOverlay {}

/// Create a null-terminated wide string for font name
fn create_font_name(name: &str) -> Vec<u16> {
    name.encode_utf16().chain(std::iter::once(0)).collect()
}

impl GdiOverlay {
    /// Create a new overlay window
    pub fn new(
        state: Arc<Mutex<AppState>>,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<Self> {
        unsafe {
            // Register window class
            let class_name = w!("ScreenwizeGdiOverlay");
            let hinstance = GetModuleHandleW(None).context("Failed to get module handle")?;

            let wc = WNDCLASSW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wnd_proc),
                hInstance: hinstance.into(),
                lpszClassName: class_name,
                hCursor: LoadCursorW(None, IDC_ARROW).ok().unwrap_or_default(),
                ..Default::default()
            };

            RegisterClassW(&wc);

            // Create layered, transparent, topmost window
            let ex_style = WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOPMOST
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE;

            let hwnd = CreateWindowExW(
                ex_style,
                class_name,
                w!("Screenwize Overlay"),
                WS_POPUP,
                x,
                y,
                width,
                height,
                None,
                None,
                hinstance,
                None,
            )
            .context("Failed to create overlay window")?;

            // Ensure topmost
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
            .ok();

            // Create DIB section for per-pixel alpha
            let screen_dc = windows::Win32::Graphics::Gdi::GetDC(None);
            let dc = CreateCompatibleDC(screen_dc);
            windows::Win32::Graphics::Gdi::ReleaseDC(None, screen_dc);

            let mut bmi: BITMAPINFO = zeroed();
            bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
            bmi.bmiHeader.biWidth = width;
            bmi.bmiHeader.biHeight = -height; // Top-down DIB
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB.0 as u32;

            let mut pixels: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut pixels, None, 0)
                .context("Failed to create DIB section")?;

            SelectObject(dc, bitmap);

            // Create fonts - try Hack, fall back to Consolas, then system monospace
            // 16 pixels at 96 DPI = 12pt
            let font_height = -16; // Negative for character height
            let font_name = create_font_name("Hack");
            let font_pcwstr = PCWSTR::from_raw(font_name.as_ptr());

            let font = CreateFontW(
                font_height,
                0, // width (0 = auto)
                0, // escapement
                0, // orientation
                FW_NORMAL.0 as i32,
                0, // italic
                0, // underline
                0, // strikeout
                DEFAULT_CHARSET.0 as u32,
                OUT_DEFAULT_PRECIS.0 as u32,
                CLIP_DEFAULT_PRECIS.0 as u32,
                ANTIALIASED_QUALITY.0 as u32,
                (DEFAULT_PITCH.0 | FF_MODERN.0) as u32,
                font_pcwstr,
            );

            let font_bold = CreateFontW(
                font_height,
                0,
                0,
                0,
                FW_BOLD.0 as i32,
                0,
                0,
                0,
                DEFAULT_CHARSET.0 as u32,
                OUT_DEFAULT_PRECIS.0 as u32,
                CLIP_DEFAULT_PRECIS.0 as u32,
                ANTIALIASED_QUALITY.0 as u32,
                (DEFAULT_PITCH.0 | FF_MODERN.0) as u32,
                font_pcwstr,
            );

            // Measure font metrics for baseline alignment
            let mut tm: TEXTMETRICW = zeroed();
            SelectObject(dc, font);
            GetTextMetricsW(dc, &mut tm);
            let font_ascent = tm.tmAscent;

            SelectObject(dc, font_bold);
            GetTextMetricsW(dc, &mut tm);
            let font_bold_ascent = tm.tmAscent;

            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);

            Ok(Self {
                hwnd,
                width,
                height,
                state,
                bitmap,
                pixels: pixels as *mut u32,
                dc,
                font,
                font_bold,
                font_ascent,
                font_bold_ascent,
            })
        }
    }

    /// Render the overlay
    pub fn render(&mut self) -> Result<()> {
        let state = match self.state.lock() {
            Ok(s) => s.clone(),
            Err(_) => return Ok(()),
        };

        unsafe {
            // Clear to transparent
            let pixel_count = (self.width * self.height) as usize;
            std::ptr::write_bytes(self.pixels, 0, pixel_count);

            // Draw UI elements
            self.draw_prediction(&state);

            if state.show_label_hints && state.mode == AppMode::Train {
                self.draw_label_hints(&state);
            }

            if let Some((ref msg, _)) = state.status_message {
                self.draw_status(msg);
            }

            if let Some(ref err) = state.error {
                self.draw_error(err);
            }

            // Update layered window
            let mut window_rect: RECT = zeroed();
            GetWindowRect(self.hwnd, &mut window_rect).ok();

            let size = SIZE {
                cx: self.width,
                cy: self.height,
            };
            let pos = POINT {
                x: window_rect.left,
                y: window_rect.top,
            };
            let src_pos = POINT { x: 0, y: 0 };
            let blend = BLENDFUNCTION {
                BlendOp: AC_SRC_OVER as u8,
                BlendFlags: 0,
                SourceConstantAlpha: 255,
                AlphaFormat: AC_SRC_ALPHA as u8,
            };

            let screen_dc = windows::Win32::Graphics::Gdi::GetDC(None);
            UpdateLayeredWindow(
                self.hwnd,
                screen_dc,
                Some(&pos),
                Some(&size),
                self.dc,
                Some(&src_pos),
                COLORREF(0),
                Some(&blend),
                ULW_ALPHA,
            )
            .ok();
            windows::Win32::Graphics::Gdi::ReleaseDC(None, screen_dc);
        }

        Ok(())
    }

    fn set_pixel(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8, a: u8) {
        if x >= 0 && x < self.width && y >= 0 && y < self.height {
            let idx = (y * self.width + x) as usize;
            unsafe {
                // BGRA format with premultiplied alpha
                let pa = a as u32;
                let pr = (r as u32 * pa / 255) as u8;
                let pg = (g as u32 * pa / 255) as u8;
                let pb = (b as u32 * pa / 255) as u8;
                *self.pixels.add(idx) = ((a as u32) << 24) | ((pr as u32) << 16) | ((pg as u32) << 8) | (pb as u32);
            }
        }
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, r: u8, g: u8, b: u8, a: u8) {
        for py in y..(y + h) {
            for px in x..(x + w) {
                self.set_pixel(px, py, r, g, b, a);
            }
        }
    }

    /// Draw text using GDI font rendering, blended over existing content
    fn draw_text(&mut self, x: i32, y: i32, text: &str, r: u8, g: u8, b: u8, a: u8, bold: bool) {
        if text.is_empty() {
            return;
        }

        unsafe {
            let font = if bold { self.font_bold } else { self.font };
            let old_font = SelectObject(self.dc, font);

            let wide: Vec<u16> = text.encode_utf16().collect();
            let mut size: SIZE = zeroed();
            let _ = GetTextExtentPoint32W(self.dc, &wide, &mut size);

            let left = x.max(0);
            let top = y.max(0);
            let right = (x + size.cx + 1).min(self.width);
            let bottom = (y + size.cy + 1).min(self.height);

            // Store current pixels and clear region for GDI
            let region_width = (right - left) as usize;
            let region_height = (bottom - top) as usize;
            let mut saved: Vec<u32> = vec![0; region_width * region_height];

            for py in top..bottom {
                for px in left..right {
                    let idx = (py * self.width + px) as usize;
                    let bg_idx = ((py - top) as usize) * region_width + ((px - left) as usize);
                    saved[bg_idx] = *self.pixels.add(idx);
                    *self.pixels.add(idx) = 0; // Clear for GDI
                }
            }

            // Render white text - GDI will write RGB but not alpha
            SetBkMode(self.dc, TRANSPARENT);
            SetTextColor(self.dc, COLORREF(0x00FFFFFF));
            let _ = TextOutW(self.dc, x, y, &wide);

            // Blend text over saved pixels
            for py in top..bottom {
                for px in left..right {
                    let idx = (py * self.width + px) as usize;
                    let bg_idx = ((py - top) as usize) * region_width + ((px - left) as usize);

                    let gdi_pixel = *self.pixels.add(idx);
                    let saved_pixel = saved[bg_idx];

                    // GDI wrote RGB (BGRA format: B at low byte)
                    let gdi_b = (gdi_pixel & 0xFF) as u8;
                    let gdi_g = ((gdi_pixel >> 8) & 0xFF) as u8;
                    let gdi_r = ((gdi_pixel >> 16) & 0xFF) as u8;

                    // Use luminance as text coverage (ClearType may have different RGB)
                    let coverage = ((gdi_r as u32 * 299 + gdi_g as u32 * 587 + gdi_b as u32 * 114) / 1000) as u8;

                    if coverage > 0 {
                        // Get saved background (already premultiplied)
                        let bg_b = (saved_pixel & 0xFF) as u8;
                        let bg_g = ((saved_pixel >> 8) & 0xFF) as u8;
                        let bg_r = ((saved_pixel >> 16) & 0xFF) as u8;
                        let bg_a = ((saved_pixel >> 24) & 0xFF) as u8;

                        // Text alpha is coverage scaled by requested alpha
                        let text_a = ((coverage as u32 * a as u32) / 255) as u8;

                        // Porter-Duff "over" compositing with premultiplied alpha
                        // out = src + dst * (1 - src_alpha)
                        let inv_a = 255 - text_a;

                        // Premultiply text color by text alpha
                        let text_r_pm = (r as u32 * text_a as u32 / 255) as u8;
                        let text_g_pm = (g as u32 * text_a as u32 / 255) as u8;
                        let text_b_pm = (b as u32 * text_a as u32 / 255) as u8;

                        // Composite (bg is already premultiplied)
                        let out_r = text_r_pm.saturating_add((bg_r as u32 * inv_a as u32 / 255) as u8);
                        let out_g = text_g_pm.saturating_add((bg_g as u32 * inv_a as u32 / 255) as u8);
                        let out_b = text_b_pm.saturating_add((bg_b as u32 * inv_a as u32 / 255) as u8);
                        let out_a = text_a.saturating_add((bg_a as u32 * inv_a as u32 / 255) as u8);

                        *self.pixels.add(idx) = ((out_a as u32) << 24) | ((out_r as u32) << 16) | ((out_g as u32) << 8) | (out_b as u32);
                    } else {
                        // No text here, restore background
                        *self.pixels.add(idx) = saved_pixel;
                    }
                }
            }

            SelectObject(self.dc, old_font);
        }
    }

    fn draw_prediction(&mut self, state: &AppState) {
        // No background - just floating text and dot
        let text_y = 14;

        // Green color for "live" and "loading"
        let green = (34u8, 197u8, 94u8);
        let dim_green = (100u8, 150u8, 100u8);

        // "live" text in green
        let live_x = 26;
        self.draw_text(live_x, text_y, "live", green.0, green.1, green.2, 255, false);

        // Green dot indicator - centered at text's vertical middle
        let dot_cy = text_y + self.font_ascent / 2;
        let dot_cx = 14;
        let (dr, dg, db) = if state.model_loaded { green } else { dim_green };
        // Draw anti-aliased circle
        for dy in -6..=6 {
            for dx in -6..=6 {
                let dist_sq = dx * dx + dy * dy;
                if dist_sq <= 36 {
                    let alpha = if dist_sq <= 20 {
                        255u8
                    } else {
                        let t = (36 - dist_sq) as f32 / 16.0;
                        (t * 255.0) as u8
                    };
                    if alpha > 0 {
                        self.set_pixel(dot_cx + dx, dot_cy + dy, dr, dg, db, alpha);
                    }
                }
            }
        }

        // Prediction label - more space after "live"
        let label_x = 80;
        let label_y = text_y + self.font_ascent - self.font_bold_ascent;

        // Light purple for labels/loading
        let purple = (180u8, 140u8, 220u8);

        if let Some(ref pred) = state.prediction {
            let label = if pred.labels.is_empty() {
                "(none)".to_string()
            } else {
                pred.labels.join(", ")
            };
            self.draw_text(label_x, label_y, &label, purple.0, purple.1, purple.2, 255, true);
        } else if !state.model_loaded {
            self.draw_text(label_x, text_y, "loading", purple.0, purple.1, purple.2, 255, false);
        }
    }

    fn draw_label_hints(&mut self, state: &AppState) {
        let labels = &state.label_keys;

        if labels.is_empty() {
            return; // No labels configured, skip hints
        }

        // No panel background - just chips
        let panel_w = 500;
        let panel_x = (self.width - panel_w) / 2;

        let mut offset_x = panel_x + 10;
        let mut offset_y = 18;

        for (i, (key, label)) in labels.iter().enumerate() {
            if i == 6 {
                offset_x = panel_x + 10;
                offset_y += 24;
            }

            let is_pending = state.pending_labels.contains(label);

            // Chip background with slight transparency
            if is_pending {
                self.fill_rect(offset_x, offset_y, 74, 20, 34, 197, 94, 230);
            } else {
                self.fill_rect(offset_x, offset_y, 74, 20, 40, 40, 40, 180);
            }

            // Key + label
            let key_str = key.to_uppercase().to_string();
            self.draw_text(offset_x + 4, offset_y + 3, &key_str, 59, 130, 246, 255, true);
            self.draw_text(offset_x + 18, offset_y + 3, label, 255, 255, 255, 255, false);

            offset_x += 80;
        }
    }

    fn draw_status(&mut self, msg: &str) {
        // No background - just yellow text
        let y = self.height - 34;
        self.draw_text(14, y, msg, 250, 204, 21, 255, false);
    }

    fn draw_error(&mut self, err: &str) {
        // No background - just red text
        self.draw_text(14, 50, &err[..err.len().min(50)], 248, 113, 113, 255, false);
    }

    /// Process window messages (call in main loop)
    pub fn process_messages(&self) -> bool {
        unsafe {
            let mut msg: MSG = zeroed();
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).into() {
                if msg.message == windows::Win32::UI::WindowsAndMessaging::WM_QUIT {
                    return false;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            true
        }
    }
}

impl Drop for GdiOverlay {
    fn drop(&mut self) {
        unsafe {
            DeleteObject(self.font);
            DeleteObject(self.font_bold);
            DeleteObject(self.bitmap);
            DeleteDC(self.dc);
        }
    }
}

/// Window procedure
unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        // Return HTTRANSPARENT for all hit tests - makes clicks pass through
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        // Prevent the window from being activated by mouse clicks
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

use std::path::PathBuf;
use std::time::{Duration, Instant};
use image::RgbaImage;

use crate::config::{CategoryConfig, TargetConfig};
use crate::daemon::{DaemonManager, IncomingMessage};
use crate::hotkeys::{HotkeyEvent, HotkeyManager};
use crate::inference::Classifier;

/// Run the GDI overlay application (Windows only)
pub fn run(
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

    println!("Screenwize Overlay (GDI)");
    println!("========================");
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

    // Get screen dimensions for overlay window
    let (screen_width, screen_height) = match xcap::Monitor::all() {
        Ok(monitors) => {
            monitors.iter()
                .find(|m| m.is_primary())
                .or_else(|| monitors.first())
                .map(|m| (m.width() as i32, m.height() as i32))
                .unwrap_or((1920, 1080))
        }
        Err(_) => (1920, 1080),
    };

    // Convert config labels to (char, String) for UI
    let label_keys_for_state: Vec<(char, String)> = config.labels.mappings.iter()
        .map(|m| (m.key, m.label.clone()))
        .collect();

    // Shared state
    let state = Arc::new(Mutex::new(AppState {
        mode: if train_mode { AppMode::Train } else { AppMode::Watch },
        layout: config.layout.clone(),
        label_keys: label_keys_for_state.clone(),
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
    let target_config = config.target.clone();

    std::thread::spawn(move || {
        run_inference_loop(
            state_clone,
            current_frame_clone,
            model_path_clone,
            train_mode,
            target_config,
        );
    });

    println!("Creating GDI overlay window ({}x{})...", screen_width, screen_height);

    // Create GDI overlay
    let mut overlay = GdiOverlay::new(
        Arc::clone(&state),
        0,
        0,
        screen_width,
        screen_height,
    )?;

    println!("Overlay ready - window should be click-through");

    // Main loop
    let mut last_frame = Instant::now();
    loop {
        // Process Windows messages
        if !overlay.process_messages() {
            break;
        }

        // Process hotkeys
        if let Some(ref hotkeys) = hotkeys {
            process_hotkeys(
                hotkeys,
                &state,
                &current_frame,
                daemon.as_ref(),
                &data_dir,
            );
        }

        // Process daemon messages
        if let Some(ref daemon) = daemon {
            process_daemon_messages(daemon, &state);
        }

        // Render at ~30 FPS (GDI is slower than D2D)
        let now = Instant::now();
        if now.duration_since(last_frame) >= Duration::from_millis(33) {
            last_frame = now;
            overlay.render()?;

            // Clear old status messages
            if let Ok(mut s) = state.lock() {
                if let Some((_, time)) = &s.status_message {
                    if time.elapsed() > Duration::from_secs(3) {
                        s.status_message = None;
                    }
                }
            }
        }

        std::thread::sleep(Duration::from_millis(1));
    }

    Ok(())
}

fn process_hotkeys(
    hotkeys: &HotkeyManager,
    state: &Arc<Mutex<AppState>>,
    current_frame: &Arc<Mutex<Option<RgbaImage>>>,
    daemon: Option<&DaemonManager>,
    data_dir: &PathBuf,
) {
    for event in hotkeys.poll_events() {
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
                let frame = current_frame.lock().ok().and_then(|f| f.clone());
                if let (Some(daemon), Some(frame)) = (daemon, frame) {
                    if daemon.send_labeled_frame(&frame, vec![label.clone()]).is_ok() {
                        if let Ok(mut s) = state.lock() {
                            s.status_message = Some((format!("Saved [{}]", label), Instant::now()));
                        }
                    }
                }
            }

            HotkeyEvent::ArmCapture => {
                if let Ok(mut s) = state.lock() {
                    if !s.armed && !s.new_label_mode {
                        s.armed = true;
                        s.pending_labels.clear();
                        s.status_message = Some(("ARMED".to_string(), Instant::now()));
                    }
                }
                hotkeys.set_armed(true);
            }

            HotkeyEvent::ToggleLabel(label) => {
                if let Ok(mut s) = state.lock() {
                    if s.armed {
                        if s.pending_labels.contains(&label) {
                            s.pending_labels.retain(|l| l != &label);
                        } else {
                            s.pending_labels.push(label);
                        }
                    }
                }
            }

            HotkeyEvent::ArmedSubmit => {
                let mut should_disarm = false;
                if let Ok(mut s) = state.lock() {
                    if s.armed && !s.pending_labels.is_empty() {
                        let labels = s.pending_labels.clone();
                        let frame = current_frame.lock().ok().and_then(|f| f.clone());

                        if let (Some(daemon), Some(frame)) = (daemon, frame) {
                            if daemon.send_labeled_frame(&frame, labels.clone()).is_ok() {
                                s.status_message = Some((format!("Saved [{}]", labels.join(",")), Instant::now()));
                            }
                        }

                        s.armed = false;
                        s.pending_labels.clear();
                        should_disarm = true;
                    }
                }
                if should_disarm {
                    hotkeys.set_armed(false);
                }
            }

            HotkeyEvent::ArmedCancel => {
                if let Ok(mut s) = state.lock() {
                    if s.armed {
                        s.armed = false;
                        s.pending_labels.clear();
                        s.status_message = Some(("Cancelled".to_string(), Instant::now()));
                    }
                }
                hotkeys.set_armed(false);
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

            _ => {}
        }
    }
}

fn process_daemon_messages(daemon: &DaemonManager, state: &Arc<Mutex<AppState>>) {
    let daemon_state = daemon.state();
    if let Ok(mut s) = state.lock() {
        s.daemon_connected = daemon_state.connected;
        s.total_frames = daemon_state.total_frames;
        s.trust_score = daemon_state.trust_score;
        s.is_training = daemon_state.is_training;
    }

    for msg in daemon.poll_messages() {
        match msg {
            IncomingMessage::TrainingComplete { .. } => {
                if let Ok(mut s) = state.lock() {
                    s.status_message = Some(("Model updated!".to_string(), Instant::now()));
                }
            }
            _ => {}
        }
    }
}

fn run_inference_loop(
    state: Arc<Mutex<AppState>>,
    current_frame: Arc<Mutex<Option<RgbaImage>>>,
    model_path: PathBuf,
    train_mode: bool,
    target: TargetConfig,
) {
    // Try to load model - it's optional, especially for new categories
    let mut classifier = match Classifier::new(&model_path) {
        Ok(c) => {
            if let Ok(mut s) = state.lock() {
                s.model_loaded = true;
            }
            Some(c)
        }
        Err(e) => {
            let msg = if !model_path.exists() {
                if train_mode {
                    "No model yet - label frames to train".to_string()
                } else {
                    "No model - run with -t to train".to_string()
                }
            } else {
                format!("Model error: {}", e)
            };
            println!("{}", msg);
            if let Ok(mut s) = state.lock() {
                // Don't set as error if just missing in train mode
                if model_path.exists() || !train_mode {
                    s.error = Some(msg);
                }
            }
            None
        }
    };

    // Find capture source
    let capture_source = match CaptureSource::find(&target) {
        Ok(s) => s,
        Err(e) => {
            if let Ok(mut s) = state.lock() {
                s.error = Some(e.to_string());
            }
            return;
        }
    };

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

        // Store current frame for capture (always, even without model)
        if let Ok(mut f) = current_frame.lock() {
            *f = Some(capture.clone());
        }

        // Run inference only if we have a model
        if let Some(ref mut c) = classifier {
            match c.predict(&capture) {
                Ok(prediction) => {
                    if let Ok(mut s) = state.lock() {
                        s.prediction = Some(prediction);
                        s.error = None;
                    }
                }
                Err(e) => {
                    if let Ok(mut s) = state.lock() {
                        s.error = Some(format!("Inference: {}", e));
                    }
                }
            }
        }

        // Check for model updates (or new model appearing)
        if last_model_check.elapsed() > Duration::from_secs(5) {
            last_model_check = Instant::now();

            if let Some(ref mut c) = classifier {
                // Check if existing model changed
                if let Ok(true) = c.reload_if_changed() {
                    println!("Model reloaded!");
                }
            } else if model_path.exists() {
                // Try to load model if it appeared
                if let Ok(c) = Classifier::new(&model_path) {
                    println!("Model loaded!");
                    if let Ok(mut s) = state.lock() {
                        s.model_loaded = true;
                        s.error = None;
                    }
                    classifier = Some(c);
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
