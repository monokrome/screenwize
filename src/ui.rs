//! Overlay UI rendering

use std::sync::{Arc, Mutex};

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, RichText, Rounding, TextureHandle, TextureOptions, Vec2};
use eframe::egui::load::SizedTexture;

use crate::config::{Anchor, Position};
use crate::overlay::{AppMode, AppState};

/// Calculate screen position from anchor-based position config
fn calculate_position(
    pos: &Position,
    target_rect: Rect,
    widget_size: Vec2,
) -> Pos2 {
    // Base position relative to target rect origin
    let (rel_x, rel_y) = match pos.anchor {
        Anchor::TopLeft => (0.0, 0.0),
        Anchor::TopCenter => (target_rect.width() / 2.0 - widget_size.x / 2.0, 0.0),
        Anchor::TopRight => (target_rect.width() - widget_size.x, 0.0),
        Anchor::BottomLeft => (0.0, target_rect.height() - widget_size.y),
        Anchor::BottomCenter => (target_rect.width() / 2.0 - widget_size.x / 2.0, target_rect.height() - widget_size.y),
        Anchor::BottomRight => (target_rect.width() - widget_size.x, target_rect.height() - widget_size.y),
        Anchor::Center => (target_rect.width() / 2.0 - widget_size.x / 2.0, target_rect.height() / 2.0 - widget_size.y / 2.0),
    };

    // Apply offsets (offset_x is pixels, offset_y_percent is percentage of target height)
    let y_offset = target_rect.height() * (pos.offset_y_percent / 100.0);

    // For right-anchored items, offset_x moves inward (left); for left-anchored, it moves right
    let x_offset = match pos.anchor {
        Anchor::TopRight | Anchor::BottomRight => -pos.offset_x,
        _ => pos.offset_x,
    };

    // Add target rect origin to get absolute screen position
    Pos2::new(
        target_rect.min.x + rel_x + x_offset,
        target_rect.min.y + rel_y + y_offset,
    )
}

/// Overlay UI state and rendering
#[derive(Default)]
pub struct OverlayUI {
    check_in_texture: Option<TextureHandle>,
    check_in_frame_id: Option<usize>,
}

impl OverlayUI {
    pub fn render(&mut self, ctx: &egui::Context, state: &Arc<Mutex<AppState>>) {
        let state = match state.lock() {
            Ok(s) => s.clone(),
            Err(_) => return,
        };

        // Load check-in frame texture if needed
        if state.check_in.active {
            if let Some(ref frame) = state.check_in.frame {
                let frame_id = frame.as_ptr() as usize;
                if self.check_in_frame_id != Some(frame_id) {
                    let size = [frame.width() as usize, frame.height() as usize];
                    let pixels: Vec<Color32> = frame
                        .pixels()
                        .map(|p| Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]))
                        .collect();
                    let color_image = ColorImage { size, pixels };

                    self.check_in_texture = Some(ctx.load_texture(
                        "check_in_frame",
                        color_image,
                        TextureOptions::default(),
                    ));
                    self.check_in_frame_id = Some(frame_id);
                }
            }
        } else {
            self.check_in_texture = None;
            self.check_in_frame_id = None;
        }

        // Use target position and dimensions for positioning (from capture source, not window)
        let target_rect = Rect::from_min_size(
            Pos2::new(state.target_x, state.target_y),
            Vec2::new(state.target_width, state.target_height),
        );
        let bg_alpha = (state.layout.style.background_opacity * 255.0) as u8;
        let rounding = state.layout.style.rounding;

        // Live indicator with prediction (top-left by default)
        let prediction_size = Vec2::new(150.0, 40.0); // Approximate size
        let prediction_pos = calculate_position(&state.layout.prediction, target_rect, prediction_size);

        egui::Area::new(egui::Id::new("prediction"))
            .fixed_pos(prediction_pos)
            .show(ctx, |ui| {
                egui::Frame::none()
                    .fill(Color32::from_rgba_unmultiplied(0, 0, 0, bg_alpha))
                    .rounding(Rounding::same(rounding))
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        self.render_prediction(ui, &state);
                    });
            });

        // Check-in prompt (top-right at 20% by default)
        if state.check_in.active {
            let check_in_size = Vec2::new(320.0, 300.0); // Approximate size
            let check_in_pos = calculate_position(&state.layout.check_in, target_rect, check_in_size);

            egui::Area::new(egui::Id::new("check_in"))
                .fixed_pos(check_in_pos)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(0, 0, 0, bg_alpha.saturating_add(20)))
                        .rounding(Rounding::same(rounding))
                        .inner_margin(12.0)
                        .show(ui, |ui| {
                            ui.set_min_width(300.0);
                            self.render_check_in(ui, &state);
                        });
                });
        }

        // Label hints when ALT held (top center by default)
        if state.show_label_hints && state.mode == AppMode::Train {
            let hints_size = Vec2::new(500.0, 60.0); // Approximate size for 2 rows of 6 labels
            let hints_pos = calculate_position(&state.layout.label_hints, target_rect, hints_size);

            egui::Area::new(egui::Id::new("label_hints"))
                .fixed_pos(hints_pos)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(0, 0, 0, bg_alpha))
                        .rounding(Rounding::same(rounding))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            self.render_label_hints(ui, &state);
                        });
                });
        }

        // Status message (armed mode, etc.) - bottom left of target
        if let Some((ref msg, _)) = state.status_message {
            egui::Area::new(egui::Id::new("status"))
                .fixed_pos(Pos2::new(target_rect.min.x + 10.0, target_rect.max.y - 50.0))
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(0, 0, 0, bg_alpha))
                        .rounding(Rounding::same(rounding))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(msg)
                                    .size(14.0)
                                    .color(Color32::from_rgb(250, 204, 21)),
                            );
                        });
                });
        }

        // Error message - top left below prediction
        if let Some(ref err) = state.error {
            egui::Area::new(egui::Id::new("error"))
                .fixed_pos(Pos2::new(target_rect.min.x + 10.0, target_rect.min.y + 60.0))
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(60, 0, 0, bg_alpha))
                        .rounding(Rounding::same(rounding))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(err)
                                    .size(12.0)
                                    .color(Color32::from_rgb(248, 113, 113)),
                            );
                        });
                });
        }
    }

    fn render_prediction(&self, ui: &mut egui::Ui, state: &AppState) {
        ui.horizontal(|ui| {
            // Green circle indicator
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(12.0), egui::Sense::hover());
            let center = rect.center();
            let radius = 5.0;

            // Pulsing green for "live" - brighter when model is loaded
            let green = if state.model_loaded {
                Color32::from_rgb(34, 197, 94) // Bright green
            } else {
                Color32::from_rgb(100, 150, 100) // Dim green while loading
            };

            ui.painter().circle_filled(center, radius, green);

            ui.add_space(4.0);

            // "Live" text
            ui.label(
                RichText::new("Live")
                    .size(14.0)
                    .color(Color32::from_rgb(156, 163, 175)), // Gray
            );

            ui.add_space(8.0);

            // Current prediction labels
            if let Some(ref pred) = state.prediction {
                let label_text = if pred.labels.is_empty() {
                    "(none)".to_string()
                } else {
                    pred.labels.join(", ")
                };

                ui.label(
                    RichText::new(&label_text)
                        .size(16.0)
                        .strong()
                        .color(Color32::WHITE),
                );
            } else if !state.model_loaded {
                ui.label(
                    RichText::new("Loading...")
                        .size(14.0)
                        .color(Color32::from_rgb(250, 204, 21)),
                );
            }
        });
    }

    fn render_label_hints(&self, ui: &mut egui::Ui, state: &AppState) {
        let labels = &state.label_keys;

        if labels.is_empty() {
            return; // No labels configured, skip hints
        }

        let labels_per_row = 6;

        for chunk in labels.chunks(labels_per_row) {
            ui.horizontal(|ui| {
                for (key, label) in chunk {
                    let is_pending = state.pending_labels.contains(label);
                    let bg_color = if is_pending {
                        Color32::from_rgb(34, 197, 94)  // Green if selected
                    } else {
                        Color32::from_rgba_unmultiplied(80, 80, 80, 200)
                    };
                    let text_color = if is_pending {
                        Color32::BLACK
                    } else {
                        Color32::WHITE
                    };

                    egui::Frame::none()
                        .fill(bg_color)
                        .rounding(Rounding::same(4.0))
                        .inner_margin(egui::vec2(6.0, 3.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{}", key.to_uppercase()))
                                        .size(11.0)
                                        .strong()
                                        .color(Color32::from_rgb(59, 130, 246)),
                                );
                                ui.label(
                                    RichText::new(label.as_str())
                                        .size(11.0)
                                        .color(text_color),
                                );
                            });
                        });

                    ui.add_space(4.0);
                }
            });
            ui.add_space(2.0);
        }
    }

    fn render_check_in(&self, ui: &mut egui::Ui, state: &AppState) {
        // Prediction
        if let Some(ref pred) = state.check_in.prediction {
            let label_text = if pred.labels.is_empty() {
                "(none)".to_string()
            } else {
                pred.labels.join(", ")
            };

            ui.label(
                RichText::new(&label_text)
                    .size(18.0)
                    .strong()
                    .color(Color32::WHITE),
            );
        }

        ui.add_space(8.0);

        // Frame preview
        if let Some(ref texture) = self.check_in_texture {
            let tex_size = texture.size_vec2();
            let max_width = 280.0;
            let scale = max_width / tex_size.x;
            let display_size = Vec2::new(max_width, tex_size.y * scale);

            let sized = SizedTexture::new(texture.id(), display_size);
            ui.add(egui::Image::from_texture(sized).rounding(4.0));
        }

        ui.add_space(8.0);

        // Prompt
        ui.label(
            RichText::new("Is this correct?")
                .size(14.0)
                .color(Color32::from_rgb(250, 204, 21)),
        );

        ui.add_space(4.0);

        ui.label(
            RichText::new("Y = Yes  |  N = No")
                .size(11.0)
                .color(Color32::from_rgba_unmultiplied(255, 255, 255, 150)),
        );
    }
}
