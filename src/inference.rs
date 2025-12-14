//! ONNX model inference for screen classification

use std::path::{Path, PathBuf};
use std::fs;
use std::time::SystemTime;

use image::{DynamicImage, RgbaImage, imageops::FilterType};
use ort::execution_providers::CUDAExecutionProvider;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;

/// Classification prediction result
#[derive(Clone, Debug)]
pub struct Prediction {
    /// Predicted class labels (multiple for multi-label)
    pub labels: Vec<String>,
    /// Confidence scores for each class
    pub confidences: Vec<(String, f32)>,
    /// Whether this is multi-label mode
    pub multi_label: bool,
}

/// ONNX-based screen classifier
pub struct Classifier {
    session: Session,
    classes: Vec<String>,
    multi_label: bool,
    threshold: f32,
    model_path: PathBuf,
    last_modified: Option<SystemTime>,
}

impl Classifier {
    /// Load classifier from ONNX model file
    ///
    /// Expects a .classes file alongside the model with class names
    pub fn new(model_path: &Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        // Load class names from sidecar file
        let classes_path = model_path.with_extension("classes");
        let classes_content = fs::read_to_string(&classes_path)
            .map_err(|e| format!("Failed to read {}: {}", classes_path.display(), e))?;

        let lines: Vec<&str> = classes_content.lines().collect();
        let multi_label = lines.first().map(|l| *l == "# multi-label").unwrap_or(false);
        let classes: Vec<String> = lines
            .into_iter()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(String::from)
            .collect();

        if classes.is_empty() {
            return Err("No classes found in classes file".into());
        }

        // Get file modification time
        let last_modified = fs::metadata(model_path).ok().and_then(|m| m.modified().ok());

        // Initialize ONNX Runtime session with CUDA (falls back to CPU if unavailable)
        let session = Session::builder()?
            .with_execution_providers([CUDAExecutionProvider::default().build()])?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .commit_from_file(model_path)?;

        Ok(Self {
            session,
            classes,
            multi_label,
            threshold: 0.5,
            model_path: model_path.to_path_buf(),
            last_modified,
        })
    }

    /// Check if model file has changed and reload if so
    /// Returns true if model was reloaded
    pub fn reload_if_changed(&mut self) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let current_mtime = fs::metadata(&self.model_path)
            .ok()
            .and_then(|m| m.modified().ok());

        // Check if file changed
        let changed = match (self.last_modified, current_mtime) {
            (Some(old), Some(new)) => new > old,
            (None, Some(_)) => true,  // File appeared
            _ => false,
        };

        if !changed {
            return Ok(false);
        }

        // Reload classes
        let classes_path = self.model_path.with_extension("classes");
        let classes_content = fs::read_to_string(&classes_path)?;

        let lines: Vec<&str> = classes_content.lines().collect();
        let multi_label = lines.first().map(|l| *l == "# multi-label").unwrap_or(false);
        let classes: Vec<String> = lines
            .into_iter()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(String::from)
            .collect();

        // Reload ONNX session with CUDA
        let session = Session::builder()?
            .with_execution_providers([CUDAExecutionProvider::default().build()])?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .commit_from_file(&self.model_path)?;

        self.session = session;
        self.classes = classes;
        self.multi_label = multi_label;
        self.last_modified = current_mtime;

        Ok(true)
    }

    /// Run prediction on an image
    pub fn predict(&mut self, image: &RgbaImage) -> Result<Prediction, Box<dyn std::error::Error + Send + Sync>> {
        // Preprocess image to flat vec
        let (input_data, shape) = self.preprocess(image);

        // Create tensor from vec
        let input_tensor = Tensor::from_array((shape, input_data.into_boxed_slice()))?;

        // Run inference
        let outputs = self.session.run(ort::inputs![input_tensor])?;

        // Get logits output - try_extract_tensor returns (shape, data)
        let output = &outputs[0];
        let (_, logits_data) = output.try_extract_tensor::<f32>()?;
        let logits: Vec<f32> = logits_data.to_vec();

        // Apply activation and get predictions
        let confidences: Vec<(String, f32)> = if self.multi_label {
            // Sigmoid for multi-label
            self.classes
                .iter()
                .enumerate()
                .map(|(i, cls)| {
                    let prob = sigmoid(logits[i]);
                    (cls.clone(), prob)
                })
                .collect()
        } else {
            // Softmax for single-label
            let probs = softmax(&logits);
            self.classes
                .iter()
                .enumerate()
                .map(|(i, cls)| (cls.clone(), probs[i]))
                .collect()
        };

        // Get predicted labels
        let labels: Vec<String> = if self.multi_label {
            confidences
                .iter()
                .filter(|(_, conf)| *conf >= self.threshold)
                .map(|(cls, _)| cls.clone())
                .collect()
        } else {
            confidences
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|(cls, _)| vec![cls.clone()])
                .unwrap_or_default()
        };

        Ok(Prediction {
            labels,
            confidences,
            multi_label: self.multi_label,
        })
    }

    /// Preprocess image for model input, returns flat vec and shape
    fn preprocess(&self, image: &RgbaImage) -> (Vec<f32>, [usize; 4]) {
        // Resize to 224x224
        let img = DynamicImage::ImageRgba8(image.clone());
        let resized = img.resize_exact(224, 224, FilterType::Triangle);
        let rgb = resized.to_rgb8();

        // ImageNet normalization
        let mean = [0.485, 0.456, 0.406];
        let std = [0.229, 0.224, 0.225];

        // Convert to NCHW format with normalization
        let mut data = vec![0.0f32; 1 * 3 * 224 * 224];

        for y in 0..224usize {
            for x in 0..224usize {
                let pixel = rgb.get_pixel(x as u32, y as u32);
                for c in 0..3usize {
                    let value = pixel[c] as f32 / 255.0;
                    let normalized = (value - mean[c]) / std[c];
                    // NCHW layout: batch * (C * H * W) + c * (H * W) + y * W + x
                    let idx = c * 224 * 224 + y * 224 + x;
                    data[idx] = normalized;
                }
            }
        }

        (data, [1, 3, 224, 224])
    }

    /// Set confidence threshold for multi-label predictions
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = threshold;
    }

    /// Get class names
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Check if using multi-label mode
    pub fn is_multi_label(&self) -> bool {
        self.multi_label
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|x| x / sum).collect()
}
