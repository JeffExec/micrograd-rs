//! Data Loading Module
//!
//! This module provides utilities for loading and batching training data.
//!
//! ## Components
//! - **Dataset**: Trait for accessing data samples
//! - **DataLoader**: Iterator that yields batches
//! - **MNIST**: Built-in MNIST dataset loader

use crate::tensor::Tensor;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// Trait for datasets
pub trait Dataset {
    /// Get the number of samples
    fn len(&self) -> usize;

    /// Check if empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get a single sample (input, target)
    fn get(&self, index: usize) -> (Tensor, Tensor);

    /// Get input shape
    fn input_shape(&self) -> Vec<usize>;

    /// Get target shape/number of classes
    fn target_shape(&self) -> Vec<usize>;
}

/// In-memory dataset from tensors
pub struct TensorDataset {
    inputs: Tensor,
    targets: Tensor,
    num_samples: usize,
    input_size: usize,
    target_size: usize,
}

impl TensorDataset {
    /// Create a dataset from input and target tensors
    ///
    /// # Arguments
    /// * `inputs` - Tensor of shape [num_samples, input_size]
    /// * `targets` - Tensor of shape [num_samples, target_size] or [num_samples]
    pub fn new(inputs: Tensor, targets: Tensor) -> Self {
        let num_samples = inputs.shape[0];
        let input_size = if inputs.ndim() > 1 { inputs.shape[1] } else { 1 };
        let target_size = if targets.ndim() > 1 { targets.shape[1] } else { 1 };

        assert_eq!(
            num_samples,
            targets.shape[0],
            "Input and target must have same number of samples"
        );

        TensorDataset {
            inputs,
            targets,
            num_samples,
            input_size,
            target_size,
        }
    }
}

impl Dataset for TensorDataset {
    fn len(&self) -> usize {
        self.num_samples
    }

    fn get(&self, index: usize) -> (Tensor, Tensor) {
        assert!(index < self.num_samples, "Index out of bounds");

        // Extract row from inputs
        let input_start = index * self.input_size;
        let input_data = self.inputs.data[input_start..input_start + self.input_size].to_vec();
        let input = Tensor::from_vec(input_data, vec![self.input_size]);

        // Extract row from targets
        let target_start = index * self.target_size;
        let target_data = self.targets.data[target_start..target_start + self.target_size].to_vec();
        let target = if self.target_size == 1 {
            Tensor::from_vec(target_data, vec![1])
        } else {
            Tensor::from_vec(target_data, vec![self.target_size])
        };

        (input, target)
    }

    fn input_shape(&self) -> Vec<usize> {
        vec![self.input_size]
    }

    fn target_shape(&self) -> Vec<usize> {
        vec![self.target_size]
    }
}

/// Data loader for batching
pub struct DataLoader<'a, D: Dataset> {
    dataset: &'a D,
    batch_size: usize,
    shuffle: bool,
    indices: Vec<usize>,
    current_idx: usize,
    seed: u64,
}

impl<'a, D: Dataset> DataLoader<'a, D> {
    /// Create a new data loader
    pub fn new(dataset: &'a D, batch_size: usize, shuffle: bool) -> Self {
        let indices: Vec<usize> = (0..dataset.len()).collect();
        DataLoader {
            dataset,
            batch_size,
            shuffle,
            indices,
            current_idx: 0,
            seed: 12345,
        }
    }

    /// Shuffle the indices (call at the start of each epoch)
    pub fn shuffle_indices(&mut self) {
        if self.shuffle {
            // Fisher-Yates shuffle with LCG
            let n = self.indices.len();
            for i in (1..n).rev() {
                self.seed = self.seed.wrapping_mul(1103515245).wrapping_add(12345);
                let j = (self.seed as usize) % (i + 1);
                self.indices.swap(i, j);
            }
        }
    }

    /// Reset to the beginning
    pub fn reset(&mut self) {
        self.current_idx = 0;
        self.shuffle_indices();
    }

    /// Get number of batches
    pub fn num_batches(&self) -> usize {
        (self.dataset.len() + self.batch_size - 1) / self.batch_size
    }
}

impl<'a, D: Dataset> Iterator for DataLoader<'a, D> {
    type Item = (Tensor, Tensor);

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_idx >= self.dataset.len() {
            return None;
        }

        let batch_end = (self.current_idx + self.batch_size).min(self.dataset.len());
        let actual_batch_size = batch_end - self.current_idx;

        // Collect samples for this batch
        let mut batch_inputs = Vec::new();
        let mut batch_targets = Vec::new();

        for i in self.current_idx..batch_end {
            let idx = self.indices[i];
            let (input, target) = self.dataset.get(idx);
            batch_inputs.extend(input.data);
            batch_targets.extend(target.data);
        }

        self.current_idx = batch_end;

        let input_size = self.dataset.input_shape()[0];
        let target_size = self.dataset.target_shape()[0];

        let inputs = Tensor::from_vec(batch_inputs, vec![actual_batch_size, input_size]);
        let targets = if target_size == 1 {
            Tensor::from_vec(batch_targets, vec![actual_batch_size])
        } else {
            Tensor::from_vec(batch_targets, vec![actual_batch_size, target_size])
        };

        Some((inputs, targets))
    }
}

/// MNIST Dataset loader
///
/// MNIST consists of 28x28 grayscale images of handwritten digits (0-9).
/// - Training set: 60,000 images
/// - Test set: 10,000 images
///
/// ## File Format
/// The original MNIST files use a custom binary format:
/// - Images: magic number, num images, rows, cols, followed by pixel data
/// - Labels: magic number, num labels, followed by label data
///
/// We also support a simple CSV format for easier use.
pub struct MNIST {
    images: Tensor,
    labels: Tensor,
    num_samples: usize,
}

impl MNIST {
    /// Load MNIST from IDX files (original format)
    ///
    /// # Arguments
    /// * `images_path` - Path to images file (e.g., train-images-idx3-ubyte)
    /// * `labels_path` - Path to labels file (e.g., train-labels-idx1-ubyte)
    pub fn from_idx<P: AsRef<Path>>(images_path: P, labels_path: P) -> Result<Self, String> {
        // Read images
        let file = File::open(images_path.as_ref())
            .map_err(|e| format!("Cannot open images file: {}", e))?;
        let mut reader = BufReader::new(file);

        // Read magic number and dimensions
        let mut header = [0u8; 16];
        reader.read_exact(&mut header)
            .map_err(|e| format!("Cannot read image header: {}", e))?;

        let magic = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if magic != 2051 {
            return Err(format!("Invalid image magic number: {}", magic));
        }

        let num_images = u32::from_be_bytes([header[4], header[5], header[6], header[7]]) as usize;
        let rows = u32::from_be_bytes([header[8], header[9], header[10], header[11]]) as usize;
        let cols = u32::from_be_bytes([header[12], header[13], header[14], header[15]]) as usize;

        // Read pixel data
        let image_size = rows * cols;
        let mut image_data = vec![0u8; num_images * image_size];
        reader.read_exact(&mut image_data)
            .map_err(|e| format!("Cannot read image data: {}", e))?;

        // Convert to f64 and normalize to [0, 1]
        let images: Vec<f64> = image_data.iter().map(|&x| x as f64 / 255.0).collect();
        let images = Tensor::from_vec(images, vec![num_images, image_size]);

        // Read labels
        let file = File::open(labels_path.as_ref())
            .map_err(|e| format!("Cannot open labels file: {}", e))?;
        let mut reader = BufReader::new(file);

        let mut header = [0u8; 8];
        reader.read_exact(&mut header)
            .map_err(|e| format!("Cannot read label header: {}", e))?;

        let magic = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if magic != 2049 {
            return Err(format!("Invalid label magic number: {}", magic));
        }

        let num_labels = u32::from_be_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if num_labels != num_images {
            return Err(format!(
                "Number of labels {} doesn't match images {}",
                num_labels, num_images
            ));
        }

        let mut label_data = vec![0u8; num_labels];
        reader.read_exact(&mut label_data)
            .map_err(|e| format!("Cannot read label data: {}", e))?;

        let labels: Vec<f64> = label_data.iter().map(|&x| x as f64).collect();
        let labels = Tensor::from_vec(labels, vec![num_labels]);

        Ok(MNIST {
            images,
            labels,
            num_samples: num_images,
        })
    }

    /// Load MNIST from a CSV file
    ///
    /// Expected format: label,pixel0,pixel1,...,pixel783
    /// Pixels should be in range [0, 255]
    pub fn from_csv<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let content = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Cannot read CSV: {}", e))?;

        let mut images = Vec::new();
        let mut labels = Vec::new();

        for (line_num, line) in content.lines().enumerate() {
            // Skip header if present
            if line_num == 0 && line.starts_with("label") {
                continue;
            }

            let values: Vec<&str> = line.split(',').collect();
            if values.is_empty() {
                continue;
            }

            let label: f64 = values[0]
                .trim()
                .parse()
                .map_err(|_| format!("Invalid label on line {}", line_num + 1))?;
            labels.push(label);

            for val in values.iter().skip(1) {
                let pixel: f64 = val
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid pixel on line {}", line_num + 1))?
                    / 255.0;
                images.push(pixel);
            }
        }

        let num_samples = labels.len();
        let image_size = images.len() / num_samples;

        Ok(MNIST {
            images: Tensor::from_vec(images, vec![num_samples, image_size]),
            labels: Tensor::from_vec(labels, vec![num_samples]),
            num_samples,
        })
    }

    /// Create a synthetic MNIST-like dataset for testing
    ///
    /// Generates random images with simple patterns corresponding to digits.
    pub fn synthetic(num_samples: usize, seed: u64) -> Self {
        let image_size = 784; // 28x28
        let mut images = Vec::with_capacity(num_samples * image_size);
        let mut labels = Vec::with_capacity(num_samples);

        let mut state = seed;
        let mut next_rand = || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            ((state >> 16) & 0x7fff) as f64 / 32768.0
        };

        for _ in 0..num_samples {
            let digit = (next_rand() * 10.0) as u8;
            labels.push(digit as f64);

            // Create a simple pattern based on digit
            for row in 0..28 {
                for col in 0..28 {
                    let base_val = match digit {
                        0 => {
                            // Circle pattern
                            let dr = (row as f64 - 14.0).abs();
                            let dc = (col as f64 - 14.0).abs();
                            let dist = (dr * dr + dc * dc).sqrt();
                            if dist > 8.0 && dist < 12.0 { 0.8 } else { 0.1 }
                        }
                        1 => {
                            // Vertical line
                            if (col as i32 - 14).abs() < 2 { 0.8 } else { 0.1 }
                        }
                        _ => {
                            // Random pattern with bias
                            (digit as f64 / 10.0) * 0.5 + next_rand() * 0.3
                        }
                    };
                    // Add noise
                    let noise = (next_rand() - 0.5) * 0.2;
                    images.push((base_val + noise).clamp(0.0, 1.0));
                }
            }
        }

        MNIST {
            images: Tensor::from_vec(images, vec![num_samples, image_size]),
            labels: Tensor::from_vec(labels, vec![num_samples]),
            num_samples,
        }
    }

    /// Get one-hot encoded labels
    pub fn get_one_hot(&self, index: usize) -> Tensor {
        let label = self.labels.data[index] as usize;
        let mut one_hot = vec![0.0; 10];
        one_hot[label] = 1.0;
        Tensor::from_vec(one_hot, vec![10])
    }

    /// Split into training and validation sets
    pub fn train_val_split(&self, val_ratio: f64, seed: u64) -> (Self, Self) {
        let val_size = (self.num_samples as f64 * val_ratio) as usize;
        let train_size = self.num_samples - val_size;

        // Create shuffled indices
        let mut indices: Vec<usize> = (0..self.num_samples).collect();
        let mut state = seed;
        for i in (1..self.num_samples).rev() {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            let j = (state as usize) % (i + 1);
            indices.swap(i, j);
        }

        // Split data
        let image_size = self.images.shape[1];
        let mut train_images = Vec::with_capacity(train_size * image_size);
        let mut train_labels = Vec::with_capacity(train_size);
        let mut val_images = Vec::with_capacity(val_size * image_size);
        let mut val_labels = Vec::with_capacity(val_size);

        for (i, &idx) in indices.iter().enumerate() {
            let img_start = idx * image_size;
            let img_data = &self.images.data[img_start..img_start + image_size];
            let label = self.labels.data[idx];

            if i < train_size {
                train_images.extend_from_slice(img_data);
                train_labels.push(label);
            } else {
                val_images.extend_from_slice(img_data);
                val_labels.push(label);
            }
        }

        let train = MNIST {
            images: Tensor::from_vec(train_images, vec![train_size, image_size]),
            labels: Tensor::from_vec(train_labels, vec![train_size]),
            num_samples: train_size,
        };

        let val = MNIST {
            images: Tensor::from_vec(val_images, vec![val_size, image_size]),
            labels: Tensor::from_vec(val_labels, vec![val_size]),
            num_samples: val_size,
        };

        (train, val)
    }
}

impl Dataset for MNIST {
    fn len(&self) -> usize {
        self.num_samples
    }

    fn get(&self, index: usize) -> (Tensor, Tensor) {
        assert!(index < self.num_samples, "Index out of bounds");

        let image_size = self.images.shape[1];
        let img_start = index * image_size;
        let img_data = self.images.data[img_start..img_start + image_size].to_vec();

        let image = Tensor::from_vec(img_data, vec![image_size]);
        let label = Tensor::from_vec(vec![self.labels.data[index]], vec![1]);

        (image, label)
    }

    fn input_shape(&self) -> Vec<usize> {
        vec![self.images.shape[1]]
    }

    fn target_shape(&self) -> Vec<usize> {
        vec![1]
    }
}

/// Compute accuracy for classification
pub fn accuracy(predictions: &Tensor, targets: &Tensor) -> f64 {
    let batch_size = if predictions.ndim() == 2 {
        predictions.shape[0]
    } else {
        1
    };

    let num_classes = if predictions.ndim() == 2 {
        predictions.shape[1]
    } else {
        predictions.shape[0]
    };

    let mut correct = 0;

    for b in 0..batch_size {
        // Find predicted class (argmax)
        let mut max_val = f64::NEG_INFINITY;
        let mut pred_class = 0;

        for c in 0..num_classes {
            let idx = if predictions.ndim() == 2 {
                b * num_classes + c
            } else {
                c
            };

            if predictions.data[idx] > max_val {
                max_val = predictions.data[idx];
                pred_class = c;
            }
        }

        // Get target class
        let target_class = targets.data[b] as usize;

        if pred_class == target_class {
            correct += 1;
        }
    }

    correct as f64 / batch_size as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_dataset() {
        let inputs = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let targets = Tensor::from_vec(vec![0.0, 1.0, 0.0], vec![3]);

        let dataset = TensorDataset::new(inputs, targets);
        assert_eq!(dataset.len(), 3);

        let (x, y) = dataset.get(1);
        assert_eq!(x.data, vec![3.0, 4.0]);
        assert_eq!(y.data, vec![1.0]);
    }

    #[test]
    fn test_data_loader() {
        let inputs = Tensor::from_vec((0..20).map(|x| x as f64).collect(), vec![10, 2]);
        let targets = Tensor::from_vec((0..10).map(|x| x as f64).collect(), vec![10]);

        let dataset = TensorDataset::new(inputs, targets);
        let mut loader = DataLoader::new(&dataset, 3, false);

        let batches: Vec<_> = loader.by_ref().collect();
        assert_eq!(batches.len(), 4); // 10 / 3 = 4 batches (3, 3, 3, 1)

        assert_eq!(batches[0].0.shape, vec![3, 2]);
        assert_eq!(batches[3].0.shape, vec![1, 2]);
    }

    #[test]
    fn test_synthetic_mnist() {
        let mnist = MNIST::synthetic(100, 42);
        assert_eq!(mnist.len(), 100);

        let (img, label) = mnist.get(0);
        assert_eq!(img.shape, vec![784]);
        assert_eq!(label.shape, vec![1]);
        assert!(label.data[0] >= 0.0 && label.data[0] < 10.0);
    }

    #[test]
    fn test_accuracy() {
        // Perfect predictions
        let preds = Tensor::from_vec(vec![0.1, 0.9, 0.8, 0.2], vec![2, 2]);
        let targets = Tensor::from_vec(vec![1.0, 0.0], vec![2]);

        let acc = accuracy(&preds, &targets);
        assert_eq!(acc, 1.0);
    }
}
