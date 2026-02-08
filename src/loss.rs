//! Loss Functions Module
//!
//! Loss functions measure how well the model's predictions match the targets.
//! They also provide gradients for backpropagation.
//!
//! ## Available Loss Functions
//! - **MSE (Mean Squared Error)**: For regression
//! - **Cross-Entropy**: For classification
//! - **Binary Cross-Entropy**: For binary classification
//!
//! ## How Loss Functions Work
//!
//! A loss function L(y_pred, y_true) computes:
//! 1. A scalar loss value (how wrong the predictions are)
//! 2. Gradients dL/dy_pred (how to adjust predictions)

use crate::tensor::Tensor;

/// Trait for loss functions
pub trait Loss {
    /// Compute the loss value
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64;

    /// Compute gradients with respect to predictions
    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor;
}

/// Mean Squared Error Loss
///
/// MSE = (1/n) * Σ(y_pred - y_true)²
///
/// ## Gradient
/// dL/dy_pred = (2/n) * (y_pred - y_true)
///
/// ## When to Use
/// - Regression problems (predicting continuous values)
/// - When you want to penalize large errors more than small ones
pub struct MSELoss;

impl MSELoss {
    pub fn new() -> Self {
        MSELoss
    }
}

impl Default for MSELoss {
    fn default() -> Self {
        Self::new()
    }
}

impl Loss for MSELoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        assert_eq!(predictions.shape, targets.shape, "Shape mismatch in MSE loss");
        
        let n = predictions.numel() as f64;
        predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| (p - t).powi(2))
            .sum::<f64>()
            / n
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.numel() as f64;
        let grad: Vec<f64> = predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| 2.0 * (p - t) / n)
            .collect();
        
        Tensor::from_vec(grad, predictions.shape.clone())
    }
}

/// Functional interface for MSE loss
pub fn mse_loss(predictions: &Tensor, targets: &Tensor) -> (f64, Tensor) {
    let loss = MSELoss::new();
    (loss.forward(predictions, targets), loss.backward(predictions, targets))
}

/// Cross-Entropy Loss (for multi-class classification)
///
/// For softmax outputs and one-hot targets:
/// CE = -Σ y_true * log(y_pred)
///
/// For raw logits and class indices:
/// CE = -log(softmax(logits)[target_class])
///
/// ## Gradient
/// When combined with softmax: dL/d(logits) = softmax(logits) - y_true
/// This elegant simplification is why cross-entropy and softmax pair so well.
///
/// ## Numerical Stability
/// We use the log-sum-exp trick to avoid overflow:
/// log(softmax(x)_i) = x_i - log(Σ exp(x_j))
///                   = x_i - max(x) - log(Σ exp(x_j - max(x)))
pub struct CrossEntropyLoss {
    /// Whether to apply softmax internally (for raw logits)
    from_logits: bool,
}

impl CrossEntropyLoss {
    /// Create cross-entropy loss for softmax outputs
    pub fn new() -> Self {
        CrossEntropyLoss { from_logits: false }
    }

    /// Create cross-entropy loss for raw logits (applies softmax internally)
    pub fn from_logits() -> Self {
        CrossEntropyLoss { from_logits: true }
    }

    /// Compute softmax with numerical stability
    fn softmax(&self, logits: &Tensor) -> Tensor {
        if logits.ndim() == 1 {
            let max_val = logits.max();
            let exp_vals: Vec<f64> = logits.data.iter().map(|x| (x - max_val).exp()).collect();
            let sum: f64 = exp_vals.iter().sum();
            Tensor::from_vec(exp_vals.iter().map(|x| x / sum).collect(), logits.shape.clone())
        } else {
            // Batch processing
            let (batch_size, num_classes) = (logits.shape[0], logits.shape[1]);
            let mut result = vec![0.0; batch_size * num_classes];

            for b in 0..batch_size {
                let start = b * num_classes;
                let end = start + num_classes;
                let row = &logits.data[start..end];

                let max_val = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let exp_vals: Vec<f64> = row.iter().map(|x| (x - max_val).exp()).collect();
                let sum: f64 = exp_vals.iter().sum();

                for (i, val) in exp_vals.iter().enumerate() {
                    result[start + i] = val / sum;
                }
            }

            Tensor::from_vec(result, logits.shape.clone())
        }
    }
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self::new()
    }
}

impl Loss for CrossEntropyLoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        let probs = if self.from_logits {
            self.softmax(predictions)
        } else {
            predictions.clone()
        };

        // Clamp probabilities for numerical stability
        let eps = 1e-15;
        
        if targets.ndim() == 1 && predictions.ndim() == 2 {
            // Targets are class indices
            let batch_size = predictions.shape[0];
            let num_classes = predictions.shape[1];
            let mut loss = 0.0;

            for b in 0..batch_size {
                let target_class = targets.data[b] as usize;
                let prob = probs.data[b * num_classes + target_class].clamp(eps, 1.0 - eps);
                loss -= prob.ln();
            }

            loss / batch_size as f64
        } else {
            // Targets are one-hot encoded
            let n = if predictions.ndim() == 2 {
                predictions.shape[0] as f64
            } else {
                1.0
            };

            let loss: f64 = probs
                .data
                .iter()
                .zip(&targets.data)
                .map(|(p, t)| {
                    if *t > 0.0 {
                        -t * p.clamp(eps, 1.0 - eps).ln()
                    } else {
                        0.0
                    }
                })
                .sum();

            loss / n
        }
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let probs = if self.from_logits {
            self.softmax(predictions)
        } else {
            predictions.clone()
        };

        if targets.ndim() == 1 && predictions.ndim() == 2 {
            // Targets are class indices - convert to one-hot
            let batch_size = predictions.shape[0];
            let num_classes = predictions.shape[1];
            let mut grad = probs.data.clone();

            for b in 0..batch_size {
                let target_class = targets.data[b] as usize;
                grad[b * num_classes + target_class] -= 1.0;
            }

            // Average over batch
            let grad: Vec<f64> = grad.iter().map(|g| g / batch_size as f64).collect();
            Tensor::from_vec(grad, predictions.shape.clone())
        } else {
            // Targets are one-hot encoded
            // Gradient: softmax - target (for from_logits=true)
            // Gradient: -target / pred (for from_logits=false)
            let n = if predictions.ndim() == 2 {
                predictions.shape[0] as f64
            } else {
                1.0
            };

            if self.from_logits {
                let grad: Vec<f64> = probs
                    .data
                    .iter()
                    .zip(&targets.data)
                    .map(|(p, t)| (p - t) / n)
                    .collect();
                Tensor::from_vec(grad, predictions.shape.clone())
            } else {
                let eps = 1e-15;
                let grad: Vec<f64> = predictions
                    .data
                    .iter()
                    .zip(&targets.data)
                    .map(|(p, t)| -t / p.clamp(eps, 1.0 - eps) / n)
                    .collect();
                Tensor::from_vec(grad, predictions.shape.clone())
            }
        }
    }
}

/// Functional interface for cross-entropy loss with logits
pub fn cross_entropy_loss(logits: &Tensor, targets: &Tensor) -> (f64, Tensor) {
    let loss = CrossEntropyLoss::from_logits();
    (loss.forward(logits, targets), loss.backward(logits, targets))
}

/// Binary Cross-Entropy Loss
///
/// BCE = -(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred))
///
/// ## Gradient
/// dL/dy_pred = -y_true/y_pred + (1-y_true)/(1-y_pred)
///            = (y_pred - y_true) / (y_pred * (1 - y_pred))
///
/// ## When to Use
/// - Binary classification (0/1 outputs)
/// - Multi-label classification (multiple independent binary decisions)
pub struct BCELoss {
    /// Whether to apply sigmoid internally (for raw logits)
    from_logits: bool,
}

impl BCELoss {
    /// Create BCE loss for sigmoid outputs (values in [0, 1])
    pub fn new() -> Self {
        BCELoss { from_logits: false }
    }

    /// Create BCE loss for raw logits (applies sigmoid internally)
    pub fn from_logits() -> Self {
        BCELoss { from_logits: true }
    }

    fn sigmoid(&self, x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }
}

impl Default for BCELoss {
    fn default() -> Self {
        Self::new()
    }
}

impl Loss for BCELoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        assert_eq!(predictions.shape, targets.shape, "Shape mismatch in BCE loss");
        
        let eps = 1e-15;
        let n = predictions.numel() as f64;

        let loss: f64 = predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| {
                let prob = if self.from_logits {
                    self.sigmoid(*p)
                } else {
                    *p
                };
                let prob = prob.clamp(eps, 1.0 - eps);
                -(t * prob.ln() + (1.0 - t) * (1.0 - prob).ln())
            })
            .sum();

        loss / n
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let eps = 1e-15;
        let n = predictions.numel() as f64;

        if self.from_logits {
            // Combined sigmoid + BCE gradient: sigmoid(x) - y
            let grad: Vec<f64> = predictions
                .data
                .iter()
                .zip(&targets.data)
                .map(|(p, t)| (self.sigmoid(*p) - t) / n)
                .collect();
            Tensor::from_vec(grad, predictions.shape.clone())
        } else {
            // Standard BCE gradient
            let grad: Vec<f64> = predictions
                .data
                .iter()
                .zip(&targets.data)
                .map(|(p, t)| {
                    let p = p.clamp(eps, 1.0 - eps);
                    (-t / p + (1.0 - t) / (1.0 - p)) / n
                })
                .collect();
            Tensor::from_vec(grad, predictions.shape.clone())
        }
    }
}

/// Functional interface for binary cross-entropy loss with logits
pub fn bce_with_logits_loss(logits: &Tensor, targets: &Tensor) -> (f64, Tensor) {
    let loss = BCELoss::from_logits();
    (loss.forward(logits, targets), loss.backward(logits, targets))
}

/// Huber Loss (Smooth L1 Loss)
///
/// Huber loss is less sensitive to outliers than MSE:
/// - For |error| <= delta: L = 0.5 * error²
/// - For |error| > delta:  L = delta * (|error| - 0.5 * delta)
///
/// ## Gradient
/// - For |error| <= delta: dL/dx = error
/// - For |error| > delta:  dL/dx = delta * sign(error)
pub struct HuberLoss {
    delta: f64,
}

impl HuberLoss {
    pub fn new(delta: f64) -> Self {
        HuberLoss { delta }
    }
}

impl Default for HuberLoss {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl Loss for HuberLoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        let n = predictions.numel() as f64;
        let delta = self.delta;

        let loss: f64 = predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| {
                let error = (p - t).abs();
                if error <= delta {
                    0.5 * error * error
                } else {
                    delta * (error - 0.5 * delta)
                }
            })
            .sum();

        loss / n
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.numel() as f64;
        let delta = self.delta;

        let grad: Vec<f64> = predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| {
                let error = p - t;
                let grad = if error.abs() <= delta {
                    error
                } else if error > 0.0 {
                    delta
                } else {
                    -delta
                };
                grad / n
            })
            .collect();

        Tensor::from_vec(grad, predictions.shape.clone())
    }
}

/// L1 Loss (Mean Absolute Error)
///
/// L1 = (1/n) * Σ|y_pred - y_true|
///
/// ## Gradient
/// dL/dy_pred = (1/n) * sign(y_pred - y_true)
pub struct L1Loss;

impl L1Loss {
    pub fn new() -> Self {
        L1Loss
    }
}

impl Default for L1Loss {
    fn default() -> Self {
        Self::new()
    }
}

impl Loss for L1Loss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        let n = predictions.numel() as f64;
        predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| (p - t).abs())
            .sum::<f64>()
            / n
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let n = predictions.numel() as f64;
        let grad: Vec<f64> = predictions
            .data
            .iter()
            .zip(&targets.data)
            .map(|(p, t)| {
                let diff = p - t;
                if diff > 0.0 {
                    1.0 / n
                } else if diff < 0.0 {
                    -1.0 / n
                } else {
                    0.0
                }
            })
            .collect();

        Tensor::from_vec(grad, predictions.shape.clone())
    }
}

/// KL Divergence Loss
///
/// KL(P || Q) = Σ P(x) * log(P(x) / Q(x))
///
/// Where P is the true distribution and Q is the predicted distribution.
pub struct KLDivLoss;

impl KLDivLoss {
    pub fn new() -> Self {
        KLDivLoss
    }
}

impl Loss for KLDivLoss {
    fn forward(&self, predictions: &Tensor, targets: &Tensor) -> f64 {
        let eps = 1e-15;
        let n = predictions.numel() as f64;

        let loss: f64 = targets
            .data
            .iter()
            .zip(&predictions.data)
            .map(|(p, q)| {
                if *p > 0.0 {
                    p * (p / q.clamp(eps, 1.0)).ln()
                } else {
                    0.0
                }
            })
            .sum();

        loss / n
    }

    fn backward(&self, predictions: &Tensor, targets: &Tensor) -> Tensor {
        let eps = 1e-15;
        let n = predictions.numel() as f64;

        let grad: Vec<f64> = targets
            .data
            .iter()
            .zip(&predictions.data)
            .map(|(p, q)| -p / q.clamp(eps, 1.0) / n)
            .collect();

        Tensor::from_vec(grad, predictions.shape.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mse_loss() {
        let pred = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let target = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        
        let (loss, _) = mse_loss(&pred, &target);
        assert!((loss - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_mse_gradient() {
        let pred = Tensor::from_vec(vec![1.0, 2.0], vec![2]);
        let target = Tensor::from_vec(vec![0.0, 0.0], vec![2]);
        
        let (loss, grad) = mse_loss(&pred, &target);
        
        // Loss = (1² + 2²) / 2 = 2.5
        assert!((loss - 2.5).abs() < 1e-10);
        
        // Gradient = 2/n * (pred - target) = [1.0, 2.0]
        assert!((grad.data[0] - 1.0).abs() < 1e-10);
        assert!((grad.data[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_cross_entropy_one_hot() {
        // Perfect prediction
        let pred = Tensor::from_vec(vec![0.0, 0.0, 1.0], vec![3]); // After softmax
        let target = Tensor::from_vec(vec![0.0, 0.0, 1.0], vec![3]);
        
        let loss = CrossEntropyLoss::new();
        let l = loss.forward(&pred, &target);
        
        // Loss should be close to 0 for perfect prediction
        assert!(l < 0.01);
    }

    #[test]
    fn test_cross_entropy_indices() {
        // Logits for 2-sample batch, 3 classes
        let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0], vec![2, 3]);
        let targets = Tensor::from_vec(vec![2.0, 0.0], vec![2]); // Class 2 and class 0
        
        let loss = CrossEntropyLoss::from_logits();
        let l = loss.forward(&logits, &targets);
        
        // Loss should be relatively low since predictions align with targets
        assert!(l < 1.0);
    }

    #[test]
    fn test_cross_entropy_gradient() {
        let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![1, 3]);
        let targets = Tensor::from_vec(vec![2.0], vec![1]); // Class 2
        
        let (_, grad) = cross_entropy_loss(&logits, &targets);
        
        // Gradient should sum to 0 (softmax - one_hot sums to 0)
        let sum: f64 = grad.data.iter().sum();
        assert!(sum.abs() < 1e-10);
    }

    #[test]
    fn test_bce_loss() {
        let pred = Tensor::from_vec(vec![0.9, 0.1], vec![2]);
        let target = Tensor::from_vec(vec![1.0, 0.0], vec![2]);
        
        let loss = BCELoss::new();
        let l = loss.forward(&pred, &target);
        
        // Low loss for good predictions
        assert!(l < 0.2);
    }

    #[test]
    fn test_l1_loss() {
        let pred = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let target = Tensor::from_vec(vec![0.0, 0.0, 0.0], vec![3]);
        
        let loss = L1Loss::new();
        let l = loss.forward(&pred, &target);
        
        // L1 = (1 + 2 + 3) / 3 = 2
        assert!((l - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_huber_loss() {
        let pred = Tensor::from_vec(vec![0.5, 2.0], vec![2]);
        let target = Tensor::from_vec(vec![0.0, 0.0], vec![2]);
        
        let loss = HuberLoss::new(1.0);
        let l = loss.forward(&pred, &target);
        
        // For |error|=0.5 <= 1: 0.5 * 0.5² = 0.125
        // For |error|=2.0 > 1: 1.0 * (2.0 - 0.5) = 1.5
        // Mean = (0.125 + 1.5) / 2 = 0.8125
        assert!((l - 0.8125).abs() < 1e-10);
    }
}
