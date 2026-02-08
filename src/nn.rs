//! Neural Network Layers Module
//!
//! This module provides common neural network layers built on top of our
//! tensor and autograd primitives.
//!
//! ## Layer Types
//! - **Linear**: Fully connected layer (y = Wx + b)
//! - **ReLU**: Rectified Linear Unit activation
//! - **Sigmoid**: Sigmoid activation
//! - **Softmax**: Softmax activation (for classification)
//! - **Tanh**: Hyperbolic tangent activation
//! - **Sequential**: Container for stacking layers

use crate::tensor::Tensor;

/// Trait for neural network modules
///
/// Every layer implements this trait, allowing them to be composed.
pub trait Module {
    /// Forward pass - compute output from input
    fn forward(&self, input: &Tensor) -> Tensor;

    /// Backward pass - compute gradients given upstream gradient
    ///
    /// Returns gradient with respect to input
    fn backward(&mut self, grad_output: &Tensor) -> Tensor;

    /// Get all trainable parameters
    fn parameters(&self) -> Vec<&Tensor>;

    /// Get mutable references to all trainable parameters
    fn parameters_mut(&mut self) -> Vec<&mut Tensor>;

    /// Get all gradients
    fn gradients(&self) -> Vec<&Tensor>;

    /// Zero out all gradients
    fn zero_grad(&mut self);

    /// Update parameters: param -= lr * grad
    fn update(&mut self, lr: f64) {
        let params = self.parameters_mut();
        let grads: Vec<Tensor> = self.gradients().iter().map(|g| (*g).clone()).collect();
        
        for (param, grad) in params.into_iter().zip(grads.iter()) {
            for i in 0..param.numel() {
                param.data[i] -= lr * grad.data[i];
            }
        }
    }
}

/// Linear (fully connected) layer
///
/// Computes: y = x @ W^T + b
///
/// Where:
/// - x: input tensor of shape [batch, in_features]
/// - W: weight matrix of shape [out_features, in_features]
/// - b: bias vector of shape [out_features]
/// - y: output tensor of shape [batch, out_features]
///
/// ## Gradient Computation
///
/// Given upstream gradient dL/dy:
/// - dL/dW = (dL/dy)^T @ x
/// - dL/db = sum(dL/dy, axis=0)
/// - dL/dx = dL/dy @ W
pub struct Linear {
    /// Weight matrix [out_features, in_features]
    pub weight: Tensor,
    /// Bias vector [out_features]
    pub bias: Tensor,
    /// Gradient for weights
    pub weight_grad: Tensor,
    /// Gradient for bias
    pub bias_grad: Tensor,
    /// Cached input for backward pass
    input_cache: Option<Tensor>,
}

impl Linear {
    /// Create a new linear layer with Xavier initialization
    ///
    /// Xavier initialization: W ~ U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))
    /// This helps maintain variance across layers.
    pub fn new(in_features: usize, out_features: usize) -> Self {
        // Xavier/Glorot initialization
        let limit = (6.0 / (in_features + out_features) as f64).sqrt();
        let weight = Tensor::rand(vec![out_features, in_features], 42)
            .mul_scalar(2.0 * limit)
            .add_scalar(-limit);
        
        let bias = Tensor::zeros(vec![out_features]);

        Linear {
            weight_grad: Tensor::zeros(vec![out_features, in_features]),
            bias_grad: Tensor::zeros(vec![out_features]),
            weight,
            bias,
            input_cache: None,
        }
    }

    /// Create with specific seed for reproducibility
    pub fn with_seed(in_features: usize, out_features: usize, seed: u64) -> Self {
        let limit = (6.0 / (in_features + out_features) as f64).sqrt();
        let weight = Tensor::rand(vec![out_features, in_features], seed)
            .mul_scalar(2.0 * limit)
            .add_scalar(-limit);
        
        let bias = Tensor::zeros(vec![out_features]);

        Linear {
            weight_grad: Tensor::zeros(vec![out_features, in_features]),
            bias_grad: Tensor::zeros(vec![out_features]),
            weight,
            bias,
            input_cache: None,
        }
    }

    /// Create with Kaiming/He initialization (better for ReLU)
    ///
    /// W ~ N(0, sqrt(2/fan_in))
    pub fn with_kaiming(in_features: usize, out_features: usize, seed: u64) -> Self {
        let std = (2.0 / in_features as f64).sqrt();
        let weight = Tensor::randn(vec![out_features, in_features], seed)
            .mul_scalar(std);
        
        let bias = Tensor::zeros(vec![out_features]);

        Linear {
            weight_grad: Tensor::zeros(vec![out_features, in_features]),
            bias_grad: Tensor::zeros(vec![out_features]),
            weight,
            bias,
            input_cache: None,
        }
    }
}

impl Module for Linear {
    fn forward(&self, input: &Tensor) -> Tensor {
        // Handle both 1D and 2D inputs
        let (batch_size, in_features) = if input.ndim() == 1 {
            (1, input.shape[0])
        } else {
            (input.shape[0], input.shape[1])
        };

        assert_eq!(
            in_features,
            self.weight.shape[1],
            "Input features {} don't match weight features {}",
            in_features,
            self.weight.shape[1]
        );

        let out_features = self.weight.shape[0];
        let mut output = vec![0.0; batch_size * out_features];

        // y = x @ W^T + b
        // For each sample in batch
        for b in 0..batch_size {
            for o in 0..out_features {
                let mut sum = self.bias.data[o];
                for i in 0..in_features {
                    let x_idx = if input.ndim() == 1 { i } else { b * in_features + i };
                    sum += input.data[x_idx] * self.weight.data[o * in_features + i];
                }
                output[b * out_features + o] = sum;
            }
        }

        if input.ndim() == 1 {
            Tensor::from_vec(output, vec![out_features])
        } else {
            Tensor::from_vec(output, vec![batch_size, out_features])
        }
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self.input_cache.as_ref().expect("Must call forward before backward");
        
        let (batch_size, in_features) = if input.ndim() == 1 {
            (1, input.shape[0])
        } else {
            (input.shape[0], input.shape[1])
        };
        let out_features = self.weight.shape[0];

        // Reshape grad_output if needed
        let grad_out = if grad_output.ndim() == 1 {
            grad_output.reshape(vec![1, out_features])
        } else {
            grad_output.clone()
        };

        // dL/dW = (dL/dy)^T @ x
        // For each weight w[o][i]: dL/dw[o][i] = sum_b dL/dy[b][o] * x[b][i]
        for o in 0..out_features {
            for i in 0..in_features {
                let mut grad_sum = 0.0;
                for b in 0..batch_size {
                    let x_val = if input.ndim() == 1 {
                        input.data[i]
                    } else {
                        input.data[b * in_features + i]
                    };
                    grad_sum += grad_out.data[b * out_features + o] * x_val;
                }
                self.weight_grad.data[o * in_features + i] += grad_sum;
            }
        }

        // dL/db = sum(dL/dy, axis=0)
        for o in 0..out_features {
            let mut grad_sum = 0.0;
            for b in 0..batch_size {
                grad_sum += grad_out.data[b * out_features + o];
            }
            self.bias_grad.data[o] += grad_sum;
        }

        // dL/dx = dL/dy @ W
        let mut grad_input = vec![0.0; batch_size * in_features];
        for b in 0..batch_size {
            for i in 0..in_features {
                let mut sum = 0.0;
                for o in 0..out_features {
                    sum += grad_out.data[b * out_features + o] * self.weight.data[o * in_features + i];
                }
                grad_input[b * in_features + i] = sum;
            }
        }

        if input.ndim() == 1 {
            Tensor::from_vec(grad_input, vec![in_features])
        } else {
            Tensor::from_vec(grad_input, vec![batch_size, in_features])
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight, &self.bias]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.weight, &mut self.bias]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![&self.weight_grad, &self.bias_grad]
    }

    fn zero_grad(&mut self) {
        self.weight_grad = Tensor::zeros(self.weight.shape.clone());
        self.bias_grad = Tensor::zeros(self.bias.shape.clone());
    }
}

/// A Linear layer that caches input during forward for backward pass
pub struct LinearWithCache {
    inner: Linear,
}

impl LinearWithCache {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        LinearWithCache {
            inner: Linear::new(in_features, out_features),
        }
    }

    pub fn with_seed(in_features: usize, out_features: usize, seed: u64) -> Self {
        LinearWithCache {
            inner: Linear::with_seed(in_features, out_features, seed),
        }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        self.inner.input_cache = Some(input.clone());
        self.inner.forward(input)
    }
}

impl std::ops::Deref for LinearWithCache {
    type Target = Linear;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::ops::DerefMut for LinearWithCache {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// ReLU activation: max(0, x)
///
/// ## Gradient
/// dL/dx = dL/dy * (1 if x > 0 else 0)
pub struct ReLU {
    input_cache: Option<Tensor>,
}

impl ReLU {
    pub fn new() -> Self {
        ReLU { input_cache: None }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());
        self.forward(input)
    }
}

impl Default for ReLU {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for ReLU {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.map(|x| x.max(0.0))
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self.input_cache.as_ref().expect("Must call forward before backward");
        
        let grad: Vec<f64> = input
            .data
            .iter()
            .zip(&grad_output.data)
            .map(|(x, g)| if *x > 0.0 { *g } else { 0.0 })
            .collect();
        
        Tensor::from_vec(grad, grad_output.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Sigmoid activation: 1 / (1 + e^-x)
///
/// ## Gradient
/// dL/dx = dL/dy * sigmoid(x) * (1 - sigmoid(x))
pub struct Sigmoid {
    output_cache: Option<Tensor>,
}

impl Sigmoid {
    pub fn new() -> Self {
        Sigmoid { output_cache: None }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        let output = self.forward(input);
        self.output_cache = Some(output.clone());
        output
    }
}

impl Default for Sigmoid {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Sigmoid {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.map(|x| 1.0 / (1.0 + (-x).exp()))
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let output = self.output_cache.as_ref().expect("Must call forward before backward");
        
        // d sigmoid/dx = sigmoid * (1 - sigmoid)
        let grad: Vec<f64> = output
            .data
            .iter()
            .zip(&grad_output.data)
            .map(|(s, g)| g * s * (1.0 - s))
            .collect();
        
        Tensor::from_vec(grad, grad_output.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Tanh activation: (e^x - e^-x) / (e^x + e^-x)
///
/// ## Gradient
/// dL/dx = dL/dy * (1 - tanh(x)^2)
pub struct Tanh {
    output_cache: Option<Tensor>,
}

impl Tanh {
    pub fn new() -> Self {
        Tanh { output_cache: None }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        let output = self.forward(input);
        self.output_cache = Some(output.clone());
        output
    }
}

impl Default for Tanh {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Tanh {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.map(|x| x.tanh())
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let output = self.output_cache.as_ref().expect("Must call forward before backward");
        
        // d tanh/dx = 1 - tanh^2
        let grad: Vec<f64> = output
            .data
            .iter()
            .zip(&grad_output.data)
            .map(|(t, g)| g * (1.0 - t * t))
            .collect();
        
        Tensor::from_vec(grad, grad_output.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Softmax activation: exp(x_i) / sum(exp(x_j))
///
/// Applied along the last dimension.
///
/// ## Gradient
/// For softmax output s, the Jacobian is:
/// ds_i/dx_j = s_i * (delta_ij - s_j)
///
/// For cross-entropy loss, the combined gradient simplifies to: s - y
pub struct Softmax {
    output_cache: Option<Tensor>,
}

impl Softmax {
    pub fn new() -> Self {
        Softmax { output_cache: None }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        let output = self.forward(input);
        self.output_cache = Some(output.clone());
        output
    }
}

impl Default for Softmax {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Softmax {
    fn forward(&self, input: &Tensor) -> Tensor {
        if input.ndim() == 1 {
            // Single vector
            let max_val = input.max();
            let exp_vals: Vec<f64> = input.data.iter().map(|x| (x - max_val).exp()).collect();
            let sum: f64 = exp_vals.iter().sum();
            let softmax: Vec<f64> = exp_vals.iter().map(|x| x / sum).collect();
            Tensor::from_vec(softmax, input.shape.clone())
        } else if input.ndim() == 2 {
            // Batch of vectors - apply softmax to each row
            let (batch_size, features) = (input.shape[0], input.shape[1]);
            let mut result = vec![0.0; batch_size * features];

            for b in 0..batch_size {
                // Find max for numerical stability
                let mut max_val = f64::NEG_INFINITY;
                for f in 0..features {
                    let val = input.data[b * features + f];
                    if val > max_val {
                        max_val = val;
                    }
                }

                // Compute exp and sum
                let mut sum = 0.0;
                for f in 0..features {
                    let exp_val = (input.data[b * features + f] - max_val).exp();
                    result[b * features + f] = exp_val;
                    sum += exp_val;
                }

                // Normalize
                for f in 0..features {
                    result[b * features + f] /= sum;
                }
            }

            Tensor::from_vec(result, input.shape.clone())
        } else {
            panic!("Softmax only supports 1D and 2D tensors");
        }
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let output = self.output_cache.as_ref().expect("Must call forward before backward");
        
        // Full Jacobian computation
        // ds_i/dx_j = s_i * (delta_ij - s_j)
        // dL/dx_i = sum_j dL/ds_j * ds_j/dx_i
        //         = sum_j dL/ds_j * s_j * (delta_ij - s_i)
        //         = dL/ds_i * s_i - s_i * sum_j dL/ds_j * s_j
        //         = s_i * (dL/ds_i - sum_j dL/ds_j * s_j)

        if output.ndim() == 1 {
            let dot: f64 = output
                .data
                .iter()
                .zip(&grad_output.data)
                .map(|(s, g)| s * g)
                .sum();

            let grad: Vec<f64> = output
                .data
                .iter()
                .zip(&grad_output.data)
                .map(|(s, g)| s * (g - dot))
                .collect();

            Tensor::from_vec(grad, output.shape.clone())
        } else {
            let (batch_size, features) = (output.shape[0], output.shape[1]);
            let mut grad = vec![0.0; batch_size * features];

            for b in 0..batch_size {
                // Compute dot product for this sample
                let mut dot = 0.0;
                for f in 0..features {
                    dot += output.data[b * features + f] * grad_output.data[b * features + f];
                }

                // Compute gradient
                for f in 0..features {
                    let s = output.data[b * features + f];
                    let g = grad_output.data[b * features + f];
                    grad[b * features + f] = s * (g - dot);
                }
            }

            Tensor::from_vec(grad, output.shape.clone())
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Leaky ReLU activation: x if x > 0 else alpha * x
pub struct LeakyReLU {
    alpha: f64,
    input_cache: Option<Tensor>,
}

impl LeakyReLU {
    pub fn new(alpha: f64) -> Self {
        LeakyReLU { alpha, input_cache: None }
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());
        self.forward(input)
    }
}

impl Module for LeakyReLU {
    fn forward(&self, input: &Tensor) -> Tensor {
        let alpha = self.alpha;
        input.map(|x| if x > 0.0 { x } else { alpha * x })
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let input = self.input_cache.as_ref().expect("Must call forward before backward");
        let alpha = self.alpha;
        
        let grad: Vec<f64> = input
            .data
            .iter()
            .zip(&grad_output.data)
            .map(|(x, g)| if *x > 0.0 { *g } else { alpha * g })
            .collect();
        
        Tensor::from_vec(grad, grad_output.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Dropout layer - randomly zeros elements during training
pub struct Dropout {
    rate: f64,
    training: bool,
    mask: Option<Vec<bool>>,
    seed: u64,
}

impl Dropout {
    pub fn new(rate: f64) -> Self {
        assert!(rate >= 0.0 && rate < 1.0, "Dropout rate must be in [0, 1)");
        Dropout {
            rate,
            training: true,
            mask: None,
            seed: 12345,
        }
    }

    pub fn train(&mut self) {
        self.training = true;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    pub fn forward_cached(&mut self, input: &Tensor) -> Tensor {
        if !self.training || self.rate == 0.0 {
            return input.clone();
        }

        // Generate random mask
        let mask: Vec<bool> = {
            let rand = Tensor::rand(input.shape.clone(), self.seed);
            self.seed = self.seed.wrapping_add(1);
            rand.data.iter().map(|&r| r >= self.rate).collect()
        };

        // Apply mask and scale by 1/(1-rate) for inverted dropout
        let scale = 1.0 / (1.0 - self.rate);
        let data: Vec<f64> = input
            .data
            .iter()
            .zip(&mask)
            .map(|(x, &m)| if m { x * scale } else { 0.0 })
            .collect();

        self.mask = Some(mask);
        Tensor::from_vec(data, input.shape.clone())
    }
}

impl Module for Dropout {
    fn forward(&self, input: &Tensor) -> Tensor {
        if !self.training || self.rate == 0.0 {
            return input.clone();
        }
        // Note: forward without caching won't have consistent mask with backward
        input.clone()
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        if !self.training || self.rate == 0.0 {
            return grad_output.clone();
        }

        let mask = self.mask.as_ref().expect("Must call forward before backward");
        let scale = 1.0 / (1.0 - self.rate);

        let grad: Vec<f64> = grad_output
            .data
            .iter()
            .zip(mask)
            .map(|(g, &m)| if m { g * scale } else { 0.0 })
            .collect();

        Tensor::from_vec(grad, grad_output.shape.clone())
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![]
    }

    fn zero_grad(&mut self) {}
}

/// Sequential container - chains modules together
///
/// Forward pass applies each module in order.
/// Backward pass applies in reverse order.
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn Module>>) -> Self {
        Sequential { layers }
    }

    /// Add a layer to the sequence
    pub fn add(&mut self, layer: Box<dyn Module>) {
        self.layers.push(layer);
    }
}

impl Module for Sequential {
    fn forward(&self, input: &Tensor) -> Tensor {
        let mut x = input.clone();
        for layer in &self.layers {
            x = layer.forward(&x);
        }
        x
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let mut grad = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad);
        }
        grad
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.layers.iter_mut().flat_map(|l| l.parameters_mut()).collect()
    }

    fn gradients(&self) -> Vec<&Tensor> {
        self.layers.iter().flat_map(|l| l.gradients()).collect()
    }

    fn zero_grad(&mut self) {
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }
}

/// Multi-Layer Perceptron (MLP)
///
/// A simple feedforward network with configurable hidden layers.
pub struct MLP {
    /// All layers (linear + activation interleaved)
    pub layers: Vec<Box<dyn Module>>,
    /// Input dimension
    pub input_dim: usize,
    /// Output dimension
    pub output_dim: usize,
}

impl MLP {
    /// Create a new MLP
    ///
    /// # Arguments
    /// * `layer_sizes` - Dimensions for each layer (e.g., [784, 128, 64, 10])
    /// * `activation` - "relu", "sigmoid", or "tanh"
    pub fn new(layer_sizes: &[usize], activation: &str) -> Self {
        assert!(layer_sizes.len() >= 2, "Need at least input and output dimensions");

        let mut layers: Vec<Box<dyn Module>> = Vec::new();

        for i in 0..layer_sizes.len() - 1 {
            // Add linear layer
            layers.push(Box::new(Linear::new(layer_sizes[i], layer_sizes[i + 1])));

            // Add activation (except for last layer)
            if i < layer_sizes.len() - 2 {
                layers.push(match activation {
                    "relu" => Box::new(ReLU::new()) as Box<dyn Module>,
                    "sigmoid" => Box::new(Sigmoid::new()) as Box<dyn Module>,
                    "tanh" => Box::new(Tanh::new()) as Box<dyn Module>,
                    _ => panic!("Unknown activation: {}", activation),
                });
            }
        }

        MLP {
            layers,
            input_dim: layer_sizes[0],
            output_dim: layer_sizes[layer_sizes.len() - 1],
        }
    }
}

impl Module for MLP {
    fn forward(&self, input: &Tensor) -> Tensor {
        let mut x = input.clone();
        for layer in &self.layers {
            x = layer.forward(&x);
        }
        x
    }

    fn backward(&mut self, grad_output: &Tensor) -> Tensor {
        let mut grad = grad_output.clone();
        for layer in self.layers.iter_mut().rev() {
            grad = layer.backward(&grad);
        }
        grad
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.layers.iter_mut().flat_map(|l| l.parameters_mut()).collect()
    }

    fn gradients(&self) -> Vec<&Tensor> {
        self.layers.iter().flat_map(|l| l.gradients()).collect()
    }

    fn zero_grad(&mut self) {
        for layer in &mut self.layers {
            layer.zero_grad();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward() {
        let layer = Linear::with_seed(2, 3, 42);
        let input = Tensor::from_vec(vec![1.0, 2.0], vec![2]);
        let output = layer.forward(&input);
        
        assert_eq!(output.shape, vec![3]);
    }

    #[test]
    fn test_linear_batch() {
        let layer = Linear::with_seed(2, 3, 42);
        let input = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let output = layer.forward(&input);
        
        assert_eq!(output.shape, vec![2, 3]);
    }

    #[test]
    fn test_relu() {
        let relu = ReLU::new();
        let input = Tensor::from_vec(vec![-2.0, -1.0, 0.0, 1.0, 2.0], vec![5]);
        let output = relu.forward(&input);
        
        assert_eq!(output.data, vec![0.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_sigmoid() {
        let sigmoid = Sigmoid::new();
        let input = Tensor::from_vec(vec![0.0], vec![1]);
        let output = sigmoid.forward(&input);
        
        assert!((output.data[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_softmax() {
        let softmax = Softmax::new();
        let input = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
        let output = softmax.forward(&input);
        
        // Sum should be 1
        let sum: f64 = output.data.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
        
        // Output should be ordered
        assert!(output.data[0] < output.data[1]);
        assert!(output.data[1] < output.data[2]);
    }

    #[test]
    fn test_softmax_batch() {
        let softmax = Softmax::new();
        let input = Tensor::from_vec(vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0], vec![2, 3]);
        let output = softmax.forward(&input);
        
        // Each row should sum to 1
        let sum1: f64 = output.data[0..3].iter().sum();
        let sum2: f64 = output.data[3..6].iter().sum();
        assert!((sum1 - 1.0).abs() < 1e-10);
        assert!((sum2 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_mlp() {
        let mlp = MLP::new(&[2, 4, 1], "relu");
        let input = Tensor::from_vec(vec![1.0, 2.0], vec![2]);
        let output = mlp.forward(&input);
        
        assert_eq!(output.shape, vec![1]);
    }
}
