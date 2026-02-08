//! Optimizers Module
//!
//! This module implements gradient descent optimizers for training neural networks.
//!
//! ## Available Optimizers
//! - **SGD**: Stochastic Gradient Descent
//! - **SGD with Momentum**: SGD with velocity term for faster convergence
//! - **Adam**: Adaptive Moment Estimation
//!
//! ## How Optimizers Work
//!
//! All optimizers update parameters to minimize a loss function:
//!
//! ```text
//! θ_new = θ_old - update
//! ```
//!
//! Where `update` depends on the optimizer:
//! - SGD: `update = lr * gradient`
//! - Momentum: `update = lr * velocity` (velocity accumulates gradients)
//! - Adam: `update = lr * m_hat / (sqrt(v_hat) + eps)` (adaptive learning rates)

use crate::tensor::Tensor;

/// Trait for optimizers
pub trait Optimizer {
    /// Perform one optimization step
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]);

    /// Zero all stored state (velocities, moments, etc.)
    fn zero_state(&mut self);

    /// Get the learning rate
    fn learning_rate(&self) -> f64;

    /// Set the learning rate
    fn set_learning_rate(&mut self, lr: f64);
}

/// Stochastic Gradient Descent (SGD)
///
/// The simplest optimizer: `θ = θ - lr * gradient`
///
/// ## Algorithm
/// ```text
/// for each parameter θ:
///     θ = θ - lr * ∂L/∂θ
/// ```
///
/// ## When to Use
/// - Simple problems
/// - When you want predictable behavior
/// - As a baseline for comparison
pub struct SGD {
    /// Learning rate (step size)
    pub lr: f64,
    /// Weight decay (L2 regularization coefficient)
    pub weight_decay: f64,
}

impl SGD {
    /// Create a new SGD optimizer
    pub fn new(lr: f64) -> Self {
        SGD { lr, weight_decay: 0.0 }
    }

    /// Create SGD with weight decay (L2 regularization)
    ///
    /// Weight decay adds a penalty term: L_total = L + (weight_decay/2) * ||θ||²
    /// This encourages smaller weights and can prevent overfitting.
    pub fn with_weight_decay(lr: f64, weight_decay: f64) -> Self {
        SGD { lr, weight_decay }
    }
}

impl Optimizer for SGD {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        for (param, grad) in params.iter_mut().zip(grads.iter()) {
            for i in 0..param.numel() {
                // Weight decay: add λ * θ to gradient (equivalent to L2 regularization)
                let grad_with_decay = grad.data[i] + self.weight_decay * param.data[i];
                param.data[i] -= self.lr * grad_with_decay;
            }
        }
    }

    fn zero_state(&mut self) {
        // SGD has no state to zero
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// SGD with Momentum
///
/// Momentum accumulates gradients over time, providing "inertia" that helps
/// smooth out noisy gradients and accelerate convergence.
///
/// ## Algorithm
/// ```text
/// v = momentum * v + gradient
/// θ = θ - lr * v
/// ```
///
/// The velocity `v` acts like a moving average of gradients, which:
/// 1. Dampens oscillations in directions with high curvature
/// 2. Accelerates in directions with consistent gradients
///
/// ## When to Use
/// - When vanilla SGD oscillates
/// - For faster convergence on smooth surfaces
/// - Typical momentum value: 0.9
pub struct SGDMomentum {
    /// Learning rate
    pub lr: f64,
    /// Momentum coefficient (typically 0.9)
    pub momentum: f64,
    /// Weight decay
    pub weight_decay: f64,
    /// Velocity terms (one per parameter tensor)
    velocities: Vec<Tensor>,
    /// Whether state has been initialized
    initialized: bool,
}

impl SGDMomentum {
    /// Create a new SGD with momentum optimizer
    pub fn new(lr: f64, momentum: f64) -> Self {
        SGDMomentum {
            lr,
            momentum,
            weight_decay: 0.0,
            velocities: Vec::new(),
            initialized: false,
        }
    }

    /// Create with weight decay
    pub fn with_weight_decay(lr: f64, momentum: f64, weight_decay: f64) -> Self {
        SGDMomentum {
            lr,
            momentum,
            weight_decay,
            velocities: Vec::new(),
            initialized: false,
        }
    }

    fn initialize_if_needed(&mut self, params: &[&mut Tensor]) {
        if !self.initialized {
            self.velocities = params
                .iter()
                .map(|p| Tensor::zeros(p.shape.clone()))
                .collect();
            self.initialized = true;
        }
    }
}

impl Optimizer for SGDMomentum {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.initialize_if_needed(params);

        for ((param, grad), velocity) in params.iter_mut().zip(grads.iter()).zip(self.velocities.iter_mut()) {
            for i in 0..param.numel() {
                // Compute gradient with weight decay
                let g = grad.data[i] + self.weight_decay * param.data[i];
                
                // Update velocity: v = momentum * v + g
                velocity.data[i] = self.momentum * velocity.data[i] + g;
                
                // Update parameter: θ = θ - lr * v
                param.data[i] -= self.lr * velocity.data[i];
            }
        }
    }

    fn zero_state(&mut self) {
        for v in &mut self.velocities {
            for x in &mut v.data {
                *x = 0.0;
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Nesterov Momentum
///
/// A variant of momentum that "looks ahead" by computing the gradient
/// at the future position.
///
/// ## Algorithm
/// ```text
/// v = momentum * v + gradient(θ - lr * momentum * v)
/// θ = θ - lr * v
/// ```
///
/// In practice, we use a reformulation:
/// ```text
/// v = momentum * v + lr * gradient
/// θ = θ - momentum * v_old + (1 + momentum) * v_new
/// ```
pub struct Nesterov {
    pub lr: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    velocities: Vec<Tensor>,
    initialized: bool,
}

impl Nesterov {
    pub fn new(lr: f64, momentum: f64) -> Self {
        Nesterov {
            lr,
            momentum,
            weight_decay: 0.0,
            velocities: Vec::new(),
            initialized: false,
        }
    }

    fn initialize_if_needed(&mut self, params: &[&mut Tensor]) {
        if !self.initialized {
            self.velocities = params
                .iter()
                .map(|p| Tensor::zeros(p.shape.clone()))
                .collect();
            self.initialized = true;
        }
    }
}

impl Optimizer for Nesterov {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.initialize_if_needed(params);

        for ((param, grad), velocity) in params.iter_mut().zip(grads.iter()).zip(self.velocities.iter_mut()) {
            for i in 0..param.numel() {
                let g = grad.data[i] + self.weight_decay * param.data[i];
                
                // Store old velocity
                let v_old = velocity.data[i];
                
                // Update velocity
                velocity.data[i] = self.momentum * v_old + self.lr * g;
                
                // Nesterov update
                param.data[i] -= self.momentum * v_old + (1.0 + self.momentum) * (velocity.data[i] - self.momentum * v_old);
            }
        }
    }

    fn zero_state(&mut self) {
        for v in &mut self.velocities {
            for x in &mut v.data {
                *x = 0.0;
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Adam (Adaptive Moment Estimation)
///
/// Adam combines the benefits of:
/// 1. Momentum (first moment - moving average of gradients)
/// 2. RMSprop (second moment - moving average of squared gradients)
///
/// ## Algorithm
/// ```text
/// m = β₁ * m + (1 - β₁) * g           // First moment (mean)
/// v = β₂ * v + (1 - β₂) * g²          // Second moment (variance)
/// m_hat = m / (1 - β₁^t)              // Bias-corrected first moment
/// v_hat = v / (1 - β₂^t)              // Bias-corrected second moment
/// θ = θ - lr * m_hat / (√v_hat + ε)   // Update
/// ```
///
/// The bias correction compensates for the fact that m and v are initialized
/// to zero and are biased towards zero in early steps.
///
/// ## Default Hyperparameters
/// - β₁ = 0.9 (momentum decay)
/// - β₂ = 0.999 (RMSprop decay)
/// - ε = 1e-8 (numerical stability)
///
/// ## When to Use
/// - Default choice for deep learning
/// - Works well with sparse gradients
/// - Requires less tuning of learning rate
pub struct Adam {
    /// Learning rate
    pub lr: f64,
    /// Exponential decay rate for first moment (momentum)
    pub beta1: f64,
    /// Exponential decay rate for second moment (RMSprop)
    pub beta2: f64,
    /// Small constant for numerical stability
    pub epsilon: f64,
    /// Weight decay (L2 regularization)
    pub weight_decay: f64,
    /// First moment estimates (one per parameter tensor)
    m: Vec<Tensor>,
    /// Second moment estimates (one per parameter tensor)
    v: Vec<Tensor>,
    /// Current timestep (for bias correction)
    t: u64,
    /// Whether state has been initialized
    initialized: bool,
}

impl Adam {
    /// Create a new Adam optimizer with default hyperparameters
    pub fn new(lr: f64) -> Self {
        Adam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            initialized: false,
        }
    }

    /// Create Adam with custom hyperparameters
    pub fn with_params(lr: f64, beta1: f64, beta2: f64, epsilon: f64) -> Self {
        Adam {
            lr,
            beta1,
            beta2,
            epsilon,
            weight_decay: 0.0,
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            initialized: false,
        }
    }

    /// Create Adam with weight decay (AdamW)
    ///
    /// Note: This implements decoupled weight decay as in AdamW,
    /// which is different from L2 regularization in standard Adam.
    pub fn with_weight_decay(lr: f64, weight_decay: f64) -> Self {
        Adam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay,
            m: Vec::new(),
            v: Vec::new(),
            t: 0,
            initialized: false,
        }
    }

    fn initialize_if_needed(&mut self, params: &[&mut Tensor]) {
        if !self.initialized {
            self.m = params
                .iter()
                .map(|p| Tensor::zeros(p.shape.clone()))
                .collect();
            self.v = params
                .iter()
                .map(|p| Tensor::zeros(p.shape.clone()))
                .collect();
            self.initialized = true;
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.initialize_if_needed(params);
        self.t += 1;

        // Bias correction terms
        let bias_correction1 = 1.0 - self.beta1.powi(self.t as i32);
        let bias_correction2 = 1.0 - self.beta2.powi(self.t as i32);

        for (((param, grad), m), v) in params
            .iter_mut()
            .zip(grads.iter())
            .zip(self.m.iter_mut())
            .zip(self.v.iter_mut())
        {
            for i in 0..param.numel() {
                let g = grad.data[i];

                // Update first moment: m = β₁ * m + (1 - β₁) * g
                m.data[i] = self.beta1 * m.data[i] + (1.0 - self.beta1) * g;

                // Update second moment: v = β₂ * v + (1 - β₂) * g²
                v.data[i] = self.beta2 * v.data[i] + (1.0 - self.beta2) * g * g;

                // Bias-corrected estimates
                let m_hat = m.data[i] / bias_correction1;
                let v_hat = v.data[i] / bias_correction2;

                // Update with optional weight decay (AdamW style)
                let update = self.lr * m_hat / (v_hat.sqrt() + self.epsilon)
                    + self.lr * self.weight_decay * param.data[i];
                
                param.data[i] -= update;
            }
        }
    }

    fn zero_state(&mut self) {
        self.t = 0;
        for m in &mut self.m {
            for x in &mut m.data {
                *x = 0.0;
            }
        }
        for v in &mut self.v {
            for x in &mut v.data {
                *x = 0.0;
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// RMSprop optimizer
///
/// RMSprop adapts learning rates based on a moving average of squared gradients.
///
/// ## Algorithm
/// ```text
/// v = decay * v + (1 - decay) * g²
/// θ = θ - lr * g / (√v + ε)
/// ```
pub struct RMSprop {
    pub lr: f64,
    pub decay: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    v: Vec<Tensor>,
    initialized: bool,
}

impl RMSprop {
    pub fn new(lr: f64) -> Self {
        RMSprop {
            lr,
            decay: 0.99,
            epsilon: 1e-8,
            weight_decay: 0.0,
            v: Vec::new(),
            initialized: false,
        }
    }

    pub fn with_params(lr: f64, decay: f64, epsilon: f64) -> Self {
        RMSprop {
            lr,
            decay,
            epsilon,
            weight_decay: 0.0,
            v: Vec::new(),
            initialized: false,
        }
    }

    fn initialize_if_needed(&mut self, params: &[&mut Tensor]) {
        if !self.initialized {
            self.v = params
                .iter()
                .map(|p| Tensor::zeros(p.shape.clone()))
                .collect();
            self.initialized = true;
        }
    }
}

impl Optimizer for RMSprop {
    fn step(&mut self, params: &mut [&mut Tensor], grads: &[&Tensor]) {
        self.initialize_if_needed(params);

        for ((param, grad), v) in params.iter_mut().zip(grads.iter()).zip(self.v.iter_mut()) {
            for i in 0..param.numel() {
                let g = grad.data[i] + self.weight_decay * param.data[i];
                
                // Update moving average of squared gradients
                v.data[i] = self.decay * v.data[i] + (1.0 - self.decay) * g * g;
                
                // Update parameter
                param.data[i] -= self.lr * g / (v.data[i].sqrt() + self.epsilon);
            }
        }
    }

    fn zero_state(&mut self) {
        for v in &mut self.v {
            for x in &mut v.data {
                *x = 0.0;
            }
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Learning rate scheduler trait
pub trait LRScheduler {
    /// Get the learning rate for the given epoch
    fn get_lr(&self, epoch: usize) -> f64;
}

/// Step decay scheduler
///
/// Reduces learning rate by a factor every `step_size` epochs.
pub struct StepLR {
    pub initial_lr: f64,
    pub step_size: usize,
    pub gamma: f64,
}

impl StepLR {
    pub fn new(initial_lr: f64, step_size: usize, gamma: f64) -> Self {
        StepLR { initial_lr, step_size, gamma }
    }
}

impl LRScheduler for StepLR {
    fn get_lr(&self, epoch: usize) -> f64 {
        self.initial_lr * self.gamma.powi((epoch / self.step_size) as i32)
    }
}

/// Exponential decay scheduler
pub struct ExponentialLR {
    pub initial_lr: f64,
    pub gamma: f64,
}

impl ExponentialLR {
    pub fn new(initial_lr: f64, gamma: f64) -> Self {
        ExponentialLR { initial_lr, gamma }
    }
}

impl LRScheduler for ExponentialLR {
    fn get_lr(&self, epoch: usize) -> f64 {
        self.initial_lr * self.gamma.powi(epoch as i32)
    }
}

/// Cosine annealing scheduler
///
/// Smoothly decreases learning rate following a cosine curve.
pub struct CosineAnnealingLR {
    pub initial_lr: f64,
    pub min_lr: f64,
    pub total_epochs: usize,
}

impl CosineAnnealingLR {
    pub fn new(initial_lr: f64, min_lr: f64, total_epochs: usize) -> Self {
        CosineAnnealingLR { initial_lr, min_lr, total_epochs }
    }
}

impl LRScheduler for CosineAnnealingLR {
    fn get_lr(&self, epoch: usize) -> f64 {
        let epoch = epoch.min(self.total_epochs);
        let cos_val = (std::f64::consts::PI * epoch as f64 / self.total_epochs as f64).cos();
        self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (1.0 + cos_val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgd() {
        let mut sgd = SGD::new(0.1);
        let mut param = Tensor::from_vec(vec![1.0, 2.0], vec![2]);
        let grad = Tensor::from_vec(vec![0.5, 0.5], vec![2]);

        sgd.step(&mut [&mut param], &[&grad]);

        // param = param - lr * grad = [1.0 - 0.05, 2.0 - 0.05] = [0.95, 1.95]
        assert!((param.data[0] - 0.95).abs() < 1e-10);
        assert!((param.data[1] - 1.95).abs() < 1e-10);
    }

    #[test]
    fn test_sgd_momentum() {
        let mut opt = SGDMomentum::new(0.1, 0.9);
        let mut param = Tensor::from_vec(vec![1.0], vec![1]);
        let grad = Tensor::from_vec(vec![1.0], vec![1]);

        // First step: v = 0.9*0 + 1.0 = 1.0, param = 1.0 - 0.1*1.0 = 0.9
        opt.step(&mut [&mut param], &[&grad]);
        assert!((param.data[0] - 0.9).abs() < 1e-10);

        // Second step: v = 0.9*1.0 + 1.0 = 1.9, param = 0.9 - 0.1*1.9 = 0.71
        opt.step(&mut [&mut param], &[&grad]);
        assert!((param.data[0] - 0.71).abs() < 1e-10);
    }

    #[test]
    fn test_adam() {
        let mut adam = Adam::new(0.01);
        let mut param = Tensor::from_vec(vec![0.5], vec![1]);
        let grad = Tensor::from_vec(vec![0.1], vec![1]);

        // Take a few steps
        for _ in 0..10 {
            adam.step(&mut [&mut param], &[&grad]);
        }

        // Parameter should decrease (gradient is positive)
        assert!(param.data[0] < 0.5);
    }

    #[test]
    fn test_step_lr() {
        let scheduler = StepLR::new(0.1, 10, 0.1);
        
        assert!((scheduler.get_lr(0) - 0.1).abs() < 1e-10);
        assert!((scheduler.get_lr(9) - 0.1).abs() < 1e-10);
        assert!((scheduler.get_lr(10) - 0.01).abs() < 1e-10);
        assert!((scheduler.get_lr(20) - 0.001).abs() < 1e-10);
    }

    #[test]
    fn test_cosine_annealing() {
        let scheduler = CosineAnnealingLR::new(0.1, 0.001, 100);
        
        // At epoch 0, should be initial_lr
        assert!((scheduler.get_lr(0) - 0.1).abs() < 1e-10);
        
        // At epoch 100, should be min_lr
        assert!((scheduler.get_lr(100) - 0.001).abs() < 1e-10);
        
        // At epoch 50, should be midway
        let mid_lr = scheduler.get_lr(50);
        assert!(mid_lr > 0.001 && mid_lr < 0.1);
    }
}
