//! # micrograd-rs
//!
//! A neural network library built from scratch in Rust.
//! No external ML dependencies - pure std library only.
//!
//! ## Features
//! - **Tensor**: N-dimensional array with basic operations
//! - **Autograd**: Automatic differentiation with computational graphs
//! - **Layers**: Linear, ReLU, Sigmoid, Softmax
//! - **Loss Functions**: MSE, Cross-entropy
//! - **Optimizers**: SGD, SGD with momentum, Adam
//!
//! ## Example
//! ```rust
//! use micrograd_rs::prelude::*;
//!
//! // Create a simple neural network
//! let mut model = Sequential::new(vec![
//!     Box::new(Linear::new(2, 4)),
//!     Box::new(ReLU::new()),
//!     Box::new(Linear::new(4, 1)),
//!     Box::new(Sigmoid::new()),
//! ]);
//!
//! // Forward pass
//! let input = Tensor::from_vec(vec![1.0, 2.0], vec![1, 2]);
//! let output = model.forward(&input);
//! ```

pub mod tensor;
pub mod autograd;
pub mod nn;
pub mod optim;
pub mod loss;
pub mod data;

/// Prelude module - import everything commonly needed
pub mod prelude {
    pub use crate::tensor::Tensor;
    pub use crate::autograd::Value;
    pub use crate::nn::{Module, Linear, ReLU, Sigmoid, Softmax, Tanh, Sequential};
    pub use crate::optim::{Optimizer, SGD, Adam};
    pub use crate::loss::{mse_loss, cross_entropy_loss, Loss};
    pub use crate::data::{DataLoader, Dataset};
}
