//! MNIST Digit Classification Example
//!
//! This example trains a neural network to classify handwritten digits (0-9)
//! using the MNIST dataset.
//!
//! Network architecture: 784 → 128 → 64 → 10
//! - 784 inputs (28x28 pixel images, flattened)
//! - 128 hidden units with ReLU activation
//! - 64 hidden units with ReLU activation  
//! - 10 outputs (one per digit class)
//!
//! Training uses:
//! - Cross-entropy loss with softmax
//! - Adam optimizer
//! - Mini-batch gradient descent

use micrograd_rs::tensor::Tensor;
use micrograd_rs::nn::{Module, Linear, ReLU, Softmax};
use micrograd_rs::loss::{Loss, CrossEntropyLoss};
use micrograd_rs::optim::{Optimizer, Adam, SGDMomentum};
use micrograd_rs::data::{Dataset, DataLoader, MNIST, accuracy};
use std::time::Instant;

/// Multi-layer perceptron for MNIST
struct MNISTNet {
    // Layers
    fc1: Linear,
    relu1: ReLU,
    fc2: Linear,
    relu2: ReLU,
    fc3: Linear,
    softmax: Softmax,
    
    // Caches for backward pass
    input_cache: Option<Tensor>,
    fc1_out_cache: Option<Tensor>,
    relu1_out_cache: Option<Tensor>,
    fc2_out_cache: Option<Tensor>,
    relu2_out_cache: Option<Tensor>,
    fc3_out_cache: Option<Tensor>,
}

impl MNISTNet {
    fn new(seed: u64) -> Self {
        MNISTNet {
            // 784 -> 128 -> 64 -> 10
            fc1: Linear::with_seed(784, 128, seed),
            relu1: ReLU::new(),
            fc2: Linear::with_seed(128, 64, seed + 1),
            relu2: ReLU::new(),
            fc3: Linear::with_seed(64, 10, seed + 2),
            softmax: Softmax::new(),
            
            input_cache: None,
            fc1_out_cache: None,
            relu1_out_cache: None,
            fc2_out_cache: None,
            relu2_out_cache: None,
            fc3_out_cache: None,
        }
    }

    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());

        let fc1_out = self.fc1.forward(input);
        self.fc1_out_cache = Some(fc1_out.clone());

        let relu1_out = self.relu1.forward(&fc1_out);
        self.relu1_out_cache = Some(relu1_out.clone());

        let fc2_out = self.fc2.forward(&relu1_out);
        self.fc2_out_cache = Some(fc2_out.clone());

        let relu2_out = self.relu2.forward(&fc2_out);
        self.relu2_out_cache = Some(relu2_out.clone());

        let fc3_out = self.fc3.forward(&relu2_out);
        self.fc3_out_cache = Some(fc3_out.clone());

        self.softmax.forward(&fc3_out)
    }

    /// Forward pass returning logits (before softmax) for cross-entropy loss
    fn forward_logits(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());

        let fc1_out = self.fc1.forward(input);
        self.fc1_out_cache = Some(fc1_out.clone());

        let relu1_out = self.relu1.forward(&fc1_out);
        self.relu1_out_cache = Some(relu1_out.clone());

        let fc2_out = self.fc2.forward(&relu1_out);
        self.fc2_out_cache = Some(fc2_out.clone());

        let relu2_out = self.relu2.forward(&fc2_out);
        self.relu2_out_cache = Some(relu2_out.clone());

        let fc3_out = self.fc3.forward(&relu2_out);
        self.fc3_out_cache = Some(fc3_out.clone());

        fc3_out
    }

    fn backward(&mut self, grad_output: &Tensor) {
        // fc3 backward
        self.fc3.input_cache = self.relu2_out_cache.clone();
        let grad_relu2_out = self.fc3.backward(grad_output);

        // ReLU2 backward
        let relu2_out = self.relu2_out_cache.as_ref().unwrap();
        let fc2_out = self.fc2_out_cache.as_ref().unwrap();
        let grad_fc2_out: Vec<f64> = fc2_out.data.iter()
            .zip(&grad_relu2_out.data)
            .map(|(x, g)| if *x > 0.0 { *g } else { 0.0 })
            .collect();
        let grad_fc2_out = Tensor::from_vec(grad_fc2_out, grad_relu2_out.shape.clone());

        // fc2 backward
        self.fc2.input_cache = self.relu1_out_cache.clone();
        let grad_relu1_out = self.fc2.backward(&grad_fc2_out);

        // ReLU1 backward
        let fc1_out = self.fc1_out_cache.as_ref().unwrap();
        let grad_fc1_out: Vec<f64> = fc1_out.data.iter()
            .zip(&grad_relu1_out.data)
            .map(|(x, g)| if *x > 0.0 { *g } else { 0.0 })
            .collect();
        let grad_fc1_out = Tensor::from_vec(grad_fc1_out, grad_relu1_out.shape.clone());

        // fc1 backward
        self.fc1.input_cache = self.input_cache.clone();
        let _ = self.fc1.backward(&grad_fc1_out);
    }

    fn zero_grad(&mut self) {
        self.fc1.zero_grad();
        self.fc2.zero_grad();
        self.fc3.zero_grad();
    }

    fn parameters(&self) -> Vec<&Tensor> {
        vec![
            &self.fc1.weight, &self.fc1.bias,
            &self.fc2.weight, &self.fc2.bias,
            &self.fc3.weight, &self.fc3.bias,
        ]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![
            &mut self.fc1.weight, &mut self.fc1.bias,
            &mut self.fc2.weight, &mut self.fc2.bias,
            &mut self.fc3.weight, &mut self.fc3.bias,
        ]
    }

    fn gradients(&self) -> Vec<&Tensor> {
        vec![
            &self.fc1.weight_grad, &self.fc1.bias_grad,
            &self.fc2.weight_grad, &self.fc2.bias_grad,
            &self.fc3.weight_grad, &self.fc3.bias_grad,
        ]
    }

    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}

fn main() {
    println!("╔═══════════════════════════════════════════════════════════════╗");
    println!("║      micrograd-rs: MNIST Digit Classification Example         ║");
    println!("╚═══════════════════════════════════════════════════════════════╝");
    println!();

    // Configuration
    let batch_size = 32;
    let epochs = 5;
    let learning_rate = 0.001;
    let train_samples = 5000;  // Use subset for faster training
    let test_samples = 1000;

    // Create synthetic MNIST data
    println!("Creating synthetic MNIST dataset...");
    println!("  Training samples: {}", train_samples);
    println!("  Test samples: {}", test_samples);
    
    let train_data = MNIST::synthetic(train_samples, 42);
    let test_data = MNIST::synthetic(test_samples, 123);

    println!();
    println!("Network architecture:");
    println!("  Input:  784 (28×28 flattened image)");
    println!("  Hidden: 128 → ReLU → 64 → ReLU");
    println!("  Output: 10 (digit classes 0-9)");

    // Create model and optimizer
    let mut model = MNISTNet::new(42);
    let mut optimizer = Adam::new(learning_rate);
    let loss_fn = CrossEntropyLoss::from_logits();

    println!("  Parameters: {}", model.num_parameters());
    println!();
    println!("Training configuration:");
    println!("  Batch size: {}", batch_size);
    println!("  Learning rate: {}", learning_rate);
    println!("  Optimizer: Adam");
    println!("  Epochs: {}", epochs);
    println!();

    // Training loop
    println!("═══════════════════════════════════════════════════════════════");
    println!("                        Training                                ");
    println!("═══════════════════════════════════════════════════════════════");

    let total_start = Instant::now();

    for epoch in 0..epochs {
        let epoch_start = Instant::now();
        let mut epoch_loss = 0.0;
        let mut epoch_correct = 0;
        let mut epoch_total = 0;

        // Create data loader (shuffled each epoch)
        let mut train_loader = DataLoader::new(&train_data, batch_size, true);

        let num_batches = train_loader.num_batches();
        for (batch_idx, (inputs, targets)) in train_loader.by_ref().enumerate() {
            // Zero gradients
            model.zero_grad();

            // Forward pass
            let logits = model.forward_logits(&inputs);

            // Compute loss and gradients
            let loss = loss_fn.forward(&logits, &targets);
            let grad = loss_fn.backward(&logits, &targets);

            // Backward pass
            model.backward(&grad);

            // Update weights
            let mut params = model.parameters_mut();
            let grads: Vec<&Tensor> = model.gradients();
            optimizer.step(&mut params.iter_mut().collect::<Vec<_>>(), &grads);

            // Track metrics
            epoch_loss += loss;
            let batch_acc = accuracy(&logits, &targets);
            epoch_correct += (batch_acc * inputs.shape[0] as f64) as usize;
            epoch_total += inputs.shape[0];

            // Progress indicator
            if (batch_idx + 1) % 50 == 0 || batch_idx == num_batches - 1 {
                print!("\r  Epoch {} [{}/{}]", epoch + 1, batch_idx + 1, num_batches);
            }
        }

        let epoch_duration = epoch_start.elapsed();
        let avg_loss = epoch_loss / num_batches as f64;
        let train_acc = epoch_correct as f64 / epoch_total as f64 * 100.0;

        // Evaluate on test set
        let test_acc = evaluate(&mut model, &test_data, batch_size);

        println!(
            "\r  Epoch {} │ Loss: {:.4} │ Train Acc: {:.1}% │ Test Acc: {:.1}% │ Time: {:.1}s",
            epoch + 1,
            avg_loss,
            train_acc,
            test_acc * 100.0,
            epoch_duration.as_secs_f64()
        );
    }

    let total_duration = total_start.elapsed();
    println!();
    println!("Training completed in {:.1}s", total_duration.as_secs_f64());

    // Final evaluation
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("                      Final Evaluation                          ");
    println!("═══════════════════════════════════════════════════════════════");

    let final_train_acc = evaluate(&mut model, &train_data, batch_size);
    let final_test_acc = evaluate(&mut model, &test_data, batch_size);

    println!("  Training accuracy: {:.2}%", final_train_acc * 100.0);
    println!("  Test accuracy:     {:.2}%", final_test_acc * 100.0);
    println!();

    // Show some predictions
    println!("Sample predictions:");
    println!("─────────────────────────────────────────────────────────────────");
    println!("  Image # │ True Label │ Predicted │ Confidence │ Correct?");
    println!("─────────────────────────────────────────────────────────────────");

    for i in 0..10 {
        let (image, label) = test_data.get(i);
        let output = model.forward(&image);
        
        // Get predicted class
        let pred_class = output.argmax();
        let true_class = label.data[0] as usize;
        let confidence = output.data[pred_class] * 100.0;
        let correct = pred_class == true_class;

        println!(
            "    {:3}   │     {}      │     {}     │   {:5.1}%   │    {}",
            i,
            true_class,
            pred_class,
            confidence,
            if correct { "✓" } else { "✗" }
        );
    }
    println!("─────────────────────────────────────────────────────────────────");

    // Performance stats
    println!();
    println!("Performance:");
    let samples_per_sec = (train_samples * epochs) as f64 / total_duration.as_secs_f64();
    println!("  Throughput: {:.0} samples/second", samples_per_sec);
    println!("  Total parameters: {}", model.num_parameters());
    
    // Memory estimate
    let mem_bytes = model.num_parameters() * 8; // f64 = 8 bytes
    let mem_kb = mem_bytes as f64 / 1024.0;
    println!("  Model memory: {:.1} KB", mem_kb);
}

/// Evaluate model accuracy on a dataset
fn evaluate(model: &mut MNISTNet, dataset: &MNIST, batch_size: usize) -> f64 {
    let mut total_correct = 0;
    let mut total_samples = 0;

    let loader = DataLoader::new(dataset, batch_size, false);

    for (inputs, targets) in loader {
        let logits = model.forward_logits(&inputs);
        let batch_acc = accuracy(&logits, &targets);
        total_correct += (batch_acc * inputs.shape[0] as f64) as usize;
        total_samples += inputs.shape[0];
    }

    total_correct as f64 / total_samples as f64
}
