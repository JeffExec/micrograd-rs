//! XOR Example - Learning the XOR function
//!
//! This is the "hello world" of neural networks.
//! XOR is not linearly separable, so it requires a hidden layer.
//!
//! Truth table:
//! | A | B | A XOR B |
//! |---|---|---------|
//! | 0 | 0 |    0    |
//! | 0 | 1 |    1    |
//! | 1 | 0 |    1    |
//! | 1 | 1 |    0    |

use micrograd_rs::tensor::Tensor;
use micrograd_rs::nn::{Module, Linear, Tanh, Sigmoid};
use micrograd_rs::loss::MSELoss;
use micrograd_rs::optim::{Optimizer, SGD, Adam};

/// A simple 2-layer neural network for XOR
struct XORNet {
    layer1: Linear,
    activation1: Tanh,
    layer2: Linear,
    activation2: Sigmoid,
    // Caches for backward pass
    input_cache: Option<Tensor>,
    hidden_cache: Option<Tensor>,
    hidden_activated_cache: Option<Tensor>,
    output_cache: Option<Tensor>,
}

impl XORNet {
    fn new() -> Self {
        // 2 inputs -> 4 hidden -> 1 output
        XORNet {
            layer1: Linear::with_seed(2, 4, 42),
            activation1: Tanh::new(),
            layer2: Linear::with_seed(4, 1, 123),
            activation2: Sigmoid::new(),
            input_cache: None,
            hidden_cache: None,
            hidden_activated_cache: None,
            output_cache: None,
        }
    }

    fn forward(&mut self, input: &Tensor) -> Tensor {
        self.input_cache = Some(input.clone());
        
        let hidden = self.layer1.forward(input);
        self.hidden_cache = Some(hidden.clone());
        
        let hidden_activated = self.activation1.forward(&hidden);
        self.hidden_activated_cache = Some(hidden_activated.clone());
        
        let output = self.layer2.forward(&hidden_activated);
        self.output_cache = Some(output.clone());
        
        self.activation2.forward(&output)
    }

    fn backward(&mut self, grad_output: &Tensor) {
        // Cache the output for sigmoid backward
        let output = self.output_cache.as_ref().unwrap();
        let sigmoid_output = output.map(|x| 1.0 / (1.0 + (-x).exp()));
        
        // Sigmoid gradient: sigmoid * (1 - sigmoid) * upstream
        let grad_sigmoid: Vec<f64> = sigmoid_output.data.iter()
            .zip(&grad_output.data)
            .map(|(s, g)| s * (1.0 - s) * g)
            .collect();
        let grad_sigmoid = Tensor::from_vec(grad_sigmoid, grad_output.shape.clone());

        // Layer 2 backward
        self.layer2.input_cache = self.hidden_activated_cache.clone();
        let grad_hidden_activated = self.layer2.backward(&grad_sigmoid);

        // Tanh gradient: (1 - tanh^2) * upstream
        let hidden_activated = self.hidden_activated_cache.as_ref().unwrap();
        let grad_tanh: Vec<f64> = hidden_activated.data.iter()
            .zip(&grad_hidden_activated.data)
            .map(|(t, g)| (1.0 - t * t) * g)
            .collect();
        let grad_tanh = Tensor::from_vec(grad_tanh, grad_hidden_activated.shape.clone());

        // Layer 1 backward
        self.layer1.input_cache = self.input_cache.clone();
        let _ = self.layer1.backward(&grad_tanh);
    }

    fn zero_grad(&mut self) {
        self.layer1.zero_grad();
        self.layer2.zero_grad();
    }

    fn update(&mut self, lr: f64) {
        // Update layer 1
        for i in 0..self.layer1.weight.numel() {
            self.layer1.weight.data[i] -= lr * self.layer1.weight_grad.data[i];
        }
        for i in 0..self.layer1.bias.numel() {
            self.layer1.bias.data[i] -= lr * self.layer1.bias_grad.data[i];
        }

        // Update layer 2
        for i in 0..self.layer2.weight.numel() {
            self.layer2.weight.data[i] -= lr * self.layer2.weight_grad.data[i];
        }
        for i in 0..self.layer2.bias.numel() {
            self.layer2.bias.data[i] -= lr * self.layer2.bias_grad.data[i];
        }
    }
}

fn main() {
    println!("╔═══════════════════════════════════════════════════════════════╗");
    println!("║          micrograd-rs: XOR Neural Network Example             ║");
    println!("╚═══════════════════════════════════════════════════════════════╝");
    println!();

    // XOR training data
    let inputs = vec![
        Tensor::from_vec(vec![0.0, 0.0], vec![2]),
        Tensor::from_vec(vec![0.0, 1.0], vec![2]),
        Tensor::from_vec(vec![1.0, 0.0], vec![2]),
        Tensor::from_vec(vec![1.0, 1.0], vec![2]),
    ];
    let targets = vec![
        Tensor::from_vec(vec![0.0], vec![1]),
        Tensor::from_vec(vec![1.0], vec![1]),
        Tensor::from_vec(vec![1.0], vec![1]),
        Tensor::from_vec(vec![0.0], vec![1]),
    ];

    println!("Training data (XOR truth table):");
    println!("  [0, 0] → 0");
    println!("  [0, 1] → 1");
    println!("  [1, 0] → 1");
    println!("  [1, 1] → 0");
    println!();

    // Create network
    let mut net = XORNet::new();
    let loss_fn = MSELoss::new();
    let lr = 0.5;
    let epochs = 1000;

    println!("Network architecture: 2 → 4 (tanh) → 1 (sigmoid)");
    println!("Learning rate: {}", lr);
    println!("Training for {} epochs...", epochs);
    println!();

    // Training loop
    for epoch in 0..epochs {
        let mut total_loss = 0.0;

        for (input, target) in inputs.iter().zip(targets.iter()) {
            // Zero gradients
            net.zero_grad();

            // Forward pass
            let output = net.forward(input);

            // Compute loss
            let loss = loss_fn.forward(&output, target);
            total_loss += loss;

            // Backward pass
            let grad = loss_fn.backward(&output, target);
            net.backward(&grad);

            // Update weights
            net.update(lr);
        }

        // Print progress
        if epoch % 100 == 0 || epoch == epochs - 1 {
            let avg_loss = total_loss / 4.0;
            println!("Epoch {:4} | Loss: {:.6}", epoch, avg_loss);
        }
    }

    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("                         Final Results                          ");
    println!("═══════════════════════════════════════════════════════════════");
    println!();

    // Test the trained network
    println!("Testing trained network:");
    println!("─────────────────────────────────────────────────────────────────");
    println!("  Input     │  Target  │  Output  │ Rounded │  Correct?");
    println!("─────────────────────────────────────────────────────────────────");

    let mut all_correct = true;
    for (input, target) in inputs.iter().zip(targets.iter()) {
        let output = net.forward(input);
        let rounded = if output.data[0] > 0.5 { 1.0 } else { 0.0 };
        let correct = (rounded - target.data[0]).abs() < 0.01;
        if !correct {
            all_correct = false;
        }

        println!(
            "  [{:.0}, {:.0}]   │   {:.0}      │  {:.4}  │   {:.0}     │    {}",
            input.data[0],
            input.data[1],
            target.data[0],
            output.data[0],
            rounded,
            if correct { "✓" } else { "✗" }
        );
    }

    println!("─────────────────────────────────────────────────────────────────");
    if all_correct {
        println!("  ✓ SUCCESS: Network learned XOR perfectly!");
    } else {
        println!("  ✗ Network needs more training");
    }
    println!();

    // Show network parameters
    println!("Final network weights:");
    println!("  Layer 1 (2→4):");
    println!("    Weights: {:?}", &net.layer1.weight.data[..8.min(net.layer1.weight.numel())]);
    println!("    Biases:  {:?}", net.layer1.bias.data);
    println!("  Layer 2 (4→1):");
    println!("    Weights: {:?}", net.layer2.weight.data);
    println!("    Biases:  {:?}", net.layer2.bias.data);
}
