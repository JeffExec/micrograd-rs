//! Benchmarks for micrograd-rs
//!
//! Run with: cargo bench

use micrograd_rs::tensor::Tensor;
use micrograd_rs::nn::{Module, Linear, ReLU};
use micrograd_rs::loss::{Loss, CrossEntropyLoss};
use micrograd_rs::data::MNIST;
use std::time::Instant;

fn benchmark<F>(name: &str, iterations: usize, mut f: F)
where
    F: FnMut(),
{
    // Warmup
    for _ in 0..10 {
        f();
    }

    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let duration = start.elapsed();

    let per_iter = duration.as_nanos() as f64 / iterations as f64;
    let per_iter_us = per_iter / 1000.0;
    
    println!("{:40} {:8.2} µs/iter ({} iterations)", name, per_iter_us, iterations);
}

fn main() {
    println!("═══════════════════════════════════════════════════════════════");
    println!("                    micrograd-rs Benchmarks                     ");
    println!("═══════════════════════════════════════════════════════════════");
    println!();

    // Tensor operations
    println!("Tensor Operations:");
    println!("───────────────────────────────────────────────────────────────");

    let a = Tensor::rand(vec![64, 784], 42);
    let b = Tensor::rand(vec![784, 128], 43);

    benchmark("Tensor creation (64x784)", 1000, || {
        let _ = Tensor::zeros(vec![64, 784]);
    });

    benchmark("Tensor random init (64x784)", 1000, || {
        let _ = Tensor::rand(vec![64, 784], 42);
    });

    benchmark("Tensor randn init (64x784)", 1000, || {
        let _ = Tensor::randn(vec![64, 784], 42);
    });

    benchmark("Matrix multiply (64x784) @ (784x128)", 100, || {
        let _ = a.matmul(&b);
    });

    let c = Tensor::rand(vec![64, 128], 44);
    let d = Tensor::rand(vec![64, 128], 45);

    benchmark("Element-wise add (64x128)", 1000, || {
        let _ = c.add(&d);
    });

    benchmark("Element-wise mul (64x128)", 1000, || {
        let _ = c.mul(&d);
    });

    benchmark("Tensor exp (64x128)", 1000, || {
        let _ = c.exp();
    });

    benchmark("Tensor sum (64x128)", 1000, || {
        let _ = c.sum();
    });

    benchmark("Tensor transpose (64x128)", 1000, || {
        let _ = c.transpose();
    });

    println!();

    // Neural network layers
    println!("Neural Network Layers:");
    println!("───────────────────────────────────────────────────────────────");

    let input = Tensor::rand(vec![32, 784], 42);
    let linear = Linear::with_seed(784, 128, 42);
    let relu = ReLU::new();

    benchmark("Linear forward (32x784 -> 32x128)", 100, || {
        let _ = linear.forward(&input);
    });

    let hidden = linear.forward(&input);
    benchmark("ReLU forward (32x128)", 1000, || {
        let _ = relu.forward(&hidden);
    });

    println!();

    // Full forward pass
    println!("Full Network:");
    println!("───────────────────────────────────────────────────────────────");

    let fc1 = Linear::with_seed(784, 128, 42);
    let fc2 = Linear::with_seed(128, 64, 43);
    let fc3 = Linear::with_seed(64, 10, 44);

    benchmark("Full forward (784->128->64->10, batch=32)", 100, || {
        let x = fc1.forward(&input);
        let x = x.map(|v| v.max(0.0)); // ReLU
        let x = fc2.forward(&x);
        let x = x.map(|v| v.max(0.0)); // ReLU
        let _ = fc3.forward(&x);
    });

    println!();

    // Loss computation
    println!("Loss Functions:");
    println!("───────────────────────────────────────────────────────────────");

    let logits = Tensor::rand(vec![32, 10], 42);
    let targets = Tensor::from_vec((0..32).map(|i| (i % 10) as f64).collect(), vec![32]);
    let loss_fn = CrossEntropyLoss::from_logits();

    benchmark("Cross-entropy loss forward (batch=32)", 1000, || {
        let _ = loss_fn.forward(&logits, &targets);
    });

    benchmark("Cross-entropy loss backward (batch=32)", 1000, || {
        let _ = loss_fn.backward(&logits, &targets);
    });

    println!();

    // Data loading
    println!("Data Loading:");
    println!("───────────────────────────────────────────────────────────────");

    benchmark("Synthetic MNIST creation (1000 samples)", 10, || {
        let _ = MNIST::synthetic(1000, 42);
    });

    let mnist = MNIST::synthetic(1000, 42);
    benchmark("MNIST sample access", 10000, || {
        let _ = mnist.get(42);
    });

    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("                      Benchmark Complete                        ");
    println!("═══════════════════════════════════════════════════════════════");
}
