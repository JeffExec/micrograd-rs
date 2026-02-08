//! Comprehensive Gradient Tests
//!
//! These tests verify gradient computation using numerical gradient checking.
//! For a function f(x), the numerical gradient is approximately:
//!
//!   df/dx ≈ (f(x + ε) - f(x - ε)) / (2ε)
//!
//! This should match the analytical gradient computed by backpropagation.

use micrograd_rs::tensor::Tensor;
use micrograd_rs::autograd::Value;
use micrograd_rs::nn::{Module, Linear, ReLU, Sigmoid, Softmax, Tanh};
use micrograd_rs::loss::{Loss, MSELoss, CrossEntropyLoss, BCELoss};

const EPSILON: f64 = 1e-5;
const TOLERANCE: f64 = 1e-4;

/// Numerically compute gradient using finite differences
fn numerical_gradient<F>(f: F, x: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    (f(x + EPSILON) - f(x - EPSILON)) / (2.0 * EPSILON)
}

/// Check if two values are approximately equal
fn approx_equal(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() < tol || (a - b).abs() / (a.abs() + b.abs() + 1e-10) < tol
}

// ============================================================================
// Value (Scalar Autograd) Tests
// ============================================================================

#[test]
fn test_value_add_gradient() {
    // f(a, b) = a + b
    // df/da = 1, df/db = 1
    let a = Value::new(3.0);
    let b = Value::new(5.0);
    let c = a.clone() + b.clone();
    
    c.backward();
    
    assert!(approx_equal(a.grad(), 1.0, TOLERANCE), "da should be 1");
    assert!(approx_equal(b.grad(), 1.0, TOLERANCE), "db should be 1");
}

#[test]
fn test_value_mul_gradient() {
    // f(a, b) = a * b
    // df/da = b, df/db = a
    let a = Value::new(3.0);
    let b = Value::new(5.0);
    let c = a.clone() * b.clone();
    
    c.backward();
    
    assert!(approx_equal(a.grad(), 5.0, TOLERANCE), "da should be b=5");
    assert!(approx_equal(b.grad(), 3.0, TOLERANCE), "db should be a=3");
}

#[test]
fn test_value_pow_gradient() {
    // f(x) = x^3
    // df/dx = 3x^2
    let x = Value::new(2.0);
    let y = x.clone().pow(3.0);
    
    y.backward();
    
    let expected = 3.0 * 2.0_f64.powi(2);
    assert!(approx_equal(x.grad(), expected, TOLERANCE), 
            "dx should be 3*x^2 = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_exp_gradient() {
    // f(x) = e^x
    // df/dx = e^x
    let x = Value::new(1.5);
    let y = x.clone().exp();
    
    y.backward();
    
    let expected = 1.5_f64.exp();
    assert!(approx_equal(x.grad(), expected, TOLERANCE),
            "dx should be e^x = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_log_gradient() {
    // f(x) = ln(x)
    // df/dx = 1/x
    let x = Value::new(2.0);
    let y = x.clone().log();
    
    y.backward();
    
    assert!(approx_equal(x.grad(), 0.5, TOLERANCE), "dx should be 1/x = 0.5");
}

#[test]
fn test_value_tanh_gradient() {
    // f(x) = tanh(x)
    // df/dx = 1 - tanh(x)^2
    let x = Value::new(0.5);
    let y = x.clone().tanh();
    
    y.backward();
    
    let tanh_val = 0.5_f64.tanh();
    let expected = 1.0 - tanh_val * tanh_val;
    assert!(approx_equal(x.grad(), expected, TOLERANCE),
            "dx should be 1-tanh^2 = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_relu_gradient() {
    // ReLU(x) = max(0, x)
    // d ReLU/dx = 1 if x > 0, else 0
    
    // Positive case
    let x1 = Value::new(2.0);
    let y1 = x1.clone().relu();
    y1.backward();
    assert!(approx_equal(x1.grad(), 1.0, TOLERANCE), "ReLU grad at x>0 should be 1");
    
    // Negative case
    let x2 = Value::new(-2.0);
    let y2 = x2.clone().relu();
    y2.backward();
    assert!(approx_equal(x2.grad(), 0.0, TOLERANCE), "ReLU grad at x<0 should be 0");
}

#[test]
fn test_value_sigmoid_gradient() {
    // sigmoid(x) = 1 / (1 + e^-x)
    // d sigmoid/dx = sigmoid(x) * (1 - sigmoid(x))
    let x = Value::new(0.5);
    let y = x.clone().sigmoid();
    
    y.backward();
    
    let sig = 1.0 / (1.0 + (-0.5_f64).exp());
    let expected = sig * (1.0 - sig);
    assert!(approx_equal(x.grad(), expected, TOLERANCE),
            "dx should be sigmoid*(1-sigmoid) = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_chain_rule() {
    // f(x) = (x * 2 + 1)^2
    // f(x) = (2x + 1)^2
    // df/dx = 2 * (2x + 1) * 2 = 4(2x + 1)
    let x = Value::new(3.0);
    let y = ((x.clone() * 2.0) + 1.0).pow(2.0);
    
    y.backward();
    
    let expected = 4.0 * (2.0 * 3.0 + 1.0);
    assert!(approx_equal(x.grad(), expected, TOLERANCE),
            "dx should be 4(2x+1) = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_multiple_uses() {
    // f(x) = x * x + x
    // df/dx = 2x + 1
    let x = Value::new(3.0);
    let y = x.clone() * x.clone() + x.clone();
    
    y.backward();
    
    let expected = 2.0 * 3.0 + 1.0;
    assert!(approx_equal(x.grad(), expected, TOLERANCE),
            "dx should be 2x+1 = {}, got {}", expected, x.grad());
}

#[test]
fn test_value_complex_expression() {
    // Neuron-like computation: tanh(w1*x1 + w2*x2 + b)
    let x1 = Value::new(2.0);
    let w1 = Value::new(-3.0);
    let x2 = Value::new(0.0);
    let w2 = Value::new(1.0);
    let b = Value::new(6.8813735870195432);
    
    let n = x1.clone() * w1.clone() + x2.clone() * w2.clone() + b.clone();
    let o = n.tanh();
    
    o.backward();
    
    // Verify with numerical gradient
    let numerical_w1 = numerical_gradient(|w| {
        let n = 2.0 * w + 0.0 * 1.0 + 6.8813735870195432;
        n.tanh()
    }, -3.0);
    
    assert!(approx_equal(w1.grad(), numerical_w1, 0.01),
            "w1 grad: analytical={}, numerical={}", w1.grad(), numerical_w1);
}

// ============================================================================
// Tensor Gradient Tests (via numerical checking)
// ============================================================================

#[test]
fn test_linear_layer_gradient() {
    let mut layer = Linear::with_seed(3, 2, 42);
    let input = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let target = Tensor::from_vec(vec![0.5, 0.5], vec![2]);
    
    // Forward pass
    layer.input_cache = Some(input.clone());
    let output = layer.forward(&input);
    
    // Compute MSE loss
    let loss_fn = MSELoss::new();
    let loss_value = loss_fn.forward(&output, &target);
    let grad_output = loss_fn.backward(&output, &target);
    
    // Backward pass
    layer.backward(&grad_output);
    
    // Numerical gradient check for weights
    let original_weight = layer.weight.data[0];
    
    // Compute f(w + eps)
    layer.weight.data[0] = original_weight + EPSILON;
    let output_plus = layer.forward(&input);
    let loss_plus = loss_fn.forward(&output_plus, &target);
    
    // Compute f(w - eps)
    layer.weight.data[0] = original_weight - EPSILON;
    let output_minus = layer.forward(&input);
    let loss_minus = loss_fn.forward(&output_minus, &target);
    
    // Restore
    layer.weight.data[0] = original_weight;
    
    let numerical_grad = (loss_plus - loss_minus) / (2.0 * EPSILON);
    let analytical_grad = layer.weight_grad.data[0];
    
    assert!(approx_equal(analytical_grad, numerical_grad, 0.01),
            "Weight gradient mismatch: analytical={}, numerical={}", 
            analytical_grad, numerical_grad);
}

#[test]
fn test_relu_gradient() {
    let mut relu = ReLU::new();
    let input = Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], vec![4]);
    
    relu.input_cache = Some(input.clone());
    let output = relu.forward(&input);
    
    let grad_output = Tensor::from_vec(vec![1.0, 1.0, 1.0, 1.0], vec![4]);
    let grad_input = relu.backward(&grad_output);
    
    // ReLU gradient: 0 for x <= 0, 1 for x > 0
    assert!(approx_equal(grad_input.data[0], 0.0, TOLERANCE), "grad at x=-1 should be 0");
    assert!(approx_equal(grad_input.data[1], 0.0, TOLERANCE), "grad at x=0 should be 0");
    assert!(approx_equal(grad_input.data[2], 1.0, TOLERANCE), "grad at x=1 should be 1");
    assert!(approx_equal(grad_input.data[3], 1.0, TOLERANCE), "grad at x=2 should be 1");
}

#[test]
fn test_sigmoid_gradient() {
    let mut sigmoid = Sigmoid::new();
    let input = Tensor::from_vec(vec![0.0, 1.0, -1.0], vec![3]);
    
    let output = sigmoid.forward(&input);
    sigmoid.output_cache = Some(output.clone());
    
    let grad_output = Tensor::ones(vec![3]);
    let grad_input = sigmoid.backward(&grad_output);
    
    // Sigmoid gradient: sigmoid(x) * (1 - sigmoid(x))
    for i in 0..3 {
        let s = output.data[i];
        let expected = s * (1.0 - s);
        assert!(approx_equal(grad_input.data[i], expected, TOLERANCE),
                "Sigmoid gradient at index {} wrong: got {}, expected {}", 
                i, grad_input.data[i], expected);
    }
}

#[test]
fn test_tanh_gradient() {
    let mut tanh = Tanh::new();
    let input = Tensor::from_vec(vec![0.0, 0.5, -0.5], vec![3]);
    
    let output = tanh.forward(&input);
    tanh.output_cache = Some(output.clone());
    
    let grad_output = Tensor::ones(vec![3]);
    let grad_input = tanh.backward(&grad_output);
    
    // Tanh gradient: 1 - tanh(x)^2
    for i in 0..3 {
        let t = output.data[i];
        let expected = 1.0 - t * t;
        assert!(approx_equal(grad_input.data[i], expected, TOLERANCE),
                "Tanh gradient at index {} wrong: got {}, expected {}",
                i, grad_input.data[i], expected);
    }
}

#[test]
fn test_softmax_gradient() {
    let mut softmax = Softmax::new();
    let input = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    
    let output = softmax.forward(&input);
    softmax.output_cache = Some(output.clone());
    
    // Test: gradient should sum to zero (since softmax sums to 1)
    let grad_output = Tensor::from_vec(vec![1.0, 0.0, 0.0], vec![3]);
    let grad_input = softmax.backward(&grad_output);
    
    let grad_sum: f64 = grad_input.data.iter().sum();
    assert!(approx_equal(grad_sum, 0.0, TOLERANCE),
            "Softmax gradients should sum to 0, got {}", grad_sum);
}

#[test]
fn test_mse_loss_gradient() {
    let loss_fn = MSELoss::new();
    let pred = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]);
    let target = Tensor::from_vec(vec![1.5, 2.0, 2.5], vec![3]);
    
    let grad = loss_fn.backward(&pred, &target);
    
    // MSE gradient: 2/n * (pred - target)
    let n = 3.0;
    for i in 0..3 {
        let expected = 2.0 / n * (pred.data[i] - target.data[i]);
        assert!(approx_equal(grad.data[i], expected, TOLERANCE),
                "MSE gradient at {} wrong: got {}, expected {}", 
                i, grad.data[i], expected);
    }
}

#[test]
fn test_cross_entropy_loss_gradient() {
    let loss_fn = CrossEntropyLoss::from_logits();
    let logits = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![1, 3]);
    let targets = Tensor::from_vec(vec![2.0], vec![1]); // Class 2
    
    let grad = loss_fn.backward(&logits, &targets);
    
    // Cross-entropy gradient with softmax: softmax - one_hot
    // The gradient should sum to 0
    let grad_sum: f64 = grad.data.iter().sum();
    assert!(approx_equal(grad_sum, 0.0, TOLERANCE),
            "Cross-entropy gradients should sum to 0, got {}", grad_sum);
    
    // Gradient at target class should be negative
    assert!(grad.data[2] < 0.0, "Gradient at target class should be negative");
}

#[test]
fn test_bce_loss_gradient() {
    let loss_fn = BCELoss::from_logits();
    let logits = Tensor::from_vec(vec![0.0, 2.0, -2.0], vec![3]);
    let targets = Tensor::from_vec(vec![1.0, 1.0, 0.0], vec![3]);
    
    let grad = loss_fn.backward(&logits, &targets);
    
    // BCE with logits gradient: sigmoid(logits) - targets
    for i in 0..3 {
        let sigmoid = 1.0 / (1.0 + (-logits.data[i]).exp());
        let expected = (sigmoid - targets.data[i]) / 3.0;
        assert!(approx_equal(grad.data[i], expected, TOLERANCE),
                "BCE gradient at {} wrong: got {}, expected {}",
                i, grad.data[i], expected);
    }
}

// ============================================================================
// Gradient Flow Tests (ensure gradients propagate correctly)
// ============================================================================

#[test]
fn test_gradient_accumulation() {
    // When a variable is used multiple times, gradients should accumulate
    let x = Value::new(2.0);
    let y = x.clone() + x.clone() + x.clone(); // y = 3x
    
    y.backward();
    
    assert!(approx_equal(x.grad(), 3.0, TOLERANCE),
            "Gradient should accumulate to 3, got {}", x.grad());
}

#[test]
fn test_zero_grad() {
    let x = Value::new(2.0);
    let y = x.clone() * x.clone();
    
    // First backward
    y.backward();
    let first_grad = x.grad();
    
    // Zero gradients
    y.zero_grad_recursive();
    
    assert!(approx_equal(x.grad(), 0.0, TOLERANCE),
            "Gradient should be zero after zero_grad");
    
    // Second backward
    y.backward();
    
    assert!(approx_equal(x.grad(), first_grad, TOLERANCE),
            "Gradient should be same after second backward");
}

#[test]
fn test_deep_network_gradient() {
    // Stack multiple operations to test gradient flow through many layers
    let x = Value::new(1.0);
    
    // Build: tanh(sigmoid(relu(x * 2 + 1) + 0.5))
    let a = x.clone() * 2.0 + 1.0;
    let b = a.relu();
    let c = b + 0.5;
    let d = c.sigmoid();
    let e = d.tanh();
    
    e.backward();
    
    // Verify gradient is non-zero and finite
    let grad = x.grad();
    assert!(grad.is_finite(), "Gradient should be finite");
    assert!(grad != 0.0, "Gradient should be non-zero for this input");
    
    // Numerical check
    let numerical = numerical_gradient(|v| {
        let a = v * 2.0 + 1.0;
        let b = a.max(0.0);
        let c = b + 0.5;
        let d = 1.0 / (1.0 + (-c).exp());
        d.tanh()
    }, 1.0);
    
    assert!(approx_equal(grad, numerical, 0.01),
            "Deep network gradient: analytical={}, numerical={}", grad, numerical);
}

// ============================================================================
// Edge Cases
// ============================================================================

#[test]
fn test_gradient_at_zero() {
    // Test gradient behavior at x=0
    let x = Value::new(0.0);
    let y = x.clone().pow(2.0); // dy/dx = 2x = 0 at x=0
    
    y.backward();
    
    assert!(approx_equal(x.grad(), 0.0, TOLERANCE),
            "Gradient of x^2 at x=0 should be 0");
}

#[test]
fn test_gradient_small_values() {
    // Test numerical stability with small values
    let x = Value::new(1e-10);
    let y = x.clone() * x.clone();
    
    y.backward();
    
    let expected = 2.0 * 1e-10;
    assert!(approx_equal(x.grad(), expected, 1e-15),
            "Gradient for small values: got {}, expected {}", x.grad(), expected);
}

#[test]
fn test_gradient_large_values() {
    // Test numerical stability with large values
    let x = Value::new(100.0);
    let y = x.clone().tanh(); // tanh(100) ≈ 1, gradient ≈ 0
    
    y.backward();
    
    // Gradient should be very small (1 - tanh(100)^2 ≈ 0)
    assert!(x.grad().abs() < 1e-10,
            "Gradient of tanh at large x should be ~0, got {}", x.grad());
}
