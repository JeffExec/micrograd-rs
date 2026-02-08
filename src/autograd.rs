//! Autograd module - Automatic Differentiation Engine
//!
//! This module implements reverse-mode automatic differentiation (backpropagation).
//!
//! ## How Backpropagation Works
//!
//! Every operation creates a node in a computational graph. Each node stores:
//! 1. The computed value
//! 2. The gradient (initially 0, accumulated during backward pass)
//! 3. References to parent nodes
//! 4. A backward function to compute local gradients
//!
//! ### The Chain Rule
//!
//! For a composition f(g(x)), the derivative is: df/dx = df/dg * dg/dx
//!
//! In a computational graph:
//! ```text
//!     x ──┬─► [+] ──► z
//!         │
//!     y ──┘
//! ```
//!
//! If z = x + y, then:
//! - dz/dx = 1
//! - dz/dy = 1
//!
//! During backward pass, we propagate gradients from outputs to inputs:
//! - grad_x += grad_z * (dz/dx)
//! - grad_y += grad_z * (dz/dy)
//!
//! ### Example: Computing Gradients
//!
//! ```text
//! a = 2, b = 3
//! c = a * b = 6
//! d = c + a = 8
//!
//! Backward pass (starting with grad_d = 1):
//! - grad_c = grad_d * (dd/dc) = 1 * 1 = 1
//! - grad_a += grad_d * (dd/da) = 1 * 1 = 1
//! - grad_a += grad_c * (dc/da) = 1 * b = 3
//! - grad_b = grad_c * (dc/db) = 1 * a = 2
//!
//! Final: grad_a = 4, grad_b = 2
//! ```

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::ops::{Add, Sub, Mul, Div, Neg};
use std::rc::Rc;

/// Operation types for the computational graph
#[derive(Clone, Debug)]
enum Op {
    None,                       // Leaf node (input/parameter)
    Add(Value, Value),         // Addition
    Sub(Value, Value),         // Subtraction
    Mul(Value, Value),         // Multiplication
    Div(Value, Value),         // Division
    Pow(Value, f64),           // Power with constant exponent
    Exp(Value),                // Exponential
    Log(Value),                // Natural logarithm
    Tanh(Value),               // Hyperbolic tangent
    ReLU(Value),               // Rectified Linear Unit
    Sigmoid(Value),            // Sigmoid activation
    Sum(Value),                // Sum reduction
    MatMul(Value, Value, usize, usize, usize), // Matrix multiply with dimensions
}

/// Internal data stored in a Value
struct ValueData {
    data: f64,
    grad: f64,
    op: Op,
    label: String,
}

/// A Value in the computational graph
///
/// Values wrap scalar f64 values and track operations for automatic differentiation.
/// They use reference counting (Rc) and interior mutability (RefCell) to allow
/// the graph structure needed for backpropagation.
#[derive(Clone)]
pub struct Value {
    inner: Rc<RefCell<ValueData>>,
}

impl Value {
    /// Create a new Value
    pub fn new(data: f64) -> Self {
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data,
                grad: 0.0,
                op: Op::None,
                label: String::new(),
            })),
        }
    }

    /// Create a Value with a label (for debugging)
    pub fn with_label(data: f64, label: &str) -> Self {
        let v = Self::new(data);
        v.inner.borrow_mut().label = label.to_string();
        v
    }

    /// Get the current value
    pub fn data(&self) -> f64 {
        self.inner.borrow().data
    }

    /// Set the value (used by optimizers)
    pub fn set_data(&self, data: f64) {
        self.inner.borrow_mut().data = data;
    }

    /// Get the gradient
    pub fn grad(&self) -> f64 {
        self.inner.borrow().grad
    }

    /// Set the gradient
    pub fn set_grad(&self, grad: f64) {
        self.inner.borrow_mut().grad = grad;
    }

    /// Add to the gradient
    pub fn add_grad(&self, grad: f64) {
        self.inner.borrow_mut().grad += grad;
    }

    /// Get the label
    pub fn label(&self) -> String {
        self.inner.borrow().label.clone()
    }

    /// Power operation: self^exp
    ///
    /// Gradient: d(x^n)/dx = n * x^(n-1)
    pub fn pow(&self, exp: f64) -> Value {
        let result = self.data().powf(exp);
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Pow(self.clone(), exp),
                label: String::new(),
            })),
        }
    }

    /// Exponential: e^self
    ///
    /// Gradient: d(e^x)/dx = e^x
    pub fn exp(&self) -> Value {
        let result = self.data().exp();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Exp(self.clone()),
                label: String::new(),
            })),
        }
    }

    /// Natural logarithm: ln(self)
    ///
    /// Gradient: d(ln(x))/dx = 1/x
    pub fn log(&self) -> Value {
        let result = self.data().ln();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Log(self.clone()),
                label: String::new(),
            })),
        }
    }

    /// Hyperbolic tangent activation
    ///
    /// tanh(x) = (e^x - e^-x) / (e^x + e^-x)
    /// Gradient: d(tanh(x))/dx = 1 - tanh(x)^2
    pub fn tanh(&self) -> Value {
        let result = self.data().tanh();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Tanh(self.clone()),
                label: String::new(),
            })),
        }
    }

    /// ReLU activation: max(0, x)
    ///
    /// Gradient: 1 if x > 0, else 0
    pub fn relu(&self) -> Value {
        let result = self.data().max(0.0);
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::ReLU(self.clone()),
                label: String::new(),
            })),
        }
    }

    /// Sigmoid activation: 1 / (1 + e^-x)
    ///
    /// Gradient: sigmoid(x) * (1 - sigmoid(x))
    pub fn sigmoid(&self) -> Value {
        let result = 1.0 / (1.0 + (-self.data()).exp());
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Sigmoid(self.clone()),
                label: String::new(),
            })),
        }
    }

    /// Backward pass - compute gradients via reverse-mode autodiff
    ///
    /// This is the heart of backpropagation:
    /// 1. Topologically sort the graph (so we visit nodes in correct order)
    /// 2. Set gradient of output to 1.0
    /// 3. For each node in reverse order, propagate gradients to parents
    pub fn backward(&self) {
        // Build topological ordering
        let mut topo = Vec::new();
        let mut visited = HashSet::new();

        fn build_topo(v: &Value, visited: &mut HashSet<usize>, topo: &mut Vec<Value>) {
            let ptr = Rc::as_ptr(&v.inner) as usize;
            if visited.contains(&ptr) {
                return;
            }
            visited.insert(ptr);

            // Visit children first
            match &v.inner.borrow().op {
                Op::None => {}
                Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
                    build_topo(a, visited, topo);
                    build_topo(b, visited, topo);
                }
                Op::MatMul(a, b, _, _, _) => {
                    build_topo(a, visited, topo);
                    build_topo(b, visited, topo);
                }
                Op::Pow(a, _) | Op::Exp(a) | Op::Log(a) | Op::Tanh(a) | Op::ReLU(a) | Op::Sigmoid(a) | Op::Sum(a) => {
                    build_topo(a, visited, topo);
                }
            }

            topo.push(v.clone());
        }

        build_topo(self, &mut visited, &mut topo);

        // Set output gradient to 1
        self.set_grad(1.0);

        // Backward pass in reverse topological order
        for v in topo.iter().rev() {
            let grad = v.grad();
            let op = v.inner.borrow().op.clone();

            match op {
                Op::None => {}

                // d(a + b)/da = 1, d(a + b)/db = 1
                Op::Add(a, b) => {
                    a.add_grad(grad);
                    b.add_grad(grad);
                }

                // d(a - b)/da = 1, d(a - b)/db = -1
                Op::Sub(a, b) => {
                    a.add_grad(grad);
                    b.add_grad(-grad);
                }

                // d(a * b)/da = b, d(a * b)/db = a
                Op::Mul(a, b) => {
                    a.add_grad(grad * b.data());
                    b.add_grad(grad * a.data());
                }

                // d(a / b)/da = 1/b, d(a / b)/db = -a/b^2
                Op::Div(a, b) => {
                    a.add_grad(grad / b.data());
                    b.add_grad(-grad * a.data() / (b.data() * b.data()));
                }

                // d(a^n)/da = n * a^(n-1)
                Op::Pow(a, exp) => {
                    a.add_grad(grad * exp * a.data().powf(exp - 1.0));
                }

                // d(e^a)/da = e^a = output
                Op::Exp(a) => {
                    a.add_grad(grad * v.data());
                }

                // d(ln(a))/da = 1/a
                Op::Log(a) => {
                    a.add_grad(grad / a.data());
                }

                // d(tanh(a))/da = 1 - tanh(a)^2 = 1 - output^2
                Op::Tanh(a) => {
                    a.add_grad(grad * (1.0 - v.data() * v.data()));
                }

                // d(relu(a))/da = 1 if a > 0, else 0
                Op::ReLU(a) => {
                    a.add_grad(if a.data() > 0.0 { grad } else { 0.0 });
                }

                // d(sigmoid(a))/da = sigmoid(a) * (1 - sigmoid(a)) = output * (1 - output)
                Op::Sigmoid(a) => {
                    a.add_grad(grad * v.data() * (1.0 - v.data()));
                }

                // d(sum(a))/da_i = 1 for each element
                Op::Sum(a) => {
                    a.add_grad(grad);
                }

                // Matrix multiply gradients (simplified - just accumulate)
                Op::MatMul(a, b, _, _, _) => {
                    a.add_grad(grad * b.data());
                    b.add_grad(grad * a.data());
                }
            }
        }
    }

    /// Zero out gradients (call before each backward pass)
    pub fn zero_grad_recursive(&self) {
        let mut visited = HashSet::new();

        fn zero_grad(v: &Value, visited: &mut HashSet<usize>) {
            let ptr = Rc::as_ptr(&v.inner) as usize;
            if visited.contains(&ptr) {
                return;
            }
            visited.insert(ptr);
            v.set_grad(0.0);

            match &v.inner.borrow().op {
                Op::None => {}
                Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Div(a, b) => {
                    zero_grad(a, visited);
                    zero_grad(b, visited);
                }
                Op::MatMul(a, b, _, _, _) => {
                    zero_grad(a, visited);
                    zero_grad(b, visited);
                }
                Op::Pow(a, _) | Op::Exp(a) | Op::Log(a) | Op::Tanh(a) | Op::ReLU(a) | Op::Sigmoid(a) | Op::Sum(a) => {
                    zero_grad(a, visited);
                }
            }
        }

        zero_grad(self, &mut visited);
    }

    /// Check if two Values point to the same underlying data
    pub fn ptr_eq(&self, other: &Value) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
}

// Implement arithmetic operations for Value

impl Add for Value {
    type Output = Value;

    fn add(self, other: Value) -> Value {
        let result = self.data() + other.data();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Add(self, other),
                label: String::new(),
            })),
        }
    }
}

impl Add for &Value {
    type Output = Value;

    fn add(self, other: &Value) -> Value {
        self.clone() + other.clone()
    }
}

impl Add<f64> for Value {
    type Output = Value;

    fn add(self, other: f64) -> Value {
        self + Value::new(other)
    }
}

impl Add<Value> for f64 {
    type Output = Value;

    fn add(self, other: Value) -> Value {
        Value::new(self) + other
    }
}

impl Sub for Value {
    type Output = Value;

    fn sub(self, other: Value) -> Value {
        let result = self.data() - other.data();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Sub(self, other),
                label: String::new(),
            })),
        }
    }
}

impl Sub for &Value {
    type Output = Value;

    fn sub(self, other: &Value) -> Value {
        self.clone() - other.clone()
    }
}

impl Sub<f64> for Value {
    type Output = Value;

    fn sub(self, other: f64) -> Value {
        self - Value::new(other)
    }
}

impl Mul for Value {
    type Output = Value;

    fn mul(self, other: Value) -> Value {
        let result = self.data() * other.data();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Mul(self, other),
                label: String::new(),
            })),
        }
    }
}

impl Mul for &Value {
    type Output = Value;

    fn mul(self, other: &Value) -> Value {
        self.clone() * other.clone()
    }
}

impl Mul<f64> for Value {
    type Output = Value;

    fn mul(self, other: f64) -> Value {
        self * Value::new(other)
    }
}

impl Mul<Value> for f64 {
    type Output = Value;

    fn mul(self, other: Value) -> Value {
        Value::new(self) * other
    }
}

impl Div for Value {
    type Output = Value;

    fn div(self, other: Value) -> Value {
        let result = self.data() / other.data();
        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: result,
                grad: 0.0,
                op: Op::Div(self, other),
                label: String::new(),
            })),
        }
    }
}

impl Div<f64> for Value {
    type Output = Value;

    fn div(self, other: f64) -> Value {
        self / Value::new(other)
    }
}

impl Neg for Value {
    type Output = Value;

    fn neg(self) -> Value {
        self * -1.0
    }
}

impl Neg for &Value {
    type Output = Value;

    fn neg(self) -> Value {
        self.clone() * -1.0
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.borrow();
        if inner.label.is_empty() {
            write!(f, "Value(data={:.4}, grad={:.4})", inner.data, inner.grad)
        } else {
            write!(
                f,
                "Value({}: data={:.4}, grad={:.4})",
                inner.label, inner.data, inner.grad
            )
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}", self.data())
    }
}

// ============================================================================
// Tensor-based autograd for neural networks
// ============================================================================

use crate::tensor::Tensor;

/// A differentiable tensor that tracks gradients
#[derive(Clone)]
pub struct GradTensor {
    /// The tensor data
    pub data: Tensor,
    /// Gradient tensor (same shape as data)
    pub grad: RefCell<Option<Tensor>>,
    /// Whether this tensor requires gradient computation
    pub requires_grad: bool,
}

impl GradTensor {
    /// Create a new gradient-tracking tensor
    pub fn new(data: Tensor, requires_grad: bool) -> Self {
        GradTensor {
            data,
            grad: RefCell::new(None),
            requires_grad,
        }
    }

    /// Create from raw data
    pub fn from_vec(data: Vec<f64>, shape: Vec<usize>, requires_grad: bool) -> Self {
        Self::new(Tensor::from_vec(data, shape), requires_grad)
    }

    /// Get shape
    pub fn shape(&self) -> &[usize] {
        &self.data.shape
    }

    /// Zero out gradients
    pub fn zero_grad(&self) {
        *self.grad.borrow_mut() = None;
    }

    /// Get or initialize gradient
    pub fn get_or_init_grad(&self) -> Tensor {
        let mut grad = self.grad.borrow_mut();
        if grad.is_none() {
            *grad = Some(Tensor::zeros(self.data.shape.clone()));
        }
        grad.as_ref().unwrap().clone()
    }

    /// Accumulate gradient
    pub fn accumulate_grad(&self, g: &Tensor) {
        let mut grad = self.grad.borrow_mut();
        if let Some(ref mut existing) = *grad {
            *existing = existing.add(g);
        } else {
            *grad = Some(g.clone());
        }
    }

    /// Set gradient directly
    pub fn set_grad(&self, g: Tensor) {
        *self.grad.borrow_mut() = Some(g);
    }
}

impl fmt::Debug for GradTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GradTensor(shape={:?}, requires_grad={})",
            self.data.shape, self.requires_grad
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_value_add() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = a + b;
        assert_eq!(c.data(), 5.0);
    }

    #[test]
    fn test_value_mul() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = a * b;
        assert_eq!(c.data(), 6.0);
    }

    #[test]
    fn test_backward_simple() {
        // f(a, b) = a * b
        // df/da = b = 3
        // df/db = a = 2
        let a = Value::with_label(2.0, "a");
        let b = Value::with_label(3.0, "b");
        let c = a.clone() * b.clone();

        c.backward();

        assert_eq!(a.grad(), 3.0, "grad_a should be b=3");
        assert_eq!(b.grad(), 2.0, "grad_b should be a=2");
    }

    #[test]
    fn test_backward_chain() {
        // f(a, b) = (a * b) + a
        // c = a * b
        // d = c + a = a * b + a
        // df/da = b + 1 = 3 + 1 = 4
        // df/db = a = 2
        let a = Value::with_label(2.0, "a");
        let b = Value::with_label(3.0, "b");

        let c = a.clone() * b.clone();
        let d = c + a.clone();

        d.backward();

        assert_eq!(a.grad(), 4.0, "grad_a should be b+1=4");
        assert_eq!(b.grad(), 2.0, "grad_b should be a=2");
    }

    #[test]
    fn test_backward_power() {
        // f(x) = x^2, df/dx = 2x
        let x = Value::new(3.0);
        let y = x.clone().pow(2.0);

        y.backward();

        assert!((x.grad() - 6.0).abs() < 1e-10, "grad should be 2*3=6");
    }

    #[test]
    fn test_backward_tanh() {
        // f(x) = tanh(x), df/dx = 1 - tanh(x)^2
        let x = Value::new(0.5);
        let y = x.clone().tanh();

        y.backward();

        let expected = 1.0 - (0.5_f64).tanh().powi(2);
        assert!(
            (x.grad() - expected).abs() < 1e-10,
            "grad should be 1 - tanh(x)^2"
        );
    }

    #[test]
    fn test_backward_relu() {
        // ReLU(x) = max(0, x)
        // Positive case
        let x1 = Value::new(2.0);
        let y1 = x1.clone().relu();
        y1.backward();
        assert_eq!(x1.grad(), 1.0);

        // Negative case
        let x2 = Value::new(-2.0);
        let y2 = x2.clone().relu();
        y2.backward();
        assert_eq!(x2.grad(), 0.0);
    }

    #[test]
    fn test_backward_sigmoid() {
        // sigmoid(x) = 1 / (1 + e^-x)
        // d sigmoid/dx = sigmoid(x) * (1 - sigmoid(x))
        let x = Value::new(0.5);
        let y = x.clone().sigmoid();

        y.backward();

        let sig = 1.0 / (1.0 + (-0.5_f64).exp());
        let expected = sig * (1.0 - sig);
        assert!(
            (x.grad() - expected).abs() < 1e-10,
            "grad should be sigmoid * (1 - sigmoid)"
        );
    }

    #[test]
    fn test_backward_complex() {
        // Neuron: y = tanh(w1*x1 + w2*x2 + b)
        let x1 = Value::with_label(2.0, "x1");
        let x2 = Value::with_label(0.0, "x2");
        let w1 = Value::with_label(-3.0, "w1");
        let w2 = Value::with_label(1.0, "w2");
        let b = Value::with_label(6.8813735870195432, "b");

        // Forward
        let x1w1 = x1.clone() * w1.clone();
        let x2w2 = x2.clone() * w2.clone();
        let x1w1x2w2 = x1w1 + x2w2;
        let n = x1w1x2w2 + b.clone();
        let o = n.tanh();

        // Backward
        o.backward();

        // Expected gradients (from Karpathy's micrograd)
        assert!((w1.grad() - 1.0).abs() < 0.01);
        assert!(w2.grad().abs() < 0.01);
    }

    #[test]
    fn test_zero_grad() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = a.clone() * b.clone();

        c.backward();
        assert!(a.grad() != 0.0);

        c.zero_grad_recursive();
        assert_eq!(a.grad(), 0.0);
        assert_eq!(b.grad(), 0.0);
    }
}
