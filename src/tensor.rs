//! Tensor module - N-dimensional array implementation
//!
//! This module provides a basic tensor (multi-dimensional array) implementation
//! without any external dependencies. All operations are implemented from scratch.

use std::fmt;
use std::ops::{Add, Sub, Mul, Neg, Index, IndexMut};

/// N-dimensional tensor stored in row-major (C-contiguous) order
#[derive(Clone)]
pub struct Tensor {
    /// Flattened data storage
    pub data: Vec<f64>,
    /// Shape of the tensor (e.g., [2, 3] for a 2x3 matrix)
    pub shape: Vec<usize>,
    /// Strides for each dimension (bytes to skip)
    pub strides: Vec<usize>,
}

impl Tensor {
    /// Create a new tensor with given data and shape
    ///
    /// # Arguments
    /// * `data` - Flattened data in row-major order
    /// * `shape` - Dimensions of the tensor
    ///
    /// # Panics
    /// Panics if data length doesn't match shape
    pub fn from_vec(data: Vec<f64>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected_len,
            "Data length {} doesn't match shape {:?} (expected {})",
            data.len(),
            shape,
            expected_len
        );

        let strides = Self::compute_strides(&shape);
        Tensor { data, shape, strides }
    }

    /// Create a tensor filled with zeros
    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self::from_vec(vec![0.0; size], shape)
    }

    /// Create a tensor filled with ones
    pub fn ones(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self::from_vec(vec![1.0; size], shape)
    }

    /// Create a tensor filled with a constant value
    pub fn full(shape: Vec<usize>, value: f64) -> Self {
        let size: usize = shape.iter().product();
        Self::from_vec(vec![value; size], shape)
    }

    /// Create a tensor with random values in [0, 1)
    /// Uses a simple LCG (Linear Congruential Generator)
    pub fn rand(shape: Vec<usize>, seed: u64) -> Self {
        let size: usize = shape.iter().product();
        let mut data = Vec::with_capacity(size);
        let mut state = seed;

        for _ in 0..size {
            // LCG parameters (same as glibc)
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            // Convert to [0, 1)
            let val = ((state >> 16) & 0x7fff) as f64 / 32768.0;
            data.push(val);
        }

        Self::from_vec(data, shape)
    }

    /// Create a tensor with random values from standard normal distribution
    /// Uses Box-Muller transform
    pub fn randn(shape: Vec<usize>, seed: u64) -> Self {
        let size: usize = shape.iter().product();
        let mut data = Vec::with_capacity(size);
        let mut state = seed;

        // Helper to generate uniform [0, 1)
        let mut next_uniform = || {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            ((state >> 16) & 0x7fff) as f64 / 32768.0
        };

        // Box-Muller transform generates pairs
        let mut i = 0;
        while i < size {
            let u1 = next_uniform().max(1e-10); // Avoid log(0)
            let u2 = next_uniform();

            let mag = (-2.0 * u1.ln()).sqrt();
            let z0 = mag * (2.0 * std::f64::consts::PI * u2).cos();
            let z1 = mag * (2.0 * std::f64::consts::PI * u2).sin();

            data.push(z0);
            i += 1;
            if i < size {
                data.push(z1);
                i += 1;
            }
        }

        Self::from_vec(data, shape)
    }

    /// Create identity matrix
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::from_vec(data, vec![n, n])
    }

    /// Compute strides for row-major order
    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    /// Get the total number of elements
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Get the number of dimensions
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Convert multi-dimensional index to flat index
    pub fn flat_index(&self, indices: &[usize]) -> usize {
        assert_eq!(indices.len(), self.shape.len(), "Index dimension mismatch");
        indices
            .iter()
            .zip(&self.strides)
            .map(|(i, s)| i * s)
            .sum()
    }

    /// Get element at multi-dimensional index
    pub fn get(&self, indices: &[usize]) -> f64 {
        self.data[self.flat_index(indices)]
    }

    /// Set element at multi-dimensional index
    pub fn set(&mut self, indices: &[usize], value: f64) {
        let idx = self.flat_index(indices);
        self.data[idx] = value;
    }

    /// Reshape tensor (must have same number of elements)
    pub fn reshape(&self, new_shape: Vec<usize>) -> Self {
        let new_size: usize = new_shape.iter().product();
        assert_eq!(
            self.numel(),
            new_size,
            "Cannot reshape tensor of size {} to shape {:?}",
            self.numel(),
            new_shape
        );
        Self::from_vec(self.data.clone(), new_shape)
    }

    /// Flatten to 1D tensor
    pub fn flatten(&self) -> Self {
        Self::from_vec(self.data.clone(), vec![self.numel()])
    }

    /// Transpose 2D tensor
    pub fn transpose(&self) -> Self {
        assert_eq!(self.ndim(), 2, "Transpose only supports 2D tensors");
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut data = vec![0.0; rows * cols];

        for i in 0..rows {
            for j in 0..cols {
                data[j * rows + i] = self.data[i * cols + j];
            }
        }

        Self::from_vec(data, vec![cols, rows])
    }

    /// Matrix multiplication for 2D tensors
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2, "matmul requires 2D tensors");
        assert_eq!(other.ndim(), 2, "matmul requires 2D tensors");
        assert_eq!(
            self.shape[1], other.shape[0],
            "Incompatible shapes for matmul: {:?} and {:?}",
            self.shape, other.shape
        );

        let (m, k) = (self.shape[0], self.shape[1]);
        let n = other.shape[1];
        let mut result = vec![0.0; m * n];

        // Standard matrix multiplication: C[i,j] = sum_k A[i,k] * B[k,j]
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for kk in 0..k {
                    sum += self.data[i * k + kk] * other.data[kk * n + j];
                }
                result[i * n + j] = sum;
            }
        }

        Tensor::from_vec(result, vec![m, n])
    }

    /// Batch matrix multiplication: [batch, m, k] @ [batch, k, n] -> [batch, m, n]
    /// Also supports broadcasting: [batch, m, k] @ [k, n] -> [batch, m, n]
    pub fn bmm(&self, other: &Tensor) -> Tensor {
        if self.ndim() == 2 && other.ndim() == 2 {
            return self.matmul(other);
        }

        assert!(self.ndim() >= 2, "bmm requires at least 2D tensors");
        assert!(other.ndim() >= 2, "bmm requires at least 2D tensors");

        let (m, k1) = (self.shape[self.ndim() - 2], self.shape[self.ndim() - 1]);
        let (k2, n) = if other.ndim() == 2 {
            (other.shape[0], other.shape[1])
        } else {
            (other.shape[other.ndim() - 2], other.shape[other.ndim() - 1])
        };

        assert_eq!(k1, k2, "Incompatible inner dimensions for bmm");

        let batch_size: usize = self.shape[..self.ndim() - 2].iter().product();
        let mut result = vec![0.0; batch_size * m * n];

        for b in 0..batch_size {
            let a_offset = b * m * k1;
            let b_offset = if other.ndim() == 2 { 0 } else { b * k2 * n };
            let c_offset = b * m * n;

            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for kk in 0..k1 {
                        sum += self.data[a_offset + i * k1 + kk]
                            * other.data[b_offset + kk * n + j];
                    }
                    result[c_offset + i * n + j] = sum;
                }
            }
        }

        let mut shape = self.shape[..self.ndim() - 2].to_vec();
        shape.push(m);
        shape.push(n);
        Tensor::from_vec(result, shape)
    }

    /// Element-wise addition (with broadcasting)
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary_op(other, |a, b| a + b)
    }

    /// Element-wise subtraction (with broadcasting)
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary_op(other, |a, b| a - b)
    }

    /// Element-wise multiplication (with broadcasting)
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary_op(other, |a, b| a * b)
    }

    /// Element-wise division (with broadcasting)
    pub fn div(&self, other: &Tensor) -> Tensor {
        self.binary_op(other, |a, b| a / b)
    }

    /// Scalar addition
    pub fn add_scalar(&self, scalar: f64) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x + scalar).collect(),
            self.shape.clone(),
        )
    }

    /// Scalar multiplication
    pub fn mul_scalar(&self, scalar: f64) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x * scalar).collect(),
            self.shape.clone(),
        )
    }

    /// Scalar division
    pub fn div_scalar(&self, scalar: f64) -> Tensor {
        self.mul_scalar(1.0 / scalar)
    }

    /// Element-wise power
    pub fn pow(&self, exp: f64) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.powf(exp)).collect(),
            self.shape.clone(),
        )
    }

    /// Element-wise square root
    pub fn sqrt(&self) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.sqrt()).collect(),
            self.shape.clone(),
        )
    }

    /// Element-wise exponential
    pub fn exp(&self) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.exp()).collect(),
            self.shape.clone(),
        )
    }

    /// Element-wise natural logarithm
    pub fn log(&self) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.ln()).collect(),
            self.shape.clone(),
        )
    }

    /// Element-wise absolute value
    pub fn abs(&self) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.abs()).collect(),
            self.shape.clone(),
        )
    }

    /// Sum all elements
    pub fn sum(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Mean of all elements
    pub fn mean(&self) -> f64 {
        self.sum() / self.numel() as f64
    }

    /// Maximum element
    pub fn max(&self) -> f64 {
        self.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Minimum element
    pub fn min(&self) -> f64 {
        self.data.iter().cloned().fold(f64::INFINITY, f64::min)
    }

    /// Index of maximum element
    pub fn argmax(&self) -> usize {
        self.data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Sum along an axis
    pub fn sum_axis(&self, axis: usize) -> Tensor {
        assert!(axis < self.ndim(), "Axis out of bounds");

        let mut new_shape: Vec<usize> = self.shape.clone();
        new_shape.remove(axis);
        if new_shape.is_empty() {
            new_shape.push(1);
        }

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];

        // Iterate through all indices
        let axis_size = self.shape[axis];
        let outer_size: usize = self.shape[..axis].iter().product();
        let inner_size: usize = self.shape[axis + 1..].iter().product();

        for outer in 0..outer_size.max(1) {
            for inner in 0..inner_size.max(1) {
                let mut sum = 0.0;
                for ax in 0..axis_size {
                    let idx = outer * axis_size * inner_size + ax * inner_size + inner;
                    sum += self.data[idx];
                }
                let out_idx = outer * inner_size + inner;
                result[out_idx] = sum;
            }
        }

        Tensor::from_vec(result, new_shape)
    }

    /// Mean along an axis
    pub fn mean_axis(&self, axis: usize) -> Tensor {
        let sum = self.sum_axis(axis);
        let n = self.shape[axis] as f64;
        sum.mul_scalar(1.0 / n)
    }

    /// Clamp values to a range
    pub fn clamp(&self, min: f64, max: f64) -> Tensor {
        Tensor::from_vec(
            self.data.iter().map(|x| x.clamp(min, max)).collect(),
            self.shape.clone(),
        )
    }

    /// Apply function element-wise
    pub fn map<F>(&self, f: F) -> Tensor
    where
        F: Fn(f64) -> f64,
    {
        Tensor::from_vec(
            self.data.iter().map(|x| f(*x)).collect(),
            self.shape.clone(),
        )
    }

    /// Binary operation with broadcasting support
    fn binary_op<F>(&self, other: &Tensor, op: F) -> Tensor
    where
        F: Fn(f64, f64) -> f64,
    {
        // Simple case: same shape
        if self.shape == other.shape {
            let data: Vec<f64> = self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| op(*a, *b))
                .collect();
            return Tensor::from_vec(data, self.shape.clone());
        }

        // Broadcasting: compute output shape
        let out_shape = Self::broadcast_shape(&self.shape, &other.shape);
        let out_size: usize = out_shape.iter().product();
        let mut result = vec![0.0; out_size];

        let out_strides = Self::compute_strides(&out_shape);

        for i in 0..out_size {
            // Convert flat index to multi-dimensional
            let mut indices = vec![0; out_shape.len()];
            let mut remaining = i;
            for (idx, &stride) in out_strides.iter().enumerate() {
                indices[idx] = remaining / stride;
                remaining %= stride;
            }

            // Map to original tensor indices (with broadcasting)
            let a_idx = self.broadcast_index(&indices, &out_shape);
            let b_idx = other.broadcast_index(&indices, &out_shape);

            result[i] = op(self.data[a_idx], other.data[b_idx]);
        }

        Tensor::from_vec(result, out_shape)
    }

    /// Compute broadcast shape
    fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
        let max_len = a.len().max(b.len());
        let mut result = vec![0; max_len];

        for i in 0..max_len {
            let a_dim = if i < max_len - a.len() {
                1
            } else {
                a[i - (max_len - a.len())]
            };
            let b_dim = if i < max_len - b.len() {
                1
            } else {
                b[i - (max_len - b.len())]
            };

            if a_dim == b_dim {
                result[i] = a_dim;
            } else if a_dim == 1 {
                result[i] = b_dim;
            } else if b_dim == 1 {
                result[i] = a_dim;
            } else {
                panic!(
                    "Cannot broadcast shapes {:?} and {:?} at dimension {}",
                    a, b, i
                );
            }
        }

        result
    }

    /// Get flat index with broadcasting
    fn broadcast_index(&self, indices: &[usize], out_shape: &[usize]) -> usize {
        let offset = out_shape.len() - self.shape.len();
        let mut idx = 0;

        for (i, &dim) in self.shape.iter().enumerate() {
            let out_idx = indices[i + offset];
            let local_idx = if dim == 1 { 0 } else { out_idx };
            idx += local_idx * self.strides[i];
        }

        idx
    }

    /// Get a row from 2D tensor
    pub fn row(&self, i: usize) -> Tensor {
        assert_eq!(self.ndim(), 2, "row() requires 2D tensor");
        assert!(i < self.shape[0], "Row index out of bounds");

        let cols = self.shape[1];
        let start = i * cols;
        let data = self.data[start..start + cols].to_vec();
        Tensor::from_vec(data, vec![cols])
    }

    /// Stack tensors along a new axis
    pub fn stack(tensors: &[Tensor], axis: usize) -> Tensor {
        assert!(!tensors.is_empty(), "Cannot stack empty list");

        let shape = &tensors[0].shape;
        for t in tensors.iter().skip(1) {
            assert_eq!(&t.shape, shape, "All tensors must have same shape for stack");
        }

        let mut new_shape = shape.clone();
        new_shape.insert(axis, tensors.len());

        let mut data = Vec::new();
        // For axis=0, just concatenate
        if axis == 0 {
            for t in tensors {
                data.extend(&t.data);
            }
        } else {
            // More complex stacking - not needed for basic use cases
            unimplemented!("Stack with axis != 0 not yet implemented");
        }

        Tensor::from_vec(data, new_shape)
    }

    /// Concatenate tensors along existing axis
    pub fn cat(tensors: &[Tensor], axis: usize) -> Tensor {
        assert!(!tensors.is_empty(), "Cannot concatenate empty list");

        let first = &tensors[0];
        let ndim = first.ndim();
        assert!(axis < ndim, "Axis out of bounds");

        // Check shapes match except on cat axis
        for t in tensors.iter().skip(1) {
            assert_eq!(t.ndim(), ndim, "All tensors must have same ndim");
            for (i, (&d1, &d2)) in first.shape.iter().zip(&t.shape).enumerate() {
                if i != axis {
                    assert_eq!(d1, d2, "Shapes must match except on cat axis");
                }
            }
        }

        // Compute new shape
        let mut new_shape = first.shape.clone();
        new_shape[axis] = tensors.iter().map(|t| t.shape[axis]).sum();

        // For 1D or axis=0 case
        if ndim == 1 || axis == 0 {
            let mut data = Vec::new();
            for t in tensors {
                data.extend(&t.data);
            }
            return Tensor::from_vec(data, new_shape);
        }

        // General case - copy chunks
        let out_size: usize = new_shape.iter().product();
        let mut data = vec![0.0; out_size];
        let out_strides = Self::compute_strides(&new_shape);

        let mut offset_in_axis = 0;
        for t in tensors {
            let t_axis_size = t.shape[axis];

            // Copy this tensor's data
            for flat_idx in 0..t.numel() {
                // Convert flat index to multi-dim for source tensor
                let mut src_indices = vec![0; ndim];
                let mut remaining = flat_idx;
                for (i, &stride) in t.strides.iter().enumerate() {
                    src_indices[i] = remaining / stride;
                    remaining %= stride;
                }

                // Compute destination index
                let mut dst_indices = src_indices.clone();
                dst_indices[axis] += offset_in_axis;

                let dst_flat: usize = dst_indices
                    .iter()
                    .zip(&out_strides)
                    .map(|(i, s)| i * s)
                    .sum();

                data[dst_flat] = t.data[flat_idx];
            }

            offset_in_axis += t_axis_size;
        }

        Tensor::from_vec(data, new_shape)
    }
}

// Operator overloads
impl Add<&Tensor> for &Tensor {
    type Output = Tensor;

    fn add(self, other: &Tensor) -> Tensor {
        self.add(other)
    }
}

impl Sub<&Tensor> for &Tensor {
    type Output = Tensor;

    fn sub(self, other: &Tensor) -> Tensor {
        Tensor::sub(self, other)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Tensor;

    fn mul(self, other: &Tensor) -> Tensor {
        Tensor::mul(self, other)
    }
}

impl Mul<f64> for &Tensor {
    type Output = Tensor;

    fn mul(self, scalar: f64) -> Tensor {
        self.mul_scalar(scalar)
    }
}

impl Neg for &Tensor {
    type Output = Tensor;

    fn neg(self) -> Tensor {
        self.mul_scalar(-1.0)
    }
}

impl Index<usize> for Tensor {
    type Output = f64;

    fn index(&self, index: usize) -> &f64 {
        &self.data[index]
    }
}

impl IndexMut<usize> for Tensor {
    fn index_mut(&mut self, index: usize) -> &mut f64 {
        &mut self.data[index]
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, data={:?})", self.shape, self.data)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.ndim() {
            1 => {
                write!(f, "[")?;
                for (i, v) in self.data.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{:.4}", v)?;
                }
                write!(f, "]")
            }
            2 => {
                writeln!(f, "[")?;
                for i in 0..self.shape[0] {
                    write!(f, "  [")?;
                    for j in 0..self.shape[1] {
                        if j > 0 {
                            write!(f, ", ")?;
                        }
                        write!(f, "{:.4}", self.data[i * self.shape[1] + j])?;
                    }
                    writeln!(f, "]")?;
                }
                write!(f, "]")
            }
            _ => write!(f, "Tensor(shape={:?})", self.shape),
        }
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
            && self
                .data
                .iter()
                .zip(&other.data)
                .all(|(a, b)| (a - b).abs() < 1e-10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_creation() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        assert_eq!(t.shape, vec![2, 2]);
        assert_eq!(t.numel(), 4);
    }

    #[test]
    fn test_zeros_ones() {
        let z = Tensor::zeros(vec![2, 3]);
        assert!(z.data.iter().all(|&x| x == 0.0));

        let o = Tensor::ones(vec![2, 3]);
        assert!(o.data.iter().all(|&x| x == 1.0));
    }

    #[test]
    fn test_indexing() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.get(&[0, 0]), 1.0);
        assert_eq!(t.get(&[0, 2]), 3.0);
        assert_eq!(t.get(&[1, 1]), 5.0);
    }

    #[test]
    fn test_transpose() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let t_t = t.transpose();
        assert_eq!(t_t.shape, vec![3, 2]);
        assert_eq!(t_t.get(&[0, 0]), 1.0);
        assert_eq!(t_t.get(&[0, 1]), 4.0);
        assert_eq!(t_t.get(&[2, 0]), 3.0);
    }

    #[test]
    fn test_matmul() {
        // 2x3 @ 3x2 = 2x2
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]);
        let c = a.matmul(&b);

        assert_eq!(c.shape, vec![2, 2]);
        // c[0,0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
        assert_eq!(c.get(&[0, 0]), 58.0);
        // c[0,1] = 1*8 + 2*10 + 3*12 = 8 + 20 + 36 = 64
        assert_eq!(c.get(&[0, 1]), 64.0);
    }

    #[test]
    fn test_broadcast_add() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = Tensor::from_vec(vec![10.0, 20.0], vec![2]);
        let c = a.add(&b);

        assert_eq!(c.shape, vec![2, 2]);
        assert_eq!(c.get(&[0, 0]), 11.0);
        assert_eq!(c.get(&[0, 1]), 22.0);
    }

    #[test]
    fn test_sum_axis() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);

        let sum0 = t.sum_axis(0);
        assert_eq!(sum0.shape, vec![3]);
        assert_eq!(sum0.data, vec![5.0, 7.0, 9.0]);

        let sum1 = t.sum_axis(1);
        assert_eq!(sum1.shape, vec![2]);
        assert_eq!(sum1.data, vec![6.0, 15.0]);
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let r = t.reshape(vec![3, 2]);
        assert_eq!(r.shape, vec![3, 2]);
        assert_eq!(r.data, t.data);
    }
}
