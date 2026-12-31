use crate::shape::{compute_strides, linear_to_indices, numel, validate_axis};
use crate::Tensor;
use zenuro_core::{Error, Result};

/// Concatenates a sequence of tensors along an existing `axis`.
///
/// All tensors must have the same rank and matching shapes along all axes except `axis`.
pub fn cat(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(Error::EmptyTensor);
    }

    let first = tensors[0];
    let ndim = first.ndim();
    validate_axis(axis, ndim)?;

    for &t in tensors.iter().skip(1) {
        first.check_device_compat(t)?;
        if t.ndim() != ndim {
            return Err(Error::ShapeMismatch {
                expected: first.shape.clone(),
                got: t.shape.clone(),
            });
        }
        for d in 0..ndim {
            if d != axis && t.shape[d] != first.shape[d] {
                return Err(Error::ShapeMismatch {
                    expected: first.shape.clone(),
                    got: t.shape.clone(),
                });
            }
        }
    }

    let total_axis_len: usize = tensors.iter().map(|t| t.shape[axis]).sum();
    let mut out_shape = first.shape.clone();
    out_shape[axis] = total_axis_len;

    let total_numel = numel(&out_shape);
    let mut out_data = vec![0.0; total_numel];

    let mut axis_offset = 0;
    for &t in tensors {
        let t_len = t.shape[axis];
        let t_slice = t.as_slice();
        for (linear, &src_val) in t_slice.iter().enumerate() {
            let mut coords = linear_to_indices(linear, &t.shape);
            coords[axis] += axis_offset;
            let dest_linear =
                crate::shape::indices_to_linear(&coords, &compute_strides(&out_shape));
            out_data[dest_linear] = src_val;
        }
        axis_offset += t_len;
    }

    Tensor::from_vec(out_data, &out_shape)?.on(first.device)
}

/// Concatenates a sequence of tensors along a new dimension `axis`.
///
/// All tensors must have the exact same shape and device.
pub fn stack(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
    if tensors.is_empty() {
        return Err(Error::EmptyTensor);
    }

    let first = tensors[0];
    let ndim = first.ndim();
    if axis > ndim {
        return Err(Error::InvalidAxis {
            axis,
            ndim: ndim + 1,
        });
    }

    for &t in tensors.iter().skip(1) {
        first.check_device_compat(t)?;
        if t.shape != first.shape {
            return Err(Error::ShapeMismatch {
                expected: first.shape.clone(),
                got: t.shape.clone(),
            });
        }
    }

    let unsqueezed: Result<Vec<Tensor>> = tensors.iter().map(|&t| t.unsqueeze(axis)).collect();
    let unsqueezed = unsqueezed?;
    let refs: Vec<&Tensor> = unsqueezed.iter().collect();
    cat(&refs, axis)
}

impl Tensor {
    pub fn cat(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
        cat(tensors, axis)
    }

    pub fn stack(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
        stack(tensors, axis)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cat_along_rows_and_cols() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let b = Tensor::from_vec(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();

        let c0 = cat(&[&a, &b], 0).unwrap();
        assert_eq!(c0.shape(), &[4, 2]);
        assert_eq!(c0.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let c1 = cat(&[&a, &b], 1).unwrap();
        assert_eq!(c1.shape(), &[2, 4]);
        assert_eq!(c1.as_slice(), &[1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);
    }

    #[test]
    fn stack_creates_new_dimension() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let b = Tensor::from_vec(vec![4.0, 5.0, 6.0], &[3]).unwrap();

        let s0 = stack(&[&a, &b], 0).unwrap();
        assert_eq!(s0.shape(), &[2, 3]);
        assert_eq!(s0.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let s1 = stack(&[&a, &b], 1).unwrap();
        assert_eq!(s1.shape(), &[3, 2]);
        assert_eq!(s1.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn cat_mismatch_returns_error() {
        let a = Tensor::ones(&[2, 3]);
        let b = Tensor::ones(&[3, 4]);
        assert!(cat(&[&a, &b], 0).is_err());
    }
}
