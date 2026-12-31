use zenuro_core::{Error, Result};

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

pub fn is_c_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    if shape.is_empty() {
        return true;
    }
    let expected = compute_strides(shape);
    strides == expected.as_slice()
}

pub fn validate_axis(axis: usize, ndim: usize) -> Result<()> {
    if axis >= ndim {
        Err(Error::InvalidAxis { axis, ndim })
    } else {
        Ok(())
    }
}

pub fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    if ndim == 0 {
        return Err(Error::InvalidAxis {
            axis: axis as usize,
            ndim: 0,
        });
    }
    let positive = if axis >= 0 {
        axis as usize
    } else {
        let neg = (-axis) as usize;
        if neg > ndim {
            return Err(Error::InvalidAxis { axis: neg, ndim });
        }
        ndim - neg
    };
    validate_axis(positive, ndim)?;
    Ok(positive)
}

pub fn broadcast_shape(lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>> {
    let ndim = lhs.len().max(rhs.len());
    let mut out = vec![0; ndim];

    for i in 0..ndim {
        let l = if i < ndim - lhs.len() {
            1
        } else {
            lhs[i - (ndim - lhs.len())]
        };
        let r = if i < ndim - rhs.len() {
            1
        } else {
            rhs[i - (ndim - rhs.len())]
        };

        if l == r {
            out[i] = l;
        } else if l == 1 {
            out[i] = r;
        } else if r == 1 {
            out[i] = l;
        } else {
            return Err(Error::BroadcastError {
                lhs: lhs.to_vec(),
                rhs: rhs.to_vec(),
            });
        }
    }

    Ok(out)
}

pub fn broadcast_shapes(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    let mut current = shapes[0].to_vec();
    for &shape in &shapes[1..] {
        current = broadcast_shape(&current, shape)?;
    }
    Ok(current)
}

/// Dimensions expanded from size 1 receive stride 0.
pub fn broadcast_strides(
    shape: &[usize],
    strides: &[usize],
    target_shape: &[usize],
) -> Result<Vec<usize>> {
    let target_ndim = target_shape.len();
    let orig_ndim = shape.len();

    if orig_ndim > target_ndim {
        return Err(Error::BroadcastError {
            lhs: shape.to_vec(),
            rhs: target_shape.to_vec(),
        });
    }

    let mut out_strides = vec![0; target_ndim];
    let offset = target_ndim - orig_ndim;

    for i in 0..target_ndim {
        if i < offset {
            out_strides[i] = 0;
        } else {
            let orig_dim = i - offset;
            let orig_len = shape[orig_dim];
            let target_len = target_shape[i];

            if orig_len == target_len {
                out_strides[i] = strides[orig_dim];
            } else if orig_len == 1 {
                out_strides[i] = 0;
            } else {
                return Err(Error::BroadcastError {
                    lhs: shape.to_vec(),
                    rhs: target_shape.to_vec(),
                });
            }
        }
    }

    Ok(out_strides)
}

pub fn linear_to_indices(mut linear: usize, shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut indices = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        indices[i] = linear % shape[i];
        linear /= shape[i];
    }
    indices
}

pub fn indices_to_linear(indices: &[usize], strides: &[usize]) -> usize {
    indices
        .iter()
        .zip(strides.iter())
        .map(|(&idx, &stride)| idx * stride)
        .sum()
}

/// Iterates over two broadcasted operands without per-element coordinate allocation.
pub struct BroadcastStepper {
    target_shape: Vec<usize>,
    strides_a: Vec<usize>,
    strides_b: Vec<usize>,
    coords: Vec<usize>,
    offset_a: usize,
    offset_b: usize,
    total_elements: usize,
    index: usize,
}

impl BroadcastStepper {
    pub fn new(
        target_shape: &[usize],
        shape_a: &[usize],
        strides_a: &[usize],
        shape_b: &[usize],
        strides_b: &[usize],
    ) -> Result<Self> {
        let b_strides_a = broadcast_strides(shape_a, strides_a, target_shape)?;
        let b_strides_b = broadcast_strides(shape_b, strides_b, target_shape)?;
        let total_elements = numel(target_shape);
        let ndim = target_shape.len();

        Ok(Self {
            target_shape: target_shape.to_vec(),
            strides_a: b_strides_a,
            strides_b: b_strides_b,
            coords: vec![0; ndim],
            offset_a: 0,
            offset_b: 0,
            total_elements,
            index: 0,
        })
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_elements == 0
    }

    #[inline]
    pub fn total_elements(&self) -> usize {
        self.total_elements
    }

    #[inline]
    pub fn step(&mut self) -> Option<(usize, usize)> {
        if self.index >= self.total_elements {
            return None;
        }

        let curr_a = self.offset_a;
        let curr_b = self.offset_b;
        self.index += 1;

        if self.index < self.total_elements && !self.coords.is_empty() {
            let ndim = self.coords.len();
            for d in (0..ndim).rev() {
                self.coords[d] += 1;
                self.offset_a += self.strides_a[d];
                self.offset_b += self.strides_b[d];

                if self.coords[d] < self.target_shape[d] {
                    break;
                } else {
                    self.coords[d] = 0;
                    self.offset_a -= self.target_shape[d] * self.strides_a[d];
                    self.offset_b -= self.target_shape[d] * self.strides_b[d];
                }
            }
        }

        Some((curr_a, curr_b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_and_numel() {
        assert_eq!(numel(&[2, 3, 4]), 24);
        assert_eq!(numel(&[]), 1);
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(compute_strides(&[]), Vec::<usize>::new());
        assert!(is_c_contiguous(&[2, 3, 4], &[12, 4, 1]));
        assert!(!is_c_contiguous(&[2, 3, 4], &[1, 4, 12]));
    }

    #[test]
    fn broadcasting_rules() {
        assert_eq!(broadcast_shape(&[2, 1], &[1, 3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shape(&[3], &[2, 3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shape(&[], &[2, 3]).unwrap(), vec![2, 3]);
        assert!(broadcast_shape(&[2, 3], &[2, 4]).is_err());

        assert_eq!(
            broadcast_shapes(&[&[2, 1, 4], &[3, 1], &[4]]).unwrap(),
            vec![2, 3, 4]
        );
    }

    #[test]
    fn broadcast_strides_expansion() {
        let strides = broadcast_strides(&[1, 3], &[3, 1], &[2, 3]).unwrap();
        assert_eq!(strides, vec![0, 1]);

        let strides_scalar = broadcast_strides(&[], &[], &[2, 3]).unwrap();
        assert_eq!(strides_scalar, vec![0, 0]);
    }

    #[test]
    fn linear_and_coordinates() {
        let shape = [2, 3, 4];
        let strides = compute_strides(&shape);
        for i in 0..24 {
            let coords = linear_to_indices(i, &shape);
            let linear = indices_to_linear(&coords, &strides);
            assert_eq!(linear, i);
        }
    }

    #[test]
    fn normalize_axis_test() {
        assert_eq!(normalize_axis(0, 3).unwrap(), 0);
        assert_eq!(normalize_axis(-1, 3).unwrap(), 2);
        assert_eq!(normalize_axis(-3, 3).unwrap(), 0);
        assert!(normalize_axis(3, 3).is_err());
        assert!(normalize_axis(-4, 3).is_err());
    }

    #[test]
    fn broadcast_stepper_works() {
        let shape_a = [2, 1];
        let strides_a = [1, 1];
        let shape_b = [1, 3];
        let strides_b = [3, 1];
        let target = [2, 3];

        let mut stepper =
            BroadcastStepper::new(&target, &shape_a, &strides_a, &shape_b, &strides_b).unwrap();
        assert_eq!(stepper.total_elements(), 6);

        let mut pairs = Vec::new();
        while let Some(pair) = stepper.step() {
            pairs.push(pair);
        }
        assert_eq!(pairs.len(), 6);
        assert_eq!(pairs, vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2),]);
    }
}
