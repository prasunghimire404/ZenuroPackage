use crate::Var;
use std::ops::{Add, Div, Mul, Neg, Sub};
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

/// Sums `grad` over broadcasted axes so its shape matches `target_shape`.
pub fn reduce_grad_to_shape(grad: &Tensor, target_shape: &[usize]) -> Result<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }

    let mut out = grad.clone();
    while out.ndim() > target_shape.len() {
        out = out.sum(0, false)?;
    }
    for (axis, &dim) in target_shape.iter().enumerate() {
        if dim == 1 && out.shape()[axis] > 1 {
            out = out.sum(axis, true)?;
        }
    }
    out.reshape(target_shape)
}

impl Var {
    pub fn add(&self, other: &Self) -> Result<Self> {
        let a_data = self.data();
        let b_data = other.data();
        let out = a_data.add(&b_data)?;
        let a_shape = a_data.shape().to_vec();
        let b_shape = b_data.shape().to_vec();
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let ga = if a_req {
                    Some(reduce_grad_to_shape(g, &a_shape)?)
                } else {
                    None
                };
                let gb = if b_req {
                    Some(reduce_grad_to_shape(g, &b_shape)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }),
        ))
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        let a_data = self.data();
        let b_data = other.data();
        let out = a_data.sub(&b_data)?;
        let a_shape = a_data.shape().to_vec();
        let b_shape = b_data.shape().to_vec();
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let ga = if a_req {
                    Some(reduce_grad_to_shape(g, &a_shape)?)
                } else {
                    None
                };
                let gb = if b_req {
                    Some(reduce_grad_to_shape(&g.neg(), &b_shape)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }),
        ))
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        let a_data = self.data();
        let b_data = other.data();
        let out = a_data.mul(&b_data)?;
        let a_shape = a_data.shape().to_vec();
        let b_shape = b_data.shape().to_vec();
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let ga = if a_req {
                    Some(reduce_grad_to_shape(&g.mul(&b_data)?, &a_shape)?)
                } else {
                    None
                };
                let gb = if b_req {
                    Some(reduce_grad_to_shape(&g.mul(&a_data)?, &b_shape)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }),
        ))
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        let a_data = self.data();
        let b_data = other.data();
        let out = a_data.div(&b_data)?;
        let a_shape = a_data.shape().to_vec();
        let b_shape = b_data.shape().to_vec();
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let ga = if a_req {
                    Some(reduce_grad_to_shape(&g.div(&b_data)?, &a_shape)?)
                } else {
                    None
                };
                let gb = if b_req {
                    let b_sq = b_data.mul(&b_data)?;
                    let term = g.mul(&a_data)?.neg().div(&b_sq)?;
                    Some(reduce_grad_to_shape(&term, &b_shape)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }),
        ))
    }

    pub fn neg(&self) -> Self {
        let out = self.data().neg();
        let req = self.requires_grad();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| Ok(vec![if req { Some(g.neg()) } else { None }])),
        )
    }

    pub fn add_scalar(&self, val: f64) -> Self {
        let out = self.data().add_scalar(val);
        let req = self.requires_grad();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| Ok(vec![if req { Some(g.clone()) } else { None }])),
        )
    }

    pub fn sub_scalar(&self, val: f64) -> Self {
        self.add_scalar(-val)
    }

    pub fn mul_scalar(&self, val: f64) -> Self {
        let out = self.data().mul_scalar(val);
        let req = self.requires_grad();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| Ok(vec![if req { Some(g.mul_scalar(val)) } else { None }])),
        )
    }

    pub fn div_scalar(&self, val: f64) -> Result<Self> {
        let out = self.data().div_scalar(val)?;
        let inv = 1.0 / val;
        let req = self.requires_grad();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| Ok(vec![if req { Some(g.mul_scalar(inv)) } else { None }])),
        ))
    }

    pub fn pow_scalar(&self, exp: f64) -> Result<Self> {
        let x = self.data();
        let out = x.pow_scalar(exp);
        let req = self.requires_grad();
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let deriv = x.pow_scalar(exp - 1.0).mul_scalar(exp);
                Ok(vec![Some(g.mul(&deriv)?)])
            }),
        ))
    }

    pub fn matmul(&self, other: &Self) -> Result<Self> {
        let a_data = self.data();
        let b_data = other.data();
        let out = a_data.matmul(&b_data)?;
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let l_ndim = a_data.ndim();
                let r_ndim = b_data.ndim();

                let (ga, gb) = if l_ndim == 1 && r_ndim == 1 {
                    (
                        if a_req { Some(g.mul(&b_data)?) } else { None },
                        if b_req { Some(g.mul(&a_data)?) } else { None },
                    )
                } else if l_ndim == 1 && r_ndim == 2 {
                    let ga = if a_req { Some(b_data.matmul(g)?) } else { None };
                    let gb = if b_req {
                        Some(a_data.unsqueeze(1)?.matmul(&g.unsqueeze(0)?)?)
                    } else {
                        None
                    };
                    (ga, gb)
                } else if l_ndim == 2 && r_ndim == 1 {
                    let ga = if a_req {
                        Some(g.unsqueeze(1)?.matmul(&b_data.unsqueeze(0)?)?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        Some(a_data.t()?.matmul(g)?)
                    } else {
                        None
                    };
                    (ga, gb)
                } else {
                    let ga = if a_req {
                        let bt = b_data.transpose(r_ndim - 2, r_ndim - 1)?;
                        let full = g.matmul(&bt)?;
                        Some(reduce_grad_to_shape(&full, a_data.shape())?)
                    } else {
                        None
                    };
                    let gb = if b_req {
                        let at = a_data.transpose(l_ndim - 2, l_ndim - 1)?;
                        let full = at.matmul(g)?;
                        Some(reduce_grad_to_shape(&full, b_data.shape())?)
                    } else {
                        None
                    };
                    (ga, gb)
                };

                Ok(vec![ga, gb])
            }),
        ))
    }

    pub fn sum_all(&self) -> Self {
        let x_data = self.data();
        let out = Tensor::scalar(x_data.sum_all())
            .on(x_data.device())
            .unwrap();
        let x_shape = x_data.shape().to_vec();
        let req = self.requires_grad();

        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.broadcast_to(&x_shape)?)])
            }),
        )
    }

    pub fn mean_all(&self) -> Result<Self> {
        let x_data = self.data();
        let val = x_data.mean_all()?;
        let out = Tensor::scalar(val).on(x_data.device())?;
        let x_shape = x_data.shape().to_vec();
        let scale = 1.0 / (x_data.numel() as f64);
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.mul_scalar(scale).broadcast_to(&x_shape)?)])
            }),
        ))
    }

    pub fn sum(&self, axis: usize, keepdims: bool) -> Result<Self> {
        let x_data = self.data();
        let out = x_data.sum(axis, keepdims)?;
        let x_shape = x_data.shape().to_vec();
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let expanded = if keepdims {
                    g.clone()
                } else {
                    g.unsqueeze(axis)?
                };
                Ok(vec![Some(expanded.broadcast_to(&x_shape)?)])
            }),
        ))
    }

    pub fn mean(&self, axis: usize, keepdims: bool) -> Result<Self> {
        let x_data = self.data();
        let out = x_data.mean(axis, keepdims)?;
        let x_shape = x_data.shape().to_vec();
        let scale = 1.0 / (x_shape[axis] as f64);
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let expanded = if keepdims {
                    g.clone()
                } else {
                    g.unsqueeze(axis)?
                };
                Ok(vec![Some(
                    expanded.mul_scalar(scale).broadcast_to(&x_shape)?,
                )])
            }),
        ))
    }

    pub fn exp(&self) -> Self {
        let out = self.data().exp();
        let out_clone = out.clone();
        let req = self.requires_grad();

        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.mul(&out_clone)?)])
            }),
        )
    }

    pub fn log(&self) -> Result<Self> {
        let x_data = self.data();
        let out = x_data.log()?;
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.div(&x_data)?)])
            }),
        ))
    }

    pub fn sqrt(&self) -> Result<Self> {
        let out = self.data().sqrt()?;
        let out_clone = out.clone();
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let denom = out_clone.mul_scalar(2.0);
                Ok(vec![Some(g.div(&denom)?)])
            }),
        ))
    }

    pub fn relu(&self) -> Self {
        let x_data = self.data();
        let mask_vals: Vec<f64> = x_data
            .as_slice()
            .iter()
            .map(|&v| if v > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let mask = Tensor::from_vec(mask_vals, x_data.shape())
            .unwrap()
            .on(x_data.device())
            .unwrap();
        let out_vals: Vec<f64> = x_data.as_slice().iter().map(|&v| v.max(0.0)).collect();
        let out = Tensor::from_vec(out_vals, x_data.shape())
            .unwrap()
            .on(x_data.device())
            .unwrap();
        let req = self.requires_grad();

        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.mul(&mask)?)])
            }),
        )
    }

    pub fn sigmoid(&self) -> Self {
        let x_data = self.data();
        let sig_vals: Vec<f64> = x_data
            .as_slice()
            .iter()
            .map(|&v| {
                if v >= 0.0 {
                    1.0 / (1.0 + (-v).exp())
                } else {
                    let e = v.exp();
                    e / (1.0 + e)
                }
            })
            .collect();
        let out = Tensor::from_vec(sig_vals, x_data.shape())
            .unwrap()
            .on(x_data.device())
            .unwrap();
        let s = out.clone();
        let req = self.requires_grad();

        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let one_minus_s = s.neg().add_scalar(1.0);
                Ok(vec![Some(g.mul(&s)?.mul(&one_minus_s)?)])
            }),
        )
    }

    pub fn tanh(&self) -> Self {
        let out = self.data().tanh();
        let t = out.clone();
        let req = self.requires_grad();

        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let one_minus_t2 = t.mul(&t)?.neg().add_scalar(1.0);
                Ok(vec![Some(g.mul(&one_minus_t2)?)])
            }),
        )
    }

    pub fn softmax(&self, axis: usize) -> Result<Self> {
        let x_data = self.data();
        let max_vals = x_data.max(axis, true)?;
        let shifted = x_data.sub(&max_vals)?;
        let exps = shifted.exp();
        let sum_exps = exps.sum(axis, true)?;
        let out = exps.div(&sum_exps)?;
        let s = out.clone();
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let gs = g.mul(&s)?;
                let sum_gs = gs.sum(axis, true)?;
                let dx = s.mul(&g.sub(&sum_gs)?)?;
                Ok(vec![Some(dx)])
            }),
        ))
    }

    pub fn log_softmax(&self, axis: usize) -> Result<Self> {
        let x_data = self.data();
        let max_vals = x_data.max(axis, true)?;
        let shifted = x_data.sub(&max_vals)?;
        let sum_exps = shifted.exp().sum(axis, true)?;
        let log_sum_exp = sum_exps.log()?;
        let out = shifted.sub(&log_sum_exp)?;
        let s = out.exp();
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                let sum_g = g.sum(axis, true)?;
                let dx = g.sub(&s.mul(&sum_g)?)?;
                Ok(vec![Some(dx)])
            }),
        ))
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Result<Self> {
        let x_data = self.data();
        let orig_shape = x_data.shape().to_vec();
        let out = x_data.reshape(new_shape)?;
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.reshape(&orig_shape)?)])
            }),
        ))
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self> {
        let out = self.data().transpose(dim0, dim1)?;
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.transpose(dim0, dim1)?)])
            }),
        ))
    }

    pub fn t(&self) -> Result<Self> {
        let out = self.data().t()?;
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(g.t()?)])
            }),
        ))
    }

    pub fn broadcast_to(&self, target_shape: &[usize]) -> Result<Self> {
        let x_data = self.data();
        let orig_shape = x_data.shape().to_vec();
        let out = x_data.broadcast_to(target_shape)?;
        let req = self.requires_grad();

        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                if !req {
                    return Ok(vec![None]);
                }
                Ok(vec![Some(reduce_grad_to_shape(g, &orig_shape)?)])
            }),
        ))
    }

    pub fn cat(vars: &[&Var], axis: usize) -> Result<Self> {
        if vars.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let tensors: Vec<Tensor> = vars.iter().map(|v| v.data()).collect();
        let tensor_refs: Vec<&Tensor> = tensors.iter().collect();
        let out = Tensor::cat(&tensor_refs, axis)?;

        let axis_lens: Vec<usize> = tensors.iter().map(|t| t.shape()[axis]).collect();
        let reqs: Vec<bool> = vars.iter().map(|v| v.requires_grad()).collect();
        let parents: Vec<Var> = vars.iter().map(|&v| v.clone()).collect();

        Ok(Self::from_op(
            out,
            parents,
            Box::new(move |g| {
                let mut grads = Vec::with_capacity(axis_lens.len());
                let mut offset = 0;
                for (&len, &req) in axis_lens.iter().zip(reqs.iter()) {
                    if req {
                        grads.push(Some(g.slice(axis, offset, offset + len, 1)?));
                    } else {
                        grads.push(None);
                    }
                    offset += len;
                }
                Ok(grads)
            }),
        ))
    }

    pub fn stack(vars: &[&Var], axis: usize) -> Result<Self> {
        if vars.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let unsqueezed: Result<Vec<Var>> = vars
            .iter()
            .map(|v| {
                let mut s = v.shape();
                if axis > s.len() {
                    return Err(Error::InvalidAxis {
                        axis,
                        ndim: s.len() + 1,
                    });
                }
                s.insert(axis, 1);
                v.reshape(&s)
            })
            .collect();
        let unsqueezed = unsqueezed?;
        let refs: Vec<&Var> = unsqueezed.iter().collect();
        Self::cat(&refs, axis)
    }
}

impl Add<&Var> for &Var {
    type Output = Result<Var>;
    fn add(self, rhs: &Var) -> Self::Output {
        Var::add(self, rhs)
    }
}

impl Sub<&Var> for &Var {
    type Output = Result<Var>;
    fn sub(self, rhs: &Var) -> Self::Output {
        Var::sub(self, rhs)
    }
}

impl Mul<&Var> for &Var {
    type Output = Result<Var>;
    fn mul(self, rhs: &Var) -> Self::Output {
        Var::mul(self, rhs)
    }
}

impl Div<&Var> for &Var {
    type Output = Result<Var>;
    fn div(self, rhs: &Var) -> Self::Output {
        Var::div(self, rhs)
    }
}

impl Neg for &Var {
    type Output = Var;
    fn neg(self) -> Self::Output {
        Var::neg(self)
    }
}
