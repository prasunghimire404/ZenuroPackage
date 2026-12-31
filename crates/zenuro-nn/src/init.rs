use zenuro_tensor::Tensor;

pub fn xavier_uniform(shape: &[usize], fan_in: usize, fan_out: usize, seed: Option<u64>) -> Tensor {
    let limit = (6.0 / ((fan_in + fan_out).max(1) as f64)).sqrt();
    Tensor::rand(shape, seed)
        .mul_scalar(2.0 * limit)
        .sub_scalar(limit)
}

pub fn xavier_normal(shape: &[usize], fan_in: usize, fan_out: usize, seed: Option<u64>) -> Tensor {
    let std = (2.0 / ((fan_in + fan_out).max(1) as f64)).sqrt();
    Tensor::randn(shape, seed).mul_scalar(std)
}

pub fn kaiming_normal(shape: &[usize], fan_in: usize, seed: Option<u64>) -> Tensor {
    let std = (2.0 / (fan_in.max(1) as f64)).sqrt();
    Tensor::randn(shape, seed).mul_scalar(std)
}
