use zenuro_autograd::Var;
use zenuro_core::Result;
use zenuro_loss::{
    bce_loss, bce_with_logits_loss, cross_entropy_loss, huber_loss, mae_loss, mse_loss,
};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Copy)]
pub enum Loss {
    Mse,
    Mae,
    Bce,
    BceWithLogits,
    CrossEntropy,
    Huber(f64),
}

impl Loss {
    pub(crate) fn compute_tensor(&self, pred: &Var, target: &Tensor) -> Result<Var> {
        let t_var = Var::from_tensor(target.clone());
        match self {
            Self::Mse => mse_loss(pred, &t_var),
            Self::Mae => mae_loss(pred, &t_var),
            Self::Bce => bce_loss(pred, &t_var),
            Self::BceWithLogits => bce_with_logits_loss(pred, &t_var),
            Self::Huber(delta) => huber_loss(pred, &t_var, *delta),
            Self::CrossEntropy => {
                let indices: Vec<usize> = target.as_slice().iter().map(|&v| v as usize).collect();
                cross_entropy_loss(pred, &indices)
            }
        }
    }
}
