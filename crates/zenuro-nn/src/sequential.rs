use crate::Module;
use zenuro_autograd::Var;
use zenuro_core::Result;

#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Module + Send + Sync>>,
    training: bool,
}

impl Sequential {
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            training: true,
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add<M: Module + Send + Sync + 'static>(mut self, layer: M) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    pub fn push<M: Module + Send + Sync + 'static>(&mut self, layer: M) {
        self.layers.push(Box::new(layer));
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Var) -> Result<Var> {
        let mut current = x.clone();
        for layer in &self.layers {
            current = layer.forward(&current)?;
        }
        Ok(current)
    }

    fn parameters(&self) -> Vec<Var> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    fn train(&mut self) {
        self.training = true;
        for layer in &mut self.layers {
            layer.train();
        }
    }

    fn eval(&mut self) {
        self.training = false;
        for layer in &mut self.layers {
            layer.eval();
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dropout, Embedding, Linear, ReLU, Sigmoid, Softmax, Tanh, GELU};
    use zenuro_autograd::gradcheck;
    use zenuro_core::{Device, Tolerance};
    use zenuro_tensor::Tensor;

    #[test]
    fn linear_and_sequential_shapes_and_param_counts() {
        let mut model = Sequential::new()
            .add(Linear::with_seed(4, 8, 42).unwrap())
            .add(ReLU)
            .add(Linear::with_seed(8, 3, 43).unwrap());
        model.to(Device::Cpu).unwrap();

        assert_eq!(model.num_parameters(), (4 * 8 + 8) + (8 * 3 + 3));

        let x = Var::from_tensor(Tensor::ones(&[5, 4]).on(Device::Cpu).unwrap());
        let out = model.forward(&x).unwrap();
        assert_eq!(out.shape(), &[5, 3]);

        let loss = out.sum_all();
        loss.backward().unwrap();
        for p in model.parameters() {
            assert!(p.grad().is_some());
        }
    }

    #[test]
    fn activations_and_dropout_train_eval() {
        let x = Var::new(
            Tensor::from_vec(vec![-1.0, 0.0, 1.0, 2.0], &[2, 2])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
            true,
        );

        assert_eq!(Sigmoid.forward(&x).unwrap().shape(), &[2, 2]);
        assert_eq!(Tanh.forward(&x).unwrap().shape(), &[2, 2]);
        assert_eq!(GELU.forward(&x).unwrap().shape(), &[2, 2]);
        let probs = Softmax::new(1).forward(&x).unwrap();
        let row_sums = probs.data().sum(1, false).unwrap();
        assert!((row_sums.as_slice()[0] - 1.0).abs() < 1e-10);
        assert!((row_sums.as_slice()[1] - 1.0).abs() < 1e-10);

        let mut drop = Dropout::with_seed(0.5, 7).unwrap();
        assert!(drop.is_training());
        let y_train = drop.forward(&x).unwrap();
        assert_ne!(y_train.data().as_slice(), x.data().as_slice());

        drop.eval();
        assert!(!drop.is_training());
        let y_eval = drop.forward(&x).unwrap();
        assert_eq!(y_eval.data().as_slice(), x.data().as_slice());
    }

    #[test]
    fn embedding_forward_and_gradcheck() {
        let mut emb = Embedding::with_seed(5, 3, 42).unwrap();
        emb.to(Device::Cpu).unwrap();

        let ids = Var::from_tensor(
            Tensor::from_vec(vec![1.0, 3.0, 1.0, 4.0], &[2, 2])
                .unwrap()
                .on(Device::Cpu)
                .unwrap(),
        );
        let out = emb.forward(&ids).unwrap();
        assert_eq!(out.shape(), &[2, 2, 3]);

        let tol = Tolerance {
            atol: 1e-6,
            rtol: 1e-5,
        };
        gradcheck(&[&emb.weight], |_| emb.forward(&ids), 1e-6, tol).unwrap();
    }
}
