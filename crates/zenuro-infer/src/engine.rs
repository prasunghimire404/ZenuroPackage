use std::path::Path;
use zenuro_autograd::{no_grad, Var};
use zenuro_core::Device;
use zenuro_io::{load_module_from_checkpoint, CheckpointMetadata, IoError};
use zenuro_nn::Module;
use zenuro_tensor::{cat, Tensor};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InferError {
    #[error("empty input tensor")]
    EmptyInput,

    #[error("invalid batch size {0}: must be >= 1")]
    InvalidBatchSize(usize),

    #[error("I/O or checkpoint error: {0}")]
    Checkpoint(#[from] IoError),

    #[error("unsupported ONNX operator '{0}'")]
    UnsupportedOnnxOp(String),

    #[error("ONNX parse error: {0}")]
    OnnxParse(String),

    #[error("zenuro error: {0}")]
    Core(#[from] zenuro_core::Error),
}

pub type InferResult<T> = std::result::Result<T, InferError>;

impl From<InferError> for zenuro_core::Error {
    fn from(err: InferError) -> Self {
        zenuro_core::Error::InvalidConfig(err.to_string())
    }
}

pub struct Predictor<M: Module> {
    model: M,
    metadata: Option<CheckpointMetadata>,
}

impl<M: Module> Predictor<M> {
    pub fn new(mut model: M, metadata: Option<CheckpointMetadata>) -> Self {
        model.eval();
        Self { model, metadata }
    }

    pub fn from_checkpoint<P: AsRef<Path>>(
        path: P,
        mut model: M,
        device: Device,
    ) -> InferResult<Self> {
        let meta = load_module_from_checkpoint(path, &mut model, device)?;
        model.eval();
        Ok(Self {
            model,
            metadata: Some(meta),
        })
    }

    pub fn metadata(&self) -> Option<&CheckpointMetadata> {
        self.metadata.as_ref()
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn predict(&self, input: &Tensor) -> InferResult<Tensor> {
        if input.numel() == 0 {
            return Err(InferError::EmptyInput);
        }
        let out = no_grad(|| {
            let v = Var::from_tensor(input.clone());
            self.model.forward(&v)
        })?;
        Ok(out.data())
    }

    pub fn predict_batched(&self, inputs: &Tensor, batch_size: usize) -> InferResult<Tensor> {
        if batch_size == 0 {
            return Err(InferError::InvalidBatchSize(batch_size));
        }
        if inputs.ndim() == 0 || inputs.numel() == 0 {
            return Err(InferError::EmptyInput);
        }
        let n = inputs.shape()[0];
        if n <= batch_size {
            return self.predict(inputs);
        }

        let mut outputs = Vec::with_capacity(n.div_ceil(batch_size));
        for start in (0..n).step_by(batch_size) {
            let end = (start + batch_size).min(n);
            let chunk = inputs.slice(0, start, end, 1)?;
            outputs.push(self.predict(&chunk)?);
        }
        let refs: Vec<&Tensor> = outputs.iter().collect();
        Ok(cat(&refs, 0)?)
    }
}
