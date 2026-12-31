use crate::{MinMaxScaler, OneHotEncoder, SimpleImputer, StandardScaler, Transformer};
use serde::{Deserialize, Serialize};
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PreprocessStep {
    StandardScaler(StandardScaler),
    MinMaxScaler(MinMaxScaler),
    OneHotEncoder(OneHotEncoder),
    SimpleImputer(SimpleImputer),
}

impl From<StandardScaler> for PreprocessStep {
    fn from(s: StandardScaler) -> Self {
        Self::StandardScaler(s)
    }
}

impl From<MinMaxScaler> for PreprocessStep {
    fn from(s: MinMaxScaler) -> Self {
        Self::MinMaxScaler(s)
    }
}

impl From<OneHotEncoder> for PreprocessStep {
    fn from(s: OneHotEncoder) -> Self {
        Self::OneHotEncoder(s)
    }
}

impl From<SimpleImputer> for PreprocessStep {
    fn from(s: SimpleImputer) -> Self {
        Self::SimpleImputer(s)
    }
}

impl Transformer for PreprocessStep {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        match self {
            Self::StandardScaler(s) => s.fit(x),
            Self::MinMaxScaler(s) => s.fit(x),
            Self::OneHotEncoder(s) => s.fit(x),
            Self::SimpleImputer(s) => s.fit(x),
        }
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::StandardScaler(s) => s.transform(x),
            Self::MinMaxScaler(s) => s.transform(x),
            Self::OneHotEncoder(s) => s.transform(x),
            Self::SimpleImputer(s) => s.transform(x),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Pipeline {
    pub steps: Vec<PreprocessStep>,
}

impl Pipeline {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add<S: Into<PreprocessStep>>(mut self, step: S) -> Self {
        self.steps.push(step.into());
        self
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| Error::InvalidConfig(format!("failed to serialize pipeline: {e}")))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|e| Error::InvalidConfig(format!("failed to deserialize pipeline: {e}")))
    }
}

impl Transformer for Pipeline {
    fn fit(&mut self, x: &Tensor) -> Result<()> {
        let mut current = x.clone();
        for step in &mut self.steps {
            current = step.fit_transform(&current)?;
        }
        Ok(())
    }

    fn transform(&self, x: &Tensor) -> Result<Tensor> {
        let mut current = x.clone();
        for step in &self.steps {
            current = step.transform(&current)?;
        }
        Ok(current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImputeStrategy;
    use zenuro_core::{Device, Tolerance};

    #[test]
    fn pipeline_composition_and_json_serialization() {
        let x = Tensor::from_vec(vec![1.0, 10.0, f64::NAN, 20.0, 3.0, 30.0], &[3, 2])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();

        let mut pipe = Pipeline::new()
            .add(SimpleImputer::new(ImputeStrategy::Mean))
            .add(StandardScaler::new());

        let out = pipe.fit_transform(&x).unwrap();
        let json = pipe.to_json().unwrap();
        let restored = Pipeline::from_json(&json).unwrap();
        let out_restored = restored.transform(&x).unwrap();

        for (&a, &b) in out.as_slice().iter().zip(out_restored.as_slice().iter()) {
            assert!(Tolerance::F64_DEFAULT.is_close(a, b));
        }
    }
}
