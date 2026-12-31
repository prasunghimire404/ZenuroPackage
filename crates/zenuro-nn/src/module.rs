use zenuro_autograd::Var;
use zenuro_core::{Device, Result};

pub trait Module {
    fn forward(&self, x: &Var) -> Result<Var>;

    fn parameters(&self) -> Vec<Var> {
        Vec::new()
    }

    fn train(&mut self) {}

    fn eval(&mut self) {}

    fn is_training(&self) -> bool {
        true
    }

    fn to(&mut self, device: Device) -> Result<()> {
        for p in self.parameters() {
            p.move_to(device)?;
        }
        Ok(())
    }

    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}
