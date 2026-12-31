use zenuro_core::{Device, RunConfig, Tolerance};

fn main() {
    let run = RunConfig::default();
    let close = Tolerance::F64_DEFAULT.is_close(0.1 + 0.2, 0.3);
    println!("seed={}, device={:?}, close={close}", run.seed, Device::Cpu);
}
