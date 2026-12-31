use zenuro_gpu::{Backend, CpuBackend, WgpuBackend};

fn main() -> zenuro_core::Result<()> {
    let cpu = CpuBackend::new();
    let gpu = WgpuBackend::new(0)?;

    let a = vec![1.0f32, 2.0, 3.0, 4.0];
    let b = vec![5.0f32, 6.0, 7.0, 8.0];

    let c_cpu = cpu.matmul(&a, &b, 2, 2, 2)?;
    let c_gpu = gpu.matmul(&a, &b, 2, 2, 2)?;
    assert_eq!(c_cpu, c_gpu);

    // Keep intermediate results resident on GPU with buffer ops:
    let a_buf = gpu.upload(&a)?;
    let b_buf = gpu.upload(&b)?;
    let c_buf = gpu.matmul_buf(&a_buf, &b_buf, 2, 2, 2)?;
    let sm_buf = gpu.softmax_buf(&c_buf, 2, 2)?;
    let out = sm_buf.to_vec()?;
    println!("{out:?}");
    Ok(())
}
