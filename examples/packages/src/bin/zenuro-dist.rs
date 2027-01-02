use zenuro_dist::allreduce_average_grads;
use zenuro_tensor::Tensor;

fn main() -> zenuro_core::Result<()> {
    let worker_a = vec![Some(Tensor::from_slice(&[1.0], &[1])?)];
    let worker_b = vec![Some(Tensor::from_slice(&[3.0], &[1])?)];
    let averaged = allreduce_average_grads(&[worker_a, worker_b], &[1.0, 1.0])?;
    println!("average gradient: {}", averaged[0]);
    Ok(())
}
