use zenuro_core::Result;
use zenuro_dist::allreduce_average_grads;
use zenuro_tensor::Tensor;

fn main() -> Result<()> {
    let workers = vec![
        vec![Some(Tensor::from_vec(vec![1.0, 3.0], &[2])?)],
        vec![Some(Tensor::from_vec(vec![3.0, 5.0], &[2])?)],
    ];
    let averaged = allreduce_average_grads(&workers, &[1.0, 3.0])?;
    println!("weighted mean gradient: {:?}", averaged[0].as_slice());
    Ok(())
}
