use zenuro_core::{Device, Result};
use zenuro_tensor::{stack, Tensor};

fn main() -> Result<()> {
    let a = Tensor::arange(1.0, 7.0, 1.0)?
        .reshape(&[2, 3])?
        .on(Device::Cpu)?;
    let bias = Tensor::from_slice(&[10.0, 20.0, 30.0], &[3])?.on(Device::Cpu)?;

    // Broadcast [2, 3] + [3] -> [2, 3]
    let res = (&a + &bias)?;
    println!("res:\n{res}");

    // Slice columns 1..3 -> [2, 2]
    let sub = res.slice_range(1, 1..3)?;
    assert_eq!(sub.shape(), &[2, 2]);

    // Axis mean with keepdims
    let row_means = res.mean(1, true)?;
    assert_eq!(row_means.shape(), &[2, 1]);

    // Stack two tensors along a new axis 0 -> [2, 2, 3]
    let stacked = stack(&[&a, &res], 0)?;
    assert_eq!(stacked.shape(), &[2, 2, 3]);
    Ok(())
}
