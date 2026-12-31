use zenuro_core::Result;
use zenuro_data::{train_test_split, DataFrame, DataLoader, TensorDataset};

fn main() -> Result<()> {
    // CSV -> tensors -> deterministic train/test split -> minibatches.
    let csv = "x1,x2,y\n1.0,2.0,0\n3.0,4.0,1\n5.0,6.0,1\n7.0,8.0,0\n";
    let df = DataFrame::from_csv_str(csv, "demo")?;
    let (x, y) = df.to_xy(&["x1", "x2"], "y")?;
    let (x_train, y_train, _x_test, _y_test) = train_test_split(&x, &y, 0.25, Some(42))?;

    let ds = TensorDataset::new(x_train, y_train)?;
    for batch in DataLoader::new(&ds, 2).shuffle(true).seed(42).iter() {
        let (xb, yb) = batch?;
        println!("batch shapes: {:?}, {:?}", xb.shape(), yb.shape());
    }
    Ok(())
}
