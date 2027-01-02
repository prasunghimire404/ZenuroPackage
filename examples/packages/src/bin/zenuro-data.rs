use zenuro_data::DataFrame;

fn main() -> zenuro_core::Result<()> {
    let csv = "size,price\n1.0,10.0\n2.0,20.0\n";
    let frame = DataFrame::from_csv_str(csv, "houses")?;
    let (x, y) = frame.to_xy(&["size"], "price")?;
    println!("x: {:?}, y: {:?}", x.shape(), y.shape());
    Ok(())
}
