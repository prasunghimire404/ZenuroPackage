use zenuro::prelude::*;

fn main() -> Result<()> {
    let tokenizer = ByteTokenizer::new();
    let batch = encode_padded_batch(&tokenizer, &["hi", "hello"], 0, None, Device::Cpu)?;
    println!("batch shape: {:?}", batch.shape());
    Ok(())
}
