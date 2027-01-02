use zenuro_core::Device;
use zenuro_nlp::encode_padded_batch;
use zenuro_tokenizer::ByteTokenizer;

fn main() -> zenuro_core::Result<()> {
    let tokenizer = ByteTokenizer::new();
    let batch = encode_padded_batch(&tokenizer, &["hi", "hello"], 0, None, Device::Cpu)?;
    println!("batch shape: {:?}", batch.shape());
    Ok(())
}
