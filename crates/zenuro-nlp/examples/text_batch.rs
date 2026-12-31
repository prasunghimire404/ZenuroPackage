use zenuro_core::Result;
use zenuro_nlp::TextPipeline;
use zenuro_tokenizer::CharTokenizer;

fn main() -> Result<()> {
    let tokenizer = CharTokenizer::from_text("hello zenuro");
    let pipeline = TextPipeline::new(&tokenizer, 0);
    let batch = pipeline.encode_batch(&["hello", "zenuro"], Some(8))?;
    println!("padded token batch: {:?}", batch.shape());
    Ok(())
}
