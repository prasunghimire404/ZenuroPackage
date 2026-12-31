use zenuro_core::Result;

pub trait Tokenizer {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> Result<Vec<usize>>;
    fn decode(&self, ids: &[usize]) -> Result<String>;
}
