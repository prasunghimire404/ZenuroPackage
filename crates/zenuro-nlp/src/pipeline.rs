use zenuro_core::{Device, Error, Result};
use zenuro_tensor::Tensor;
use zenuro_tokenizer::Tokenizer;
use zenuro_transformer::{SamplingStrategy, SmallLanguageModel};

pub fn encode_padded_batch(
    tokenizer: &dyn Tokenizer,
    texts: &[&str],
    pad_id: usize,
    max_len: Option<usize>,
    device: Device,
) -> Result<Tensor> {
    if texts.is_empty() {
        return Err(Error::EmptyTensor);
    }
    let encoded: Vec<Vec<usize>> = texts
        .iter()
        .map(|t| tokenizer.encode(t))
        .collect::<Result<Vec<_>>>()?;
    let seq_len = max_len.unwrap_or_else(|| encoded.iter().map(Vec::len).max().unwrap_or(0));
    if seq_len == 0 {
        return Err(Error::EmptyTensor);
    }
    let mut flat = Vec::with_capacity(texts.len() * seq_len);
    for seq in encoded {
        for i in 0..seq_len {
            let tok = seq.get(i).copied().unwrap_or(pad_id);
            flat.push(tok as f64);
        }
    }
    Tensor::from_vec(flat, &[texts.len(), seq_len])?.to_device(device)
}

pub struct TextPipeline<'a> {
    tokenizer: &'a dyn Tokenizer,
    pad_id: usize,
}

impl<'a> TextPipeline<'a> {
    pub fn new(tokenizer: &'a dyn Tokenizer, pad_id: usize) -> Self {
        Self { tokenizer, pad_id }
    }

    pub fn encode_batch(&self, texts: &[&str], max_len: Option<usize>) -> Result<Tensor> {
        encode_padded_batch(self.tokenizer, texts, self.pad_id, max_len, Device::Cpu)
    }

    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        self.tokenizer.decode(ids)
    }
}

pub struct TextGenerator<'a> {
    model: &'a mut SmallLanguageModel,
    tokenizer: &'a dyn Tokenizer,
}

impl<'a> TextGenerator<'a> {
    pub fn new(model: &'a mut SmallLanguageModel, tokenizer: &'a dyn Tokenizer) -> Self {
        Self { model, tokenizer }
    }

    pub fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        strategy: SamplingStrategy,
        seed: u64,
    ) -> Result<String> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        let generated_ids =
            self.model
                .generate(&prompt_ids, max_new_tokens, strategy, Some(seed))?;
        self.tokenizer.decode(&generated_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_tokenizer::CharTokenizer;
    use zenuro_transformer::TransformerConfig;

    #[test]
    fn nlp_batch_encoding_and_text_generation_work() {
        let tok = CharTokenizer::from_text("hello zenuro framework ");
        let pipe = TextPipeline::new(&tok, 0);
        let batch = pipe.encode_batch(&["hello", "he"], Some(6)).unwrap();
        assert_eq!(batch.shape(), &[2, 6]);

        let cfg = TransformerConfig {
            vocab_size: tok.vocab_size(),
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
            max_seq_len: 32,
            dropout: 0.0,
            seed: Some(42),
        };
        let mut lm = SmallLanguageModel::new(cfg).unwrap();
        let mut gen = TextGenerator::new(&mut lm, &tok);
        let text = gen.generate("he", 4, SamplingStrategy::Greedy, 42).unwrap();
        assert!(text.starts_with("he"));
        assert_eq!(text.chars().count(), 6);
    }
}
