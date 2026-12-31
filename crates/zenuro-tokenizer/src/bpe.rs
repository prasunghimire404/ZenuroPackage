use crate::Tokenizer;
use std::path::Path;
use zenuro_core::{Error, Result};
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::{BpeTrainerBuilder, BPE};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer as HfTokenizer, TokenizerBuilder};

pub struct BpeTokenizer {
    inner: HfTokenizer,
}

impl BpeTokenizer {
    pub fn train_from_text(text: &str, vocab_size: usize) -> Result<Self> {
        if text.is_empty() {
            return Err(Error::EmptyTensor);
        }
        let tmp = std::env::temp_dir().join("zenuro_bpe_train_corpus.txt");
        std::fs::write(&tmp, text)
            .map_err(|e| Error::InvalidConfig(format!("failed to write temp BPE corpus: {e}")))?;

        let mut trainer = BpeTrainerBuilder::new()
            .vocab_size(vocab_size.max(256))
            .min_frequency(1)
            .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
            .special_tokens(vec![AddedToken::from("<unk>", true)])
            .build();

        let mut tokenizer = TokenizerBuilder::new()
            .with_model(BPE::default())
            .with_normalizer(None::<tokenizers::normalizers::NormalizerWrapper>)
            .with_pre_tokenizer(Some(ByteLevel::new(false, true, false)))
            .with_post_processor(None::<tokenizers::processors::PostProcessorWrapper>)
            .with_decoder(Some(ByteLevelDecoder::new(false, true, false)))
            .build()
            .map_err(|e| Error::InvalidConfig(format!("failed to build BPE tokenizer: {e}")))?;

        let path_str = tmp
            .to_str()
            .ok_or_else(|| Error::InvalidConfig("non-UTF8 temp path".into()))?
            .to_string();
        let train_res = tokenizer.train_from_files(&mut trainer, vec![path_str]);
        let _ = std::fs::remove_file(&tmp);

        train_res.map_err(|e| Error::InvalidConfig(format!("BPE training failed: {e}")))?;
        Ok(Self {
            inner: tokenizer.into(),
        })
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let inner = HfTokenizer::from_file(path)
            .map_err(|e| Error::InvalidConfig(format!("failed to load tokenizer file: {e}")))?;
        Ok(Self { inner })
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.inner
            .save(path, false)
            .map_err(|e| Error::InvalidConfig(format!("failed to save tokenizer: {e}")))
    }
}

impl Tokenizer for BpeTokenizer {
    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| Error::InvalidConfig(format!("BPE encode failed: {e}")))?;
        Ok(enc.get_ids().iter().map(|&id| id as usize).collect())
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let u32_ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        self.inner
            .decode(&u32_ids, true)
            .map_err(|e| Error::InvalidConfig(format!("BPE decode failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_tokenizer_trains_and_roundtrips() {
        let corpus = "low lower lowest newer wider low lower lowest";
        let bpe = BpeTokenizer::train_from_text(corpus, 300).unwrap();
        assert!(bpe.vocab_size() >= 256);

        let sample = "low lower lowest";
        let ids = bpe.encode(sample).unwrap();
        assert!(!ids.is_empty());
        assert_eq!(bpe.decode(&ids).unwrap(), sample);
    }
}
