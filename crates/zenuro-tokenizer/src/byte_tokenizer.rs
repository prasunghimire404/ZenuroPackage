use crate::Tokenizer;
use zenuro_core::{Error, Result};

#[derive(Debug, Clone, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub fn new() -> Self {
        Self
    }
}

impl Tokenizer for ByteTokenizer {
    fn vocab_size(&self) -> usize {
        256
    }

    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        Ok(text.as_bytes().iter().map(|&b| b as usize).collect())
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for &id in ids {
            if id >= 256 {
                return Err(Error::OutOfBounds {
                    index: id,
                    len: 256,
                });
            }
            bytes.push(id as u8);
        }
        String::from_utf8(bytes)
            .map_err(|e| Error::InvalidConfig(format!("invalid UTF-8 byte sequence: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_roundtrips_unicode() {
        let tok = ByteTokenizer::new();
        assert_eq!(tok.vocab_size(), 256);

        let text = "Zenuro AI — Rust ML! 🦀";
        let ids = tok.encode(text).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), text);
        assert!(tok.decode(&[256]).is_err());
    }
}
