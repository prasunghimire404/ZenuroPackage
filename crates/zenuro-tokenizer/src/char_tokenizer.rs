use crate::Tokenizer;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use zenuro_core::{Error, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharTokenizer {
    itos: Vec<String>,
    stoi: HashMap<String, usize>,
    unk_id: usize,
}

impl CharTokenizer {
    pub fn from_text(text: &str) -> Self {
        let chars: BTreeSet<char> = text.chars().collect();
        let mut itos = vec!["<unk>".to_string()];
        let mut stoi = HashMap::new();
        stoi.insert("<unk>".to_string(), 0);

        for ch in chars {
            let s = ch.to_string();
            if !stoi.contains_key(&s) {
                let id = itos.len();
                stoi.insert(s.clone(), id);
                itos.push(s);
            }
        }

        Self {
            itos,
            stoi,
            unk_id: 0,
        }
    }

    pub fn unk_id(&self) -> usize {
        self.unk_id
    }

    pub fn token_to_id(&self, token: &str) -> Option<usize> {
        self.stoi.get(token).copied()
    }

    pub fn id_to_token(&self, id: usize) -> Option<&str> {
        self.itos.get(id).map(String::as_str)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| Error::InvalidConfig(format!("failed to serialize CharTokenizer: {e}")))?;
        fs::write(path, json)
            .map_err(|e| Error::InvalidConfig(format!("failed to write CharTokenizer: {e}")))
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .map_err(|e| Error::InvalidConfig(format!("failed to read CharTokenizer: {e}")))?;
        serde_json::from_str(&raw)
            .map_err(|e| Error::InvalidConfig(format!("failed to parse CharTokenizer: {e}")))
    }
}

impl Tokenizer for CharTokenizer {
    fn vocab_size(&self) -> usize {
        self.itos.len()
    }

    fn encode(&self, text: &str) -> Result<Vec<usize>> {
        let mut buf = [0u8; 4];
        Ok(text
            .chars()
            .map(|c| {
                let s = c.encode_utf8(&mut buf);
                self.stoi.get(s).copied().unwrap_or(self.unk_id)
            })
            .collect())
    }

    fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut out = String::with_capacity(ids.len());
        for &id in ids {
            let tok = self.itos.get(id).ok_or(Error::OutOfBounds {
                index: id,
                len: self.itos.len(),
            })?;
            out.push_str(tok);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_tokenizer_roundtrips_and_handles_unk() {
        let tok = CharTokenizer::from_text("hello world");
        let ids = tok.encode("hello world").unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), "hello world");

        let unk_ids = tok.encode("hello?").unwrap();
        assert_eq!(*unk_ids.last().unwrap(), tok.unk_id());
        assert_eq!(tok.decode(&unk_ids).unwrap(), "hello<unk>");
        assert!(tok.decode(&[9999]).is_err());
    }
}
