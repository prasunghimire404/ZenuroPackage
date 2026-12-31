use crate::{sample_next_token, LayerKvCache, LayerNorm, SamplingStrategy, TransformerBlock};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use zenuro_autograd::Var;
use zenuro_core::{Device, Error, Result};
use zenuro_nn::{Embedding, Linear, Module};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub dropout: f64,
    pub seed: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct CheckpointData {
    config: TransformerConfig,
    weights: Vec<(Vec<usize>, Vec<f64>)>,
}

#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<LayerKvCache>,
    pub pos: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
            pos: 0,
        }
    }

    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.k = None;
            layer.v = None;
        }
        self.pos = 0;
    }
}

pub struct SmallLanguageModel {
    pub config: TransformerConfig,
    pub token_emb: Embedding,
    pub pos_emb: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub ln_f: LayerNorm,
    pub lm_head: Linear,
}

impl SmallLanguageModel {
    pub fn new(config: TransformerConfig) -> Result<Self> {
        if config.n_layers == 0 || config.max_seq_len == 0 {
            return Err(Error::InvalidConfig(
                "n_layers and max_seq_len must be > 0".into(),
            ));
        }
        let token_emb = match config.seed {
            Some(s) => Embedding::with_seed(config.vocab_size, config.d_model, s)?,
            None => Embedding::new(config.vocab_size, config.d_model)?,
        };
        let pos_emb = match config.seed {
            Some(s) => Embedding::with_seed(config.max_seq_len, config.d_model, s + 1)?,
            None => Embedding::new(config.max_seq_len, config.d_model)?,
        };

        let mut blocks = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            blocks.push(TransformerBlock::new(
                config.d_model,
                config.n_heads,
                config.d_ff,
                config.dropout,
                true,
                config.seed.map(|s| s + 100 + (l as u64) * 100),
            )?);
        }

        let ln_f = LayerNorm::new(config.d_model)?;
        let lm_head = match config.seed {
            Some(s) => Linear::without_bias(config.d_model, config.vocab_size, Some(s + 999))?,
            None => Linear::without_bias(config.d_model, config.vocab_size, None)?,
        };

        Ok(Self {
            config,
            token_emb,
            pos_emb,
            blocks,
            ln_f,
            lm_head,
        })
    }

    pub fn forward_tokens(&self, batch_ids: &[Vec<usize>]) -> Result<Var> {
        if batch_ids.is_empty() || batch_ids[0].is_empty() {
            return Err(Error::EmptyTensor);
        }
        let batch = batch_ids.len();
        let seq_len = batch_ids[0].len();
        if seq_len > self.config.max_seq_len {
            return Err(Error::OutOfBounds {
                index: seq_len,
                len: self.config.max_seq_len,
            });
        }
        let mut flat_ids = Vec::with_capacity(batch * seq_len);
        for row in batch_ids {
            if row.len() != seq_len {
                return Err(Error::ShapeMismatch {
                    expected: vec![seq_len],
                    got: vec![row.len()],
                });
            }
            flat_ids.extend_from_slice(row);
        }

        let tok = self.token_emb.forward_ids(&flat_ids, &[batch, seq_len])?;
        let pos_ids: Vec<usize> = (0..seq_len).collect();
        let pos = self.pos_emb.forward_ids(&pos_ids, &[1, seq_len])?;
        let mut h = tok.add(&pos)?;

        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        h = self.ln_f.forward(&h)?;
        self.lm_head.forward(&h)
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        strategy: SamplingStrategy,
        seed: Option<u64>,
    ) -> Result<Vec<usize>> {
        if prompt_ids.is_empty() {
            return Err(Error::EmptyTensor);
        }
        self.eval();
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or(42));
        let mut seq = prompt_ids.to_vec();

        zenuro_autograd::no_grad(|| {
            for _ in 0..max_new_tokens {
                let start = seq.len().saturating_sub(self.config.max_seq_len);
                let window = seq[start..].to_vec();
                let t_len = window.len();
                let logits = self.forward_tokens(&[window])?;
                let data = logits.data();
                let v_size = self.config.vocab_size;
                let last_offset = (t_len - 1) * v_size;
                let last_logits = &data.as_slice()[last_offset..last_offset + v_size];
                let next_id = sample_next_token(last_logits, strategy, &mut rng)?;
                seq.push(next_id);
            }
            Ok(seq)
        })
    }

    pub fn forward_tokens_with_cache(&self, ids: &[usize], cache: &mut KvCache) -> Result<Var> {
        if ids.is_empty() {
            return Err(Error::EmptyTensor);
        }
        if cache.layers.len() != self.blocks.len() {
            return Err(Error::InvalidConfig(format!(
                "KvCache has {} layers, expected {}",
                cache.layers.len(),
                self.blocks.len()
            )));
        }
        let seq_len = ids.len();
        let end_pos = cache.pos + seq_len;
        if end_pos > self.config.max_seq_len {
            return Err(Error::OutOfBounds {
                index: end_pos,
                len: self.config.max_seq_len,
            });
        }
        let tok = self.token_emb.forward_ids(ids, &[1, seq_len])?;
        let pos_ids: Vec<usize> = (cache.pos..end_pos).collect();
        let pos = self.pos_emb.forward_ids(&pos_ids, &[1, seq_len])?;
        let mut h = tok.add(&pos)?;

        for (block, layer_cache) in self.blocks.iter().zip(cache.layers.iter_mut()) {
            h = block.forward_with_cache(&h, layer_cache)?;
        }
        cache.pos = end_pos;
        h = self.ln_f.forward(&h)?;
        self.lm_head.forward(&h)
    }

    pub fn generate_cached(
        &mut self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        strategy: SamplingStrategy,
        seed: Option<u64>,
    ) -> Result<Vec<usize>> {
        if prompt_ids.is_empty() {
            return Err(Error::EmptyTensor);
        }
        self.eval();
        let mut rng = StdRng::seed_from_u64(seed.unwrap_or(42));
        let mut seq = prompt_ids.to_vec();
        let mut cache = KvCache::new(self.blocks.len());

        zenuro_autograd::no_grad(|| {
            let mut logits = self.forward_tokens_with_cache(prompt_ids, &mut cache)?;
            for _ in 0..max_new_tokens {
                let data = logits.data();
                let v_size = self.config.vocab_size;
                let t_len = data.shape()[1];
                let last_offset = (t_len - 1) * v_size;
                let last_logits = &data.as_slice()[last_offset..last_offset + v_size];
                let next_id = sample_next_token(last_logits, strategy, &mut rng)?;
                seq.push(next_id);
                if cache.pos < self.config.max_seq_len {
                    logits = self.forward_tokens_with_cache(&[next_id], &mut cache)?;
                }
            }
            Ok(seq)
        })
    }

    pub fn save_checkpoint<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let weights: Vec<(Vec<usize>, Vec<f64>)> = self
            .parameters()
            .into_iter()
            .map(|p| {
                let d = p.data();
                (d.shape().to_vec(), d.to_vec())
            })
            .collect();
        let ckpt = CheckpointData {
            config: self.config.clone(),
            weights,
        };
        let json = serde_json::to_string(&ckpt)
            .map_err(|e| Error::InvalidConfig(format!("failed to serialize checkpoint: {e}")))?;
        fs::write(path, json)
            .map_err(|e| Error::InvalidConfig(format!("failed to write checkpoint: {e}")))
    }

    pub fn load_checkpoint<P: AsRef<Path>>(path: P, device: Device) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .map_err(|e| Error::InvalidConfig(format!("failed to read checkpoint: {e}")))?;
        let ckpt: CheckpointData = serde_json::from_str(&raw)
            .map_err(|e| Error::InvalidConfig(format!("invalid checkpoint JSON: {e}")))?;
        let mut model = Self::new(ckpt.config)?;
        model.to(device)?;
        let params = model.parameters();
        if params.len() != ckpt.weights.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![params.len()],
                got: vec![ckpt.weights.len()],
            });
        }
        for (param, (shape, vals)) in params.into_iter().zip(ckpt.weights) {
            if param.shape() != shape {
                return Err(Error::ShapeMismatch {
                    expected: param.shape(),
                    got: shape,
                });
            }
            let t = Tensor::from_vec(vals, &shape)?.on(device)?;
            param.set_data(t)?;
        }
        Ok(model)
    }
}

impl Module for SmallLanguageModel {
    fn forward(&self, x: &Var) -> Result<Var> {
        let data = x.data();
        if data.ndim() != 2 {
            return Err(Error::ShapeMismatch {
                expected: vec![0, 0],
                got: data.shape().to_vec(),
            });
        }
        let (batch, seq_len) = (data.shape()[0], data.shape()[1]);
        let flat = data.as_slice();
        let batch_ids: Vec<Vec<usize>> = (0..batch)
            .map(|b| {
                flat[b * seq_len..(b + 1) * seq_len]
                    .iter()
                    .map(|&v| v as usize)
                    .collect()
            })
            .collect();
        self.forward_tokens(&batch_ids)
    }

    fn parameters(&self) -> Vec<Var> {
        let mut params = self.token_emb.parameters();
        params.extend(self.pos_emb.parameters());
        for block in &self.blocks {
            params.extend(block.parameters());
        }
        params.extend(self.ln_f.parameters());
        params.extend(self.lm_head.parameters());
        params
    }

    fn train(&mut self) {
        for block in &mut self.blocks {
            block.train();
        }
    }

    fn eval(&mut self) {
        for block in &mut self.blocks {
            block.eval();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zenuro_core::Tolerance;

    #[test]
    fn small_lm_forward_generate_and_checkpoint_roundtrip() {
        let cfg = TransformerConfig {
            vocab_size: 16,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            d_ff: 16,
            max_seq_len: 12,
            dropout: 0.0,
            seed: Some(42),
        };
        let mut model = SmallLanguageModel::new(cfg).unwrap();
        model.to(Device::Cpu).unwrap();

        let logits = model.forward_tokens(&[vec![1, 2, 3, 4]]).unwrap();
        assert_eq!(logits.shape(), &[1, 4, 16]);

        let gen = model
            .generate(&[1, 2], 4, SamplingStrategy::Greedy, Some(42))
            .unwrap();
        let gen_cached = model
            .generate_cached(&[1, 2], 4, SamplingStrategy::Greedy, Some(42))
            .unwrap();
        assert_eq!(gen.len(), 6);
        assert_eq!(gen, gen_cached);

        let tmp = std::env::temp_dir().join("zenuro_transformer_ckpt.json");
        model.save_checkpoint(&tmp).unwrap();
        let loaded = SmallLanguageModel::load_checkpoint(&tmp, Device::Cpu).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let logits2 = loaded.forward_tokens(&[vec![1, 2, 3, 4]]).unwrap();
        for (&a, &b) in logits
            .data()
            .as_slice()
            .iter()
            .zip(logits2.data().as_slice().iter())
        {
            assert!(Tolerance::F64_DEFAULT.is_close(a, b));
        }
    }

    #[test]
    fn small_lm_training_decreases_loss() {
        use zenuro_loss::cross_entropy_loss;
        use zenuro_optim::{Adam, Optimizer};
        use zenuro_tokenizer::{CharTokenizer, Tokenizer};

        let text = "abcabcabcabc";
        let tok = CharTokenizer::from_text(text);
        let ids = tok.encode(text).unwrap();
        let x_seq = ids[..ids.len() - 1].to_vec();
        let y_seq = ids[1..].to_vec();

        let cfg = TransformerConfig {
            vocab_size: tok.vocab_size(),
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            d_ff: 16,
            max_seq_len: x_seq.len(),
            dropout: 0.0,
            seed: Some(7),
        };
        let mut model = SmallLanguageModel::new(cfg).unwrap();
        model.to(Device::Cpu).unwrap();

        let mut opt = Adam::new(model.parameters(), 0.05);
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;

        for step in 0..40 {
            opt.zero_grad();
            let logits = model.forward_tokens(std::slice::from_ref(&x_seq)).unwrap();
            let flat = logits.reshape(&[x_seq.len(), tok.vocab_size()]).unwrap();
            let loss = cross_entropy_loss(&flat, &y_seq).unwrap();
            let lv = loss.item().unwrap();
            if step == 0 {
                first_loss = lv;
            }
            last_loss = lv;
            loss.backward().unwrap();
            opt.step().unwrap();
        }

        assert!(
            last_loss < first_loss * 0.25,
            "first={first_loss}, last={last_loss}"
        );
        let gen_ids = model
            .generate(&x_seq[..2], 4, SamplingStrategy::Greedy, Some(1))
            .unwrap();
        let decoded = tok.decode(&gen_ids).unwrap();
        assert_eq!(decoded, "abcabc");
    }
}
