# `zenuro-nlp`

**Path:** [`Zenuro/crates/zenuro-nlp`](../Zenuro/crates/zenuro-nlp)

High-level text batching, padding, and autoregressive generation pipelines combining `zenuro-tokenizer` and `zenuro-transformer`.

## Exports
- `encode_padded_batch(tokenizer, texts, pad_id, max_len, device) -> Result<Tensor>`
- `TextPipeline::new(tokenizer, pad_id)` (`encode_batch`, `decode`)
- `TextGenerator::new(model, tokenizer)` (`generate(prompt, max_new_tokens, strategy, seed)`)
