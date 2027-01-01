# `zenuro-tokenizer`

**Path:** [`Zenuro/crates/zenuro-tokenizer`](../Zenuro/crates/zenuro-tokenizer)

`zenuro-tokenizer` provides character-level, byte-level, and BPE tokenizers behind a unified `Tokenizer` trait.

See [ADR 004: Tokenizer & BPE Strategy](./decisions/004-tokenizer-bpe.md).

## Dependencies

- `zenuro-core`, `serde`, `serde_json`, `tokenizers` (pure-Rust `fancy-regex` mode)

---

## Modules & Exports

- `traits` -> `Tokenizer` (`vocab_size`, `encode`, `decode`)
- `char_tokenizer` -> `CharTokenizer` (`from_text`, `unk_id`, `token_to_id`, `id_to_token`, `save`, `load`)
- `byte_tokenizer` -> `ByteTokenizer` (lossless 256-byte UTF-8 tokenizer)
- `bpe` -> `BpeTokenizer` (`train_from_text`, `from_file`, `save`)

---

## Usage Example

```rust
use zenuro_core::Result;
use zenuro_tokenizer::{ByteTokenizer, CharTokenizer, Tokenizer};

fn main() -> Result<()> {
    let char_tok = CharTokenizer::from_text("hello world");
    let ids = char_tok.encode("hello")?;
    assert_eq!(char_tok.decode(&ids)?, "hello");

    let byte_tok = ByteTokenizer::new();
    let b_ids = byte_tok.encode("Rust ML 🦀")?;
    assert_eq!(byte_tok.decode(&b_ids)?, "Rust ML 🦀");
    Ok(())
}
```
