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
