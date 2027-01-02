use zenuro_tokenizer::{CharTokenizer, Tokenizer};

fn main() -> zenuro_core::Result<()> {
    let tokenizer = CharTokenizer::from_text("hello world");
    let ids = tokenizer.encode("hello")?;
    println!("{ids:?} -> {}", tokenizer.decode(&ids)?);
    Ok(())
}
