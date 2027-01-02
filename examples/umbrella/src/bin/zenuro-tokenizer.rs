use zenuro::prelude::*;

fn main() -> Result<()> {
    let tokenizer = CharTokenizer::from_text("hello world");
    let ids = tokenizer.encode("hello")?;
    println!("{ids:?} -> {}", tokenizer.decode(&ids)?);
    Ok(())
}
