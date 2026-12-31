use zenuro::prelude::*;

fn main() -> Result<()> {
    let train_text = "zenuro builds tensors and transformers in pure rust. ";
    let val_text = "zenuro builds tensors in rust. ";
    let tok = CharTokenizer::from_text(train_text);

    let train_ids = tok.encode(train_text)?;
    let val_ids = tok.encode(val_text)?;
    let x_train = train_ids[..train_ids.len() - 1].to_vec();
    let y_train = train_ids[1..].to_vec();
    let x_val = val_ids[..val_ids.len() - 1].to_vec();
    let y_val = val_ids[1..].to_vec();

    let cfg = TransformerConfig {
        vocab_size: tok.vocab_size(),
        d_model: 16,
        n_heads: 2,
        n_layers: 1,
        d_ff: 32,
        max_seq_len: 64,
        dropout: 0.0,
        seed: Some(42),
    };
    let mut model = SmallLanguageModel::new(cfg)?;
    model.to(Device::Cpu)?;

    let mut opt = Adam::new(model.parameters(), 0.03);
    for epoch in 1..=80 {
        model.train();
        opt.zero_grad();
        let logits = model.forward_tokens(std::slice::from_ref(&x_train))?;
        let flat = logits.reshape(&[x_train.len(), tok.vocab_size()])?;
        let loss = cross_entropy_loss(&flat, &y_train)?;
        let train_loss = loss.item()?;
        loss.backward()?;
        opt.step()?;

        if epoch == 1 || epoch % 20 == 0 {
            model.eval();
            let val_loss = no_grad(|| -> Result<f64> {
                let v_logits = model.forward_tokens(std::slice::from_ref(&x_val))?;
                let v_flat = v_logits.reshape(&[x_val.len(), tok.vocab_size()])?;
                cross_entropy_loss(&v_flat, &y_val)?.item()
            })?;
            println!("epoch {epoch:>2}/80 | train_loss={train_loss:.4} | val_loss={val_loss:.4}");
        }
    }

    let ckpt_path = std::env::temp_dir().join("zenuro_small_transformer_ckpt.json");
    model.save_checkpoint(&ckpt_path)?;
    let mut reloaded = SmallLanguageModel::load_checkpoint(&ckpt_path, Device::Cpu)?;
    let _ = std::fs::remove_file(&ckpt_path);

    let prompt = tok.encode("zenuro ")?;
    let generated = reloaded.generate(&prompt, 24, SamplingStrategy::Greedy, Some(42))?;
    println!("Generated: {:?}", tok.decode(&generated)?);
    Ok(())
}
