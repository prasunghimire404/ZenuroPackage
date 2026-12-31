use rand::rngs::StdRng;
use rand::SeedableRng;
use zenuro::prelude::*;

fn main() -> Result<()> {
    let corpus = "to be or not to be that is the question ";
    let tok = CharTokenizer::from_text(corpus);
    let ids = tok.encode(corpus)?;

    let ctx = 4;
    let mut x_rows = Vec::new();
    let mut y_targets = Vec::new();
    for i in 0..(ids.len() - ctx) {
        x_rows.push(ids[i..i + ctx].to_vec());
        y_targets.push(ids[i + ctx]);
    }

    let d_emb = 8;
    let mut emb = Embedding::with_seed(tok.vocab_size(), d_emb, 11)?;
    let mut head = Sequential::new()
        .add(Linear::with_seed(ctx * d_emb, 24, 12)?)
        .add(Tanh)
        .add(Linear::with_seed(24, tok.vocab_size(), 13)?);
    emb.to(Device::Cpu)?;
    head.to(Device::Cpu)?;

    let mut params = emb.parameters();
    params.extend(head.parameters());
    let mut opt = Adam::new(params, 0.03);

    for epoch in 1..=150 {
        opt.zero_grad();
        let flat_x: Vec<usize> = x_rows.iter().flatten().copied().collect();
        let e = emb.forward_ids(&flat_x, &[x_rows.len(), ctx])?;
        let flat_e = e.reshape(&[x_rows.len(), ctx * d_emb])?;
        let logits = head.forward(&flat_e)?;
        let loss = cross_entropy_loss(&logits, &y_targets)?;
        if epoch == 1 || epoch % 50 == 0 {
            println!("epoch {:>3}/150 | loss={:.4}", epoch, loss.item()?);
        }
        loss.backward()?;
        opt.step()?;
    }

    let mut seq = tok.encode("to b")?;
    let mut rng = StdRng::seed_from_u64(42);
    no_grad(|| -> Result<()> {
        for _ in 0..20 {
            let start = seq.len() - ctx;
            let e = emb.forward_ids(&seq[start..], &[1, ctx])?;
            let logits = head.forward(&e.reshape(&[1, ctx * d_emb])?)?;
            let next = sample_next_token(
                logits.data().as_slice(),
                SamplingStrategy::Temperature(0.7),
                &mut rng,
            )?;
            seq.push(next);
        }
        Ok(())
    })?;

    println!("Sampled text: {:?}", tok.decode(&seq)?);
    Ok(())
}
