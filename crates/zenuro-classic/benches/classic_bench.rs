use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use zenuro_classic::{Clusterer, KMeans, LinearRegression, LinearSolver, Regressor};
use zenuro_tensor::Tensor;

fn bench_classic_models(c: &mut Criterion) {
    let n = 256usize;
    let d = 8usize;
    let x = Tensor::randn(&[n, d], Some(17));
    let mut y_vals = Vec::with_capacity(n);
    for r in 0..n {
        let mut s = 0.25;
        for col in 0..d {
            s += (col as f64 + 1.0) * 0.1 * x.get(&[r, col]).unwrap();
        }
        y_vals.push(s);
    }
    let y = Tensor::from_slice(&y_vals, &[n]).unwrap();

    let mut group = c.benchmark_group("classic_ml");
    group.bench_function("linear_regression_closed_form_256x8", |b| {
        b.iter(|| {
            let mut lr = LinearRegression::new(LinearSolver::ClosedForm { ridge: 1e-8 });
            lr.fit(black_box(&x), black_box(&y)).unwrap();
            let pred = lr.predict(&x).unwrap();
            black_box(pred.numel())
        });
    });
    group.bench_function("kmeans_k4_256x8", |b| {
        b.iter(|| {
            let mut km = KMeans::new(4).unwrap().max_iter(15).seed(9);
            km.fit(black_box(&x)).unwrap();
            let labels = km.predict(&x).unwrap();
            black_box(labels.len())
        });
    });
    group.finish();
}

criterion_group!(benches, bench_classic_models);
criterion_main!(benches);
