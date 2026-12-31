use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::hint::black_box;
use zenuro_data::format::csv::CsvReader;
use zenuro_data::format::npy::{encode_npy, NpyReader};
use zenuro_data::limits::Limits;
use zenuro_data::{ArrayBuffer, ArrayDType, ArrayData};

fn build_large_csv(rows: usize) -> Vec<u8> {
    let mut s = String::from("a,b,c,d,label\n");
    for i in 0..rows {
        let f = (i as f64) * 0.01;
        s.push_str(&format!(
            "{f},{:.2},{:.2},\"row_{i}\",{}\n",
            f * 2.0,
            f + 1.0,
            i % 2
        ));
    }
    s.into_bytes()
}

fn bench_csv_and_npy(c: &mut Criterion) {
    let csv_bytes = build_large_csv(5_000);
    let limits = Limits::default();

    let mut group = c.benchmark_group("csv_5k_rows");
    group.bench_function(BenchmarkId::new("zenuro_own_csv", 5_000), |b| {
        let reader = CsvReader::csv();
        b.iter(|| {
            let table = reader.parse_table(black_box(&csv_bytes), &limits).unwrap();
            black_box(table.num_rows())
        });
    });

    #[cfg(feature = "external-csv")]
    group.bench_function(BenchmarkId::new("external_csv_crate", 5_000), |b| {
        b.iter(|| {
            let mut rdr = csv::Reader::from_reader(black_box(csv_bytes.as_slice()));
            let count = rdr.records().count();
            black_box(count)
        });
    });
    group.finish();

    let npy_arr = ArrayData {
        dtype: ArrayDType::F32,
        shape: vec![512, 512],
        fortran_order: false,
        data: ArrayBuffer::F32(vec![1.25f32; 512 * 512]),
    };
    let npy_bytes = encode_npy(&npy_arr).unwrap();
    c.bench_function("npy_512x512_f32", |b| {
        let reader = NpyReader::new();
        b.iter(|| {
            let decoded = reader.parse(black_box(&npy_bytes), &limits).unwrap();
            black_box(decoded.shape.len())
        });
    });
}

criterion_group!(benches, bench_csv_and_npy);
criterion_main!(benches);
