use proptest::prelude::*;
use std::collections::BTreeMap;
use std::path::PathBuf;
use zenuro_data::format::bmp_ppm::{encode_bmp_24, encode_ppm_p6, BmpPpmReader};
use zenuro_data::format::csv::CsvReader;
use zenuro_data::format::edges::EdgeListReader;
use zenuro_data::format::idx::{encode_idx, IdxReader};
use zenuro_data::format::jsonl::JsonlReader;
use zenuro_data::format::npy::{encode_npy, NpyReader};
use zenuro_data::format::safetensors::{encode_safetensors, SafetensorsReader};
use zenuro_data::format::wav::{encode_wav_pcm16, WavReader};
use zenuro_data::{
    detect_format, ArrayBuffer, ArrayDType, ArrayData, Cell, DataError, DataSource, DecodedData,
    FormatKind, FormatRegistry, Image, Limits,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[test]
fn fixtures_decode_via_registry_and_detection() {
    let reg = FormatRegistry::with_builtins();
    let limits = Limits::default();

    let csv_dec = reg
        .read(
            &DataSource::from_path(fixture_path("sample.csv")),
            None,
            &limits,
        )
        .unwrap();
    match csv_dec {
        DecodedData::Table(t) => {
            assert_eq!(t.headers, vec!["x1", "x2", "label", "active", "note"]);
            assert_eq!(t.num_rows(), 4);
            assert_eq!(t.rows[1][4], Cell::Text("top \"left\"".into()));
            assert_eq!(t.rows[2][4], Cell::Text("bottom,right".into()));
            assert_eq!(t.rows[3][4], Cell::Null);
        }
        other => panic!("unexpected decoded variant: {other:?}"),
    }

    let tsv_dec = reg
        .read(
            &DataSource::from_path(fixture_path("sample.tsv")),
            None,
            &limits,
        )
        .unwrap();
    match tsv_dec {
        DecodedData::Table(t) => {
            assert_eq!(t.num_rows(), 2);
            assert_eq!(t.rows[0][1], Cell::Float(0.25));
        }
        other => panic!("unexpected tsv variant: {other:?}"),
    }

    let txt_dec = reg
        .read(
            &DataSource::from_path(fixture_path("sample.txt")),
            None,
            &limits,
        )
        .unwrap();
    match txt_dec {
        DecodedData::Text(t) => assert_eq!(t.lines.len(), 2),
        other => panic!("unexpected text variant: {other:?}"),
    }

    let npy_bytes = std::fs::read(fixture_path("sample.npy")).unwrap();
    assert_eq!(
        detect_format(&DataSource::from_bytes("no_ext", npy_bytes), None).unwrap(),
        FormatKind::Npy
    );
    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.npy")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Array(a) => {
            assert_eq!(a.shape, vec![2, 2]);
            assert_eq!(a.data.as_f64_vec().unwrap(), vec![1.0, 2.5, -3.0, 4.0]);
        }
        other => panic!("unexpected npy variant: {other:?}"),
    }

    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.idx3-ubyte")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Array(a) => {
            assert_eq!(a.shape, vec![2, 2, 2]);
            assert_eq!(a.dtype, ArrayDType::U8);
            assert_eq!(
                a.data.as_f64_vec().unwrap(),
                vec![0.0, 64.0, 128.0, 255.0, 10.0, 20.0, 30.0, 40.0]
            );
        }
        other => panic!("unexpected idx variant: {other:?}"),
    }

    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.safetensors")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::TensorMap(tm) => {
            assert_eq!(tm.metadata.get("author").map(String::as_str), Some("zenuro"));
            let w = tm.tensors.get("w").unwrap();
            assert_eq!(w.shape, vec![2, 2]);
            assert_eq!(w.data.as_f64_vec().unwrap(), vec![0.5, 1.5, 2.5, 3.5]);
        }
        other => panic!("unexpected safetensors variant: {other:?}"),
    }

    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.wav")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Audio(aud) => {
            assert_eq!(aud.sample_rate, 8000);
            assert_eq!(aud.channels, 1);
            assert_eq!(aud.samples.len(), 4);
            assert!((aud.samples[1] - 16383.0 / 32768.0).abs() < 1e-5);
        }
        other => panic!("unexpected wav variant: {other:?}"),
    }

    let ppm = match reg
        .read(
            &DataSource::from_path(fixture_path("sample.ppm")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Image(img) => img,
        other => panic!("unexpected ppm variant: {other:?}"),
    };
    let bmp = match reg
        .read(
            &DataSource::from_path(fixture_path("sample.bmp")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Image(img) => img,
        other => panic!("unexpected bmp variant: {other:?}"),
    };
    assert_eq!(ppm, bmp);

    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.edges")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Graph(g) => {
            assert_eq!(g.num_nodes, 3);
            assert_eq!(g.edges, vec![(0, 1, 0.5), (1, 2, 1.25), (2, 0, 1.0)]);
        }
        other => panic!("unexpected graph variant: {other:?}"),
    }

    match reg
        .read(
            &DataSource::from_path(fixture_path("sample.jsonl")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::JsonRecords(jr) => assert_eq!(jr.records.len(), 3),
        other => panic!("unexpected jsonl variant: {other:?}"),
    }
}

#[cfg(feature = "external-csv")]
#[test]
fn csv_matches_external_csv_crate_oracle() {
    let bytes = std::fs::read(fixture_path("sample.csv")).unwrap();
    let own = CsvReader::csv().parse_raw_records(&bytes).unwrap();

    let mut oracle_rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_reader(bytes.as_slice());
    let oracle: Vec<Vec<String>> = oracle_rdr
        .records()
        .map(|r| r.unwrap().iter().map(ToString::to_string).collect())
        .collect();

    assert_eq!(own, oracle);
}

#[cfg(feature = "safetensors-oracle")]
#[test]
fn safetensors_matches_safetensors_crate_oracle() {
    let bytes = std::fs::read(fixture_path("sample.safetensors")).unwrap();
    let own = SafetensorsReader::new()
        .parse(&bytes, &Limits::default())
        .unwrap();
    let oracle = safetensors::SafeTensors::deserialize(&bytes).unwrap();

    assert_eq!(own.tensors.len(), oracle.names().len());
    for name in oracle.names() {
        let view = oracle.tensor(name).unwrap();
        let arr = own.tensors.get(name).unwrap();
        assert_eq!(arr.shape, view.shape());
        let own_f32: Vec<f32> = arr
            .data
            .as_f64_vec()
            .unwrap()
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let oracle_f32: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        assert_eq!(own_f32, oracle_f32);
    }
}

#[test]
fn limits_enforced_before_allocation_on_adversarial_headers() {
    let strict = Limits::new()
        .with_max_dims(2)
        .with_max_elements(64)
        .with_max_header_bytes(32)
        .with_max_alloc_bytes(256);

    // Crafted IDX claiming 1000x1000 (1_000_000 elements) in 12 bytes
    let idx_bomb = [0u8, 0, 0x08, 2, 0, 0, 0x03, 0xE8, 0, 0, 0x03, 0xE8];
    let err = IdxReader::new().parse(&idx_bomb, &strict).unwrap_err();
    assert!(matches!(err, DataError::LimitExceeded { .. }));

    // Crafted Safetensors claiming huge 1MB header
    let mut st_bomb = Vec::new();
    st_bomb.extend_from_slice(&(1024u64 * 1024u64).to_le_bytes());
    st_bomb.extend_from_slice(b"{}");
    let err = SafetensorsReader::new()
        .parse(&st_bomb, &strict)
        .unwrap_err();
    assert!(matches!(err, DataError::LimitExceeded { .. }));

    // Crafted Safetensors overlapping tensor offsets
    let hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
    let mut overlap = Vec::new();
    overlap.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    overlap.extend_from_slice(hdr.as_bytes());
    overlap.extend_from_slice(&[0u8; 16]);
    let err = SafetensorsReader::new()
        .parse(&overlap, &Limits::default())
        .unwrap_err();
    assert!(matches!(err, DataError::Parse { .. }));
}

#[cfg(feature = "tensor")]
#[test]
fn transforms_and_datasets_integrate_with_tensors() {
    use zenuro_data::{
        array_to_tensor, audio_to_tensor, graph_to_adjacency_tensor, image_to_tensor, DataLoader,
        Dataset, IterableDataset, JsonlIterableDataset, ScaleOffset, TableDataset, Transform,
    };

    let limits = Limits::default();
    let reg = FormatRegistry::with_builtins();

    let table = match reg
        .read(
            &DataSource::from_path(fixture_path("sample.csv")),
            None,
            &limits,
        )
        .unwrap()
    {
        DecodedData::Table(t) => t,
        _ => unreachable!(),
    };
    let ds = TableDataset::from_table(&table, &[0, 1], &[2]).unwrap();
    assert_eq!(ds.len(), 4);
    let loader = DataLoader::new(&ds, 2).shuffle(false);
    let batches: Vec<_> = loader.iter().collect();
    assert_eq!(batches.len(), 2);

    let jsonl_ds =
        JsonlIterableDataset::new(DataSource::from_path(fixture_path("sample.jsonl")), limits);
    let streamed: Vec<_> = jsonl_ds.stream().unwrap().map(Result::unwrap).collect();
    assert_eq!(streamed.len(), 3);

    if let DecodedData::Array(arr) = reg
        .read(
            &DataSource::from_path(fixture_path("sample.npy")),
            None,
            &limits,
        )
        .unwrap()
    {
        let t = array_to_tensor(&arr).unwrap();
        assert_eq!(t.shape(), &[2, 2]);
    }

    if let DecodedData::Audio(aud) = reg
        .read(
            &DataSource::from_path(fixture_path("sample.wav")),
            None,
            &limits,
        )
        .unwrap()
    {
        let t = audio_to_tensor(&aud).unwrap();
        assert_eq!(t.shape(), &[4]);
    }

    if let DecodedData::Image(img) = reg
        .read(
            &DataSource::from_path(fixture_path("sample.ppm")),
            None,
            &limits,
        )
        .unwrap()
    {
        let t = image_to_tensor(&img, false, true).unwrap();
        assert_eq!(t.shape(), &[3, 2, 2]);
        let scaled = ScaleOffset::unit_u8().apply(t).unwrap();
        assert!((scaled.as_slice()[0] - 1.0).abs() < 1e-12);
    }

    if let DecodedData::Graph(g) = reg
        .read(
            &DataSource::from_path(fixture_path("sample.edges")),
            None,
            &limits,
        )
        .unwrap()
    {
        let adj = graph_to_adjacency_tensor(&g).unwrap();
        assert_eq!(adj.shape(), &[3, 3]);
    }
}

#[cfg(feature = "external-parquet")]
#[test]
fn parquet_reader_matches_dataframe_fixture() {
    use zenuro_data::{Column, DataFrame};
    let df = DataFrame::from_columns(
        vec!["x".into(), "y".into()],
        vec![Column::Float(vec![1.5, 2.5]), Column::Int(vec![10, 20])],
        "mem",
        "mem",
    )
    .unwrap();
    let tmp = std::env::temp_dir().join("zenuro_data_format_reader.parquet");
    df.to_parquet(&tmp).unwrap();

    let reg = FormatRegistry::with_builtins();
    let decoded = reg
        .read(&DataSource::from_path(&tmp), None, &Limits::default())
        .unwrap();
    let _ = std::fs::remove_file(&tmp);

    match decoded {
        DecodedData::Table(t) => {
            assert_eq!(t.headers, vec!["x", "y"]);
            assert_eq!(t.rows[1][1], Cell::Int(20));
        }
        other => panic!("unexpected parquet variant: {other:?}"),
    }
}

proptest! {
    #[test]
    fn npy_roundtrip_proptest(
        rows in 1usize..12,
        cols in 1usize..12,
        vals in proptest::collection::vec(-1000i32..1000i32, 1..144)
    ) {
        let len = (rows * cols).min(vals.len());
        let used_rows = 1usize.max(len / cols);
        let used_len = used_rows * cols;
        if used_len > vals.len() {
            return Ok(());
        }
        let arr = ArrayData {
            dtype: ArrayDType::I32,
            shape: vec![used_rows, cols],
            fortran_order: false,
            data: ArrayBuffer::I32(vals[..used_len].to_vec()),
        };
        let encoded = encode_npy(&arr).unwrap();
        let decoded = NpyReader::new().parse(&encoded, &Limits::default()).unwrap();
        prop_assert_eq!(decoded.shape, vec![used_rows, cols]);
        prop_assert_eq!(decoded.data, ArrayBuffer::I32(vals[..used_len].to_vec()));
    }

    #[test]
    fn idx_and_safetensors_roundtrip_proptest(
        data in proptest::collection::vec(0u8..=255u8, 1..64)
    ) {
        let arr = ArrayData {
            dtype: ArrayDType::U8,
            shape: vec![data.len()],
            fortran_order: false,
            data: ArrayBuffer::U8(data.clone()),
        };
        let idx_bytes = encode_idx(&arr).unwrap();
        let idx_out = IdxReader::new().parse(&idx_bytes, &Limits::default()).unwrap();
        prop_assert_eq!(idx_out.data, ArrayBuffer::U8(data.clone()));

        let mut map = BTreeMap::new();
        map.insert("tensor".to_string(), arr);
        let st_bytes = encode_safetensors(&map, &BTreeMap::new()).unwrap();
        let st_out = SafetensorsReader::new().parse(&st_bytes, &Limits::default()).unwrap();
        prop_assert_eq!(st_out.tensors["tensor"].data.clone(), ArrayBuffer::U8(data));
    }

    #[test]
    fn wav_and_image_roundtrip_proptest(
        w in 1usize..8,
        h in 1usize..8,
        pixels in proptest::collection::vec(0u8..=255u8, 3..192)
    ) {
        let needed = w * h * 3;
        if pixels.len() >= needed {
            let img = Image {
                width: w,
                height: h,
                channels: 3,
                pixels: pixels[..needed].to_vec(),
            };
            let ppm = encode_ppm_p6(&img).unwrap();
            let bmp = encode_bmp_24(&img).unwrap();
            let rdr = BmpPpmReader::new();
            prop_assert_eq!(rdr.parse(&ppm, &Limits::default()).unwrap(), img.clone());
            prop_assert_eq!(rdr.parse(&bmp, &Limits::default()).unwrap(), img);
        }

        let wav = encode_wav_pcm16(16000, 1, &[0.0, 0.5, -0.5]).unwrap();
        let aud = WavReader::new().parse(&wav, &Limits::default()).unwrap();
        prop_assert_eq!(aud.samples.len(), 3);
    }

    #[test]
    fn malformed_bytes_never_panic(noise in proptest::collection::vec(any::<u8>(), 0..256)) {
        let limits = Limits::default();
        let _ = CsvReader::csv().parse_raw_records(&noise);
        let _ = NpyReader::new().parse(&noise, &limits);
        let _ = IdxReader::new().parse(&noise, &limits);
        let _ = SafetensorsReader::new().parse(&noise, &limits);
        let _ = WavReader::new().parse(&noise, &limits);
        let _ = BmpPpmReader::new().parse(&noise, &limits);
        let _ = EdgeListReader::default().parse(&noise, &limits);
        let _ = JsonlReader::new().parse(&noise, &limits);
    }
}
