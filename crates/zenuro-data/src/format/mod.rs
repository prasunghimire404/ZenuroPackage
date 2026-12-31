pub mod bmp_ppm;
pub mod csv;
pub mod edges;
pub mod external;
pub mod idx;
pub mod jsonl;
pub mod npy;
pub mod safetensors;
pub mod text;
pub mod wav;

use crate::decoded::DecodedData;
use crate::error::{DataError, DataResult};
use crate::limits::Limits;
use crate::source::DataSource;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatKind {
    Csv,
    Tsv,
    Npy,
    Idx,
    Text,
    Safetensors,
    Jsonl,
    Wav,
    Bmp,
    Ppm,
    Edges,
    Parquet,
}

pub trait FormatReader: Send + Sync {
    fn format_name(&self) -> &'static str;
    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData>;
}

pub fn detect_format(
    source: &DataSource,
    override_kind: Option<FormatKind>,
) -> DataResult<FormatKind> {
    if let Some(kind) = override_kind {
        return Ok(kind);
    }

    if let Some(ext) = source.extension() {
        let lower = ext.to_ascii_lowercase();
        if let Some(kind) = match lower.as_str() {
            "csv" => Some(FormatKind::Csv),
            "tsv" => Some(FormatKind::Tsv),
            "npy" => Some(FormatKind::Npy),
            "idx" | "idx1-ubyte" | "idx3-ubyte" => Some(FormatKind::Idx),
            "txt" | "corpus" => Some(FormatKind::Text),
            "safetensors" => Some(FormatKind::Safetensors),
            "jsonl" | "ndjson" => Some(FormatKind::Jsonl),
            "wav" => Some(FormatKind::Wav),
            "bmp" => Some(FormatKind::Bmp),
            "ppm" | "pgm" => Some(FormatKind::Ppm),
            "edges" | "edgelist" => Some(FormatKind::Edges),
            "parquet" => Some(FormatKind::Parquet),
            _ => None,
        } {
            return Ok(kind);
        }
    }

    let head = match source {
        DataSource::Bytes { data, .. } => data[..data.len().min(64)].to_vec(),
        DataSource::File(path) => {
            use std::io::Read;
            let mut file = std::fs::File::open(path)?;
            let mut buf = vec![0u8; 64];
            let n = file.read(&mut buf)?;
            buf.truncate(n);
            buf
        }
    };

    if head.starts_with(b"\x93NUMPY") {
        return Ok(FormatKind::Npy);
    }
    if head.starts_with(b"PAR1") {
        return Ok(FormatKind::Parquet);
    }
    if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        return Ok(FormatKind::Wav);
    }
    if head.starts_with(b"BM") {
        return Ok(FormatKind::Bmp);
    }
    if head.starts_with(b"P2")
        || head.starts_with(b"P3")
        || head.starts_with(b"P5")
        || head.starts_with(b"P6")
    {
        return Ok(FormatKind::Ppm);
    }
    if head.len() >= 4
        && head[0] == 0
        && head[1] == 0
        && matches!(head[2], 0x08 | 0x09 | 0x0B | 0x0C | 0x0D | 0x0E)
    {
        return Ok(FormatKind::Idx);
    }
    if head.len() >= 9 && head[8] == b'{' {
        return Ok(FormatKind::Safetensors);
    }

    Err(DataError::Unsupported {
        format: "auto",
        feature: format!("could not detect format for '{}'", source.name()),
    })
}

pub struct FormatRegistry {
    readers: HashMap<FormatKind, Box<dyn FormatReader>>,
}

impl Default for FormatRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl FormatRegistry {
    pub fn new() -> Self {
        Self {
            readers: HashMap::new(),
        }
    }

    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.register(FormatKind::Csv, Box::new(csv::CsvReader::csv()));
        reg.register(FormatKind::Tsv, Box::new(csv::CsvReader::tsv()));
        reg.register(FormatKind::Npy, Box::new(npy::NpyReader::new()));
        reg.register(FormatKind::Idx, Box::new(idx::IdxReader::new()));
        reg.register(FormatKind::Text, Box::new(text::TextReader::new()));
        reg.register(
            FormatKind::Safetensors,
            Box::new(safetensors::SafetensorsReader::new()),
        );
        reg.register(FormatKind::Jsonl, Box::new(jsonl::JsonlReader::new()));
        reg.register(FormatKind::Wav, Box::new(wav::WavReader::new()));
        reg.register(FormatKind::Bmp, Box::new(bmp_ppm::BmpPpmReader::new()));
        reg.register(FormatKind::Ppm, Box::new(bmp_ppm::BmpPpmReader::new()));
        reg.register(
            FormatKind::Edges,
            Box::new(edges::EdgeListReader::default()),
        );
        #[cfg(feature = "external-parquet")]
        reg.register(
            FormatKind::Parquet,
            Box::new(external::ParquetReader::new()),
        );
        reg
    }

    pub fn register(&mut self, kind: FormatKind, reader: Box<dyn FormatReader>) {
        self.readers.insert(kind, reader);
    }

    pub fn get(&self, kind: FormatKind) -> DataResult<&dyn FormatReader> {
        self.readers
            .get(&kind)
            .map(AsRef::as_ref)
            .ok_or_else(|| DataError::Unsupported {
                format: "registry",
                feature: format!("no reader registered for {kind:?}"),
            })
    }

    pub fn read(
        &self,
        source: &DataSource,
        override_kind: Option<FormatKind>,
        limits: &Limits,
    ) -> DataResult<DecodedData> {
        let kind = detect_format(source, override_kind)?;
        let reader = self.get(kind)?;
        reader.read(source, limits)
    }
}
