use crate::error::{DataError, DataResult};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl Cell {
    pub fn as_f64(&self) -> DataResult<f64> {
        match self {
            Self::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Self::Int(v) => Ok(*v as f64),
            Self::Float(v) => Ok(*v),
            Self::Null => Ok(f64::NAN),
            Self::Text(s) => s.trim().parse::<f64>().map_err(|_| DataError::Parse {
                format: "table",
                offset: None,
                message: format!("cannot parse cell '{s}' as f64"),
            }),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<Cell>>,
}

impl Table {
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    pub fn num_cols(&self) -> usize {
        self.headers.len()
    }

    pub fn column_as_f64(&self, col_idx: usize) -> DataResult<Vec<f64>> {
        if col_idx >= self.headers.len() {
            return Err(DataError::ShapeMismatch {
                expected: vec![self.headers.len()],
                got: vec![col_idx + 1],
            });
        }
        self.rows.iter().map(|r| r[col_idx].as_f64()).collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayDType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    Bool,
}

impl ArrayDType {
    pub fn byte_width(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ArrayBuffer {
    U8(Vec<u8>),
    I8(Vec<i8>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Raw { dtype: ArrayDType, bytes: Vec<u8> },
}

impl ArrayBuffer {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Raw { dtype, bytes } => bytes.len() / dtype.byte_width().max(1),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f64_vec(&self) -> DataResult<Vec<f64>> {
        match self {
            Self::U8(v) => Ok(v.iter().map(|&x| f64::from(x)).collect()),
            Self::I8(v) => Ok(v.iter().map(|&x| f64::from(x)).collect()),
            Self::I32(v) => Ok(v.iter().map(|&x| f64::from(x)).collect()),
            Self::I64(v) => Ok(v.iter().map(|&x| x as f64).collect()),
            Self::F32(v) => Ok(v.iter().map(|&x| f64::from(x)).collect()),
            Self::F64(v) => Ok(v.clone()),
            Self::Raw { dtype, bytes } => match dtype {
                ArrayDType::U8 => Ok(bytes.iter().map(|&x| f64::from(x)).collect()),
                ArrayDType::I8 => Ok(bytes.iter().map(|&x| f64::from(x as i8)).collect()),
                ArrayDType::Bool => Ok(bytes
                    .iter()
                    .map(|&x| if x != 0 { 1.0 } else { 0.0 })
                    .collect()),
                ArrayDType::U16 => Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(u16::from_le_bytes(b)))
                    .collect()),
                ArrayDType::I16 => Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(i16::from_le_bytes(b)))
                    .collect()),
                ArrayDType::U32 => Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(u32::from_le_bytes(b)))
                    .collect()),
                ArrayDType::I32 => Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(i32::from_le_bytes(b)))
                    .collect()),
                ArrayDType::U64 => Ok(bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| u64::from_le_bytes(b) as f64)
                    .collect()),
                ArrayDType::I64 => Ok(bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| i64::from_le_bytes(b) as f64)
                    .collect()),
                ArrayDType::F32 => Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(f32::from_le_bytes(b)))
                    .collect()),
                ArrayDType::F64 => Ok(bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_le_bytes)
                    .collect()),
                ArrayDType::BF16 => Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| {
                        let bits = u32::from(u16::from_le_bytes(b)) << 16;
                        f64::from(f32::from_bits(bits))
                    })
                    .collect()),
                ArrayDType::F16 => Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|b| f64::from(f16_to_f32(u16::from_le_bytes(b))))
                    .collect()),
            },
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArrayData {
    pub dtype: ArrayDType,
    pub shape: Vec<usize>,
    pub fortran_order: bool,
    pub data: ArrayBuffer,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorMap {
    pub tensors: BTreeMap<String, ArrayData>,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    pub num_nodes: usize,
    pub directed: bool,
    pub edges: Vec<(usize, usize, f64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextData {
    pub content: String,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonRecords {
    pub records: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DecodedData {
    Table(Table),
    Array(ArrayData),
    TensorMap(TensorMap),
    Audio(Audio),
    Image(Image),
    Graph(Graph),
    Text(TextData),
    JsonRecords(JsonRecords),
}
