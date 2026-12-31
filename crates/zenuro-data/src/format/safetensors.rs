use crate::decoded::{ArrayBuffer, ArrayDType, ArrayData, DecodedData, TensorMap};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Default)]
pub struct SafetensorsReader;

#[derive(Debug, Deserialize, Serialize)]
struct StTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl SafetensorsReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<TensorMap> {
        if bytes.len() < 8 {
            return Err(DataError::Parse {
                format: "safetensors",
                offset: Some(0),
                message: "file shorter than 8-byte header length".into(),
            });
        }
        let header_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let header_len = usize::try_from(header_len_u64).map_err(|_| DataError::LimitExceeded {
            limit: "max_header_bytes",
            max: limits.max_header_bytes,
            actual: usize::MAX,
        })?;
        limits.check_header_len(header_len)?;

        let data_start = 8usize
            .checked_add(header_len)
            .ok_or(DataError::LimitExceeded {
                limit: "max_header_bytes",
                max: limits.max_header_bytes,
                actual: usize::MAX,
            })?;
        if data_start > bytes.len() {
            return Err(DataError::Parse {
                format: "safetensors",
                offset: Some(8),
                message: "JSON header extends past end of file".into(),
            });
        }

        let header_str =
            std::str::from_utf8(&bytes[8..data_start]).map_err(|e| DataError::Parse {
                format: "safetensors",
                offset: Some(8 + e.valid_up_to()),
                message: format!("invalid UTF-8 header: {e}"),
            })?;

        let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_str(header_str)
            .map_err(|e| DataError::Parse {
                format: "safetensors",
                offset: Some(8),
                message: format!("invalid JSON header: {e}"),
            })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut total_alloc: usize = 0;
        let buffer_len = bytes.len() - data_start;

        for (name, val) in raw_map {
            if name == "__metadata__" {
                let meta_obj = val.as_object().ok_or_else(|| DataError::Parse {
                    format: "safetensors",
                    offset: Some(8),
                    message: "__metadata__ must be a JSON string map".into(),
                })?;
                for (k, v) in meta_obj {
                    let s = v.as_str().ok_or_else(|| DataError::Parse {
                        format: "safetensors",
                        offset: Some(8),
                        message: format!("__metadata__['{k}'] must be a string"),
                    })?;
                    metadata.insert(k.clone(), s.to_string());
                }
                continue;
            }

            let entry: StTensorEntry =
                serde_json::from_value(val).map_err(|e| DataError::Parse {
                    format: "safetensors",
                    offset: Some(8),
                    message: format!("invalid tensor header for '{name}': {e}"),
                })?;

            let dtype = parse_st_dtype(&entry.dtype)?;
            let (_elems, expected_bytes) =
                limits.check_elems_alloc(&entry.shape, dtype.byte_width())?;
            let [start, end] = entry.data_offsets;
            if start > end || end > buffer_len {
                return Err(DataError::Parse {
                    format: "safetensors",
                    offset: Some(data_start),
                    message: format!(
                        "tensor '{name}' offsets [{start}, {end}] exceed payload length {buffer_len}"
                    ),
                });
            }
            if end - start != expected_bytes {
                return Err(DataError::Parse {
                    format: "safetensors",
                    offset: Some(data_start + start),
                    message: format!(
                        "tensor '{name}' byte size {} does not match shape {:?} ({expected_bytes} bytes)",
                        end - start,
                        entry.shape
                    ),
                });
            }

            total_alloc =
                total_alloc
                    .checked_add(expected_bytes)
                    .ok_or(DataError::LimitExceeded {
                        limit: "max_alloc_bytes",
                        max: limits.max_alloc_bytes,
                        actual: usize::MAX,
                    })?;
            limits.check_alloc(total_alloc)?;
            spans.push((start, end));

            let raw_slice = &bytes[data_start + start..data_start + end];
            let buf = decode_st_buffer(dtype, raw_slice);
            tensors.insert(
                name,
                ArrayData {
                    dtype,
                    shape: entry.shape,
                    fortran_order: false,
                    data: buf,
                },
            );
        }

        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(DataError::Parse {
                    format: "safetensors",
                    offset: Some(data_start + pair[1].0),
                    message: "overlapping tensor data_offsets".into(),
                });
            }
        }

        Ok(TensorMap { tensors, metadata })
    }
}

impl FormatReader for SafetensorsReader {
    fn format_name(&self) -> &'static str {
        "safetensors"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::TensorMap(self.parse(&bytes, limits)?))
    }
}

pub fn encode_safetensors(
    tensors: &BTreeMap<String, ArrayData>,
    metadata: &BTreeMap<String, String>,
) -> DataResult<Vec<u8>> {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(meta_obj),
        );
    }

    let mut payload = Vec::new();
    for (name, arr) in tensors {
        let raw = encode_st_buffer(&arr.data, arr.dtype)?;
        let start = payload.len();
        payload.extend_from_slice(&raw);
        let end = payload.len();
        let entry = StTensorEntry {
            dtype: st_dtype_name(arr.dtype).to_string(),
            shape: arr.shape.clone(),
            data_offsets: [start, end],
        };
        header_map.insert(
            name.clone(),
            serde_json::to_value(entry).map_err(|e| DataError::Parse {
                format: "safetensors",
                offset: None,
                message: e.to_string(),
            })?,
        );
    }

    let mut header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).map_err(|e| {
            DataError::Parse {
                format: "safetensors",
                offset: None,
                message: e.to_string(),
            }
        })?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn parse_st_dtype(name: &str) -> DataResult<ArrayDType> {
    match name {
        "BOOL" => Ok(ArrayDType::Bool),
        "U8" => Ok(ArrayDType::U8),
        "I8" => Ok(ArrayDType::I8),
        "U16" => Ok(ArrayDType::U16),
        "I16" => Ok(ArrayDType::I16),
        "U32" => Ok(ArrayDType::U32),
        "I32" => Ok(ArrayDType::I32),
        "U64" => Ok(ArrayDType::U64),
        "I64" => Ok(ArrayDType::I64),
        "F16" => Ok(ArrayDType::F16),
        "BF16" => Ok(ArrayDType::BF16),
        "F32" => Ok(ArrayDType::F32),
        "F64" => Ok(ArrayDType::F64),
        other => Err(DataError::Unsupported {
            format: "safetensors",
            feature: format!("dtype '{other}'"),
        }),
    }
}

fn st_dtype_name(dtype: ArrayDType) -> &'static str {
    match dtype {
        ArrayDType::Bool => "BOOL",
        ArrayDType::U8 => "U8",
        ArrayDType::I8 => "I8",
        ArrayDType::U16 => "U16",
        ArrayDType::I16 => "I16",
        ArrayDType::U32 => "U32",
        ArrayDType::I32 => "I32",
        ArrayDType::U64 => "U64",
        ArrayDType::I64 => "I64",
        ArrayDType::F16 => "F16",
        ArrayDType::BF16 => "BF16",
        ArrayDType::F32 => "F32",
        ArrayDType::F64 => "F64",
    }
}

fn decode_st_buffer(dtype: ArrayDType, raw: &[u8]) -> ArrayBuffer {
    match dtype {
        ArrayDType::U8 => ArrayBuffer::U8(raw.to_vec()),
        ArrayDType::I8 => ArrayBuffer::I8(raw.iter().map(|&b| b as i8).collect()),
        ArrayDType::I32 => ArrayBuffer::I32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect(),
        ),
        ArrayDType::I64 => ArrayBuffer::I64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes)
                .collect(),
        ),
        ArrayDType::F32 => ArrayBuffer::F32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        ),
        ArrayDType::F64 => ArrayBuffer::F64(
            raw.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect(),
        ),
        other => ArrayBuffer::Raw {
            dtype: other,
            bytes: raw.to_vec(),
        },
    }
}

fn encode_st_buffer(buf: &ArrayBuffer, dtype: ArrayDType) -> DataResult<Vec<u8>> {
    match (buf, dtype) {
        (ArrayBuffer::U8(v), ArrayDType::U8) => Ok(v.clone()),
        (ArrayBuffer::I8(v), ArrayDType::I8) => Ok(v.iter().map(|&x| x as u8).collect()),
        (ArrayBuffer::I32(v), ArrayDType::I32) => {
            Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (ArrayBuffer::I64(v), ArrayDType::I64) => {
            Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (ArrayBuffer::F32(v), ArrayDType::F32) => {
            Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (ArrayBuffer::F64(v), ArrayDType::F64) => {
            Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect())
        }
        (ArrayBuffer::Raw { bytes, .. }, _) => Ok(bytes.clone()),
        _ => Err(DataError::Unsupported {
            format: "safetensors",
            feature: "mismatched ArrayData dtype and buffer".into(),
        }),
    }
}
