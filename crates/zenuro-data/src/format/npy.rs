use crate::decoded::{ArrayBuffer, ArrayDType, ArrayData, DecodedData};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

#[derive(Debug, Clone, Copy, Default)]
pub struct NpyReader;

impl NpyReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<ArrayData> {
        if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
            return Err(DataError::Parse {
                format: "npy",
                offset: Some(0),
                message: "missing \\x93NUMPY magic header".into(),
            });
        }

        let major = bytes[6];
        let minor = bytes[7];
        let (header_len, header_start) = match major {
            1 => (
                usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
                10usize,
            ),
            2 | 3 => {
                if bytes.len() < 12 {
                    return Err(DataError::Parse {
                        format: "npy",
                        offset: Some(8),
                        message: "truncated npy v2/v3 header length".into(),
                    });
                }
                let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
                (len, 12usize)
            }
            other => {
                return Err(DataError::Unsupported {
                    format: "npy",
                    feature: format!("npy format version {other}.{minor}"),
                });
            }
        };

        limits.check_header_len(header_len)?;
        let data_start = header_start
            .checked_add(header_len)
            .ok_or(DataError::LimitExceeded {
                limit: "max_header_bytes",
                max: limits.max_header_bytes,
                actual: usize::MAX,
            })?;
        if data_start > bytes.len() {
            return Err(DataError::Parse {
                format: "npy",
                offset: Some(header_start),
                message: "header extends past end of input".into(),
            });
        }

        let header_str = std::str::from_utf8(&bytes[header_start..data_start]).map_err(|e| {
            DataError::Parse {
                format: "npy",
                offset: Some(header_start + e.valid_up_to()),
                message: format!("invalid UTF-8 in npy header: {e}"),
            }
        })?;

        let (descr, fortran_order, shape) = parse_header_dict(header_str, header_start)?;
        let (dtype, big_endian) = parse_descr(&descr, header_start)?;
        let (_elems, expected_bytes) = limits.check_elems_alloc(&shape, dtype.byte_width())?;

        let payload = &bytes[data_start..];
        if payload.len() != expected_bytes {
            return Err(DataError::Parse {
                format: "npy",
                offset: Some(data_start),
                message: format!(
                    "payload length mismatch: expected {expected_bytes} bytes, got {}",
                    payload.len()
                ),
            });
        }

        let data = decode_payload(dtype, big_endian, payload);
        Ok(ArrayData {
            dtype,
            shape,
            fortran_order,
            data,
        })
    }
}

impl FormatReader for NpyReader {
    fn format_name(&self) -> &'static str {
        "npy"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Array(self.parse(&bytes, limits)?))
    }
}

pub fn encode_npy(array: &ArrayData) -> DataResult<Vec<u8>> {
    let descr = match array.dtype {
        ArrayDType::F32 => "<f4",
        ArrayDType::F64 => "<f8",
        ArrayDType::I32 => "<i4",
        ArrayDType::I64 => "<i8",
        ArrayDType::U8 => "|u1",
        ArrayDType::I8 => "|i1",
        ArrayDType::Bool => "|b1",
        other => {
            return Err(DataError::Unsupported {
                format: "npy",
                feature: format!("encoding dtype {other:?}"),
            });
        }
    };
    let shape_str = match array.shape.as_slice() {
        [] => "()".to_string(),
        [d] => format!("({d},)"),
        dims => {
            let parts: Vec<String> = dims.iter().map(ToString::to_string).collect();
            format!("({})", parts.join(", "))
        }
    };
    let fortran = if array.fortran_order { "True" } else { "False" };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': {shape_str}, }}");
    let pad_target = (10 + header.len() + 1).div_ceil(64) * 64;
    while 10 + header.len() + 1 < pad_target {
        header.push(' ');
    }
    header.push('\n');

    let payload = encode_payload(&array.data, array.dtype)?;
    let mut out = Vec::with_capacity(10 + header.len() + payload.len());
    out.extend_from_slice(NPY_MAGIC);
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn parse_header_dict(header: &str, offset: usize) -> DataResult<(String, bool, Vec<usize>)> {
    let trimmed = header.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| DataError::Parse {
            format: "npy",
            offset: Some(offset),
            message: "npy header is not a Python dict".into(),
        })?;

    let descr = extract_quoted_field(inner, "descr").ok_or_else(|| DataError::Parse {
        format: "npy",
        offset: Some(offset),
        message: "missing 'descr' field".into(),
    })?;
    let fortran_order =
        extract_bool_field(inner, "fortran_order").ok_or_else(|| DataError::Parse {
            format: "npy",
            offset: Some(offset),
            message: "missing or invalid 'fortran_order' field".into(),
        })?;
    let shape = extract_shape_field(inner, offset)?;
    Ok((descr, fortran_order, shape))
}

fn extract_quoted_field(dict: &str, key: &str) -> Option<String> {
    for quote in ['\'', '"'] {
        let needle = format!("{quote}{key}{quote}");
        if let Some(pos) = dict.find(&needle) {
            let after_key = &dict[pos + needle.len()..];
            let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();
            let val_quote = after_colon.chars().next()?;
            if val_quote == '\'' || val_quote == '"' {
                let rest = &after_colon[1..];
                let end = rest.find(val_quote)?;
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn extract_bool_field(dict: &str, key: &str) -> Option<bool> {
    for quote in ['\'', '"'] {
        let needle = format!("{quote}{key}{quote}");
        if let Some(pos) = dict.find(&needle) {
            let after_colon = dict[pos + needle.len()..]
                .trim_start()
                .strip_prefix(':')?
                .trim_start();
            if after_colon.starts_with("True") {
                return Some(true);
            }
            if after_colon.starts_with("False") {
                return Some(false);
            }
        }
    }
    None
}

fn extract_shape_field(dict: &str, offset: usize) -> DataResult<Vec<usize>> {
    let mut after_colon = None;
    for quote in ['\'', '"'] {
        let needle = format!("{quote}shape{quote}");
        if let Some(pos) = dict.find(&needle) {
            if let Some(rest) = dict[pos + needle.len()..].trim_start().strip_prefix(':') {
                after_colon = Some(rest.trim_start());
                break;
            }
        }
    }
    let after_colon = after_colon.ok_or_else(|| DataError::Parse {
        format: "npy",
        offset: Some(offset),
        message: "missing 'shape' field".into(),
    })?;
    let open = after_colon
        .strip_prefix('(')
        .ok_or_else(|| DataError::Parse {
            format: "npy",
            offset: Some(offset),
            message: "invalid 'shape' tuple".into(),
        })?;
    let close_idx = open.find(')').ok_or_else(|| DataError::Parse {
        format: "npy",
        offset: Some(offset),
        message: "unterminated 'shape' tuple".into(),
    })?;
    let tuple_inner = open[..close_idx].trim();
    if tuple_inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in tuple_inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let d: usize = p.parse().map_err(|_| DataError::Parse {
            format: "npy",
            offset: Some(offset),
            message: format!("invalid shape dimension '{p}'"),
        })?;
        dims.push(d);
    }
    Ok(dims)
}

fn parse_descr(descr: &str, offset: usize) -> DataResult<(ArrayDType, bool)> {
    let big_endian = descr.starts_with('>');
    let body = descr.trim_start_matches(['<', '>', '|', '=']);
    let dtype = match body {
        "u1" => ArrayDType::U8,
        "i1" => ArrayDType::I8,
        "b1" => ArrayDType::Bool,
        "u2" => ArrayDType::U16,
        "i2" => ArrayDType::I16,
        "u4" => ArrayDType::U32,
        "i4" => ArrayDType::I32,
        "u8" => ArrayDType::U64,
        "i8" => ArrayDType::I64,
        "f2" => ArrayDType::F16,
        "f4" => ArrayDType::F32,
        "f8" => ArrayDType::F64,
        other => {
            return Err(DataError::Unsupported {
                format: "npy",
                feature: format!("dtype '{other}'"),
            });
        }
    };
    let _ = offset;
    Ok((dtype, big_endian))
}

fn decode_payload(dtype: ArrayDType, big_endian: bool, payload: &[u8]) -> ArrayBuffer {
    match dtype {
        ArrayDType::U8 => ArrayBuffer::U8(payload.to_vec()),
        ArrayDType::I8 => ArrayBuffer::I8(payload.iter().map(|&b| b as i8).collect()),
        ArrayDType::I32 => ArrayBuffer::I32(
            payload
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| {
                    if big_endian {
                        i32::from_be_bytes(b)
                    } else {
                        i32::from_le_bytes(b)
                    }
                })
                .collect(),
        ),
        ArrayDType::I64 => ArrayBuffer::I64(
            payload
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(|b| {
                    if big_endian {
                        i64::from_be_bytes(b)
                    } else {
                        i64::from_le_bytes(b)
                    }
                })
                .collect(),
        ),
        ArrayDType::F32 => ArrayBuffer::F32(
            payload
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| {
                    if big_endian {
                        f32::from_be_bytes(b)
                    } else {
                        f32::from_le_bytes(b)
                    }
                })
                .collect(),
        ),
        ArrayDType::F64 => ArrayBuffer::F64(
            payload
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(|b| {
                    if big_endian {
                        f64::from_be_bytes(b)
                    } else {
                        f64::from_le_bytes(b)
                    }
                })
                .collect(),
        ),
        other => {
            if big_endian && other.byte_width() > 1 {
                let w = other.byte_width();
                let mut le_bytes = Vec::with_capacity(payload.len());
                for chunk in payload.chunks_exact(w) {
                    for b in chunk.iter().rev() {
                        le_bytes.push(*b);
                    }
                }
                ArrayBuffer::Raw {
                    dtype: other,
                    bytes: le_bytes,
                }
            } else {
                ArrayBuffer::Raw {
                    dtype: other,
                    bytes: payload.to_vec(),
                }
            }
        }
    }
}

fn encode_payload(buf: &ArrayBuffer, dtype: ArrayDType) -> DataResult<Vec<u8>> {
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
            format: "npy",
            feature: "mismatched ArrayData dtype and buffer".into(),
        }),
    }
}
