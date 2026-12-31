use crate::decoded::{ArrayBuffer, ArrayDType, ArrayData, DecodedData};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy, Default)]
pub struct IdxReader;

impl IdxReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<ArrayData> {
        if bytes.len() < 4 || bytes[0] != 0 || bytes[1] != 0 {
            return Err(DataError::Parse {
                format: "idx",
                offset: Some(0),
                message: "invalid IDX magic prefix (expected 0x0000)".into(),
            });
        }

        let dtype = match bytes[2] {
            0x08 => ArrayDType::U8,
            0x09 => ArrayDType::I8,
            0x0B => ArrayDType::I16,
            0x0C => ArrayDType::I32,
            0x0D => ArrayDType::F32,
            0x0E => ArrayDType::F64,
            code => {
                return Err(DataError::Parse {
                    format: "idx",
                    offset: Some(2),
                    message: format!("unknown IDX dtype code 0x{code:02x}"),
                });
            }
        };

        let ndims = usize::from(bytes[3]);
        if ndims > limits.max_dims {
            return Err(DataError::LimitExceeded {
                limit: "max_dims",
                max: limits.max_dims,
                actual: ndims,
            });
        }

        let header_len = 4 + ndims * 4;
        limits.check_header_len(header_len)?;
        if bytes.len() < header_len {
            return Err(DataError::Parse {
                format: "idx",
                offset: Some(4),
                message: "truncated IDX dimension header".into(),
            });
        }

        let mut shape = Vec::with_capacity(ndims);
        for d in 0..ndims {
            let off = 4 + d * 4;
            let dim =
                u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                    as usize;
            shape.push(dim);
        }

        let (_elems, expected_bytes) = limits.check_elems_alloc(&shape, dtype.byte_width())?;
        let payload = &bytes[header_len..];
        if payload.len() != expected_bytes {
            return Err(DataError::Parse {
                format: "idx",
                offset: Some(header_len),
                message: format!(
                    "IDX payload size mismatch: expected {expected_bytes} bytes, got {}",
                    payload.len()
                ),
            });
        }

        let data = match dtype {
            ArrayDType::U8 => ArrayBuffer::U8(payload.to_vec()),
            ArrayDType::I8 => ArrayBuffer::I8(payload.iter().map(|&b| b as i8).collect()),
            ArrayDType::I16 => {
                let mut le_bytes = Vec::with_capacity(payload.len());
                for &b in payload.as_chunks::<2>().0 {
                    le_bytes.extend_from_slice(&i16::from_be_bytes(b).to_le_bytes());
                }
                ArrayBuffer::Raw {
                    dtype,
                    bytes: le_bytes,
                }
            }
            ArrayDType::I32 => ArrayBuffer::I32(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_be_bytes)
                    .collect(),
            ),
            ArrayDType::F32 => ArrayBuffer::F32(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_be_bytes)
                    .collect(),
            ),
            ArrayDType::F64 => ArrayBuffer::F64(
                payload
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_be_bytes)
                    .collect(),
            ),
            _ => unreachable!(),
        };

        Ok(ArrayData {
            dtype,
            shape,
            fortran_order: false,
            data,
        })
    }
}

impl FormatReader for IdxReader {
    fn format_name(&self) -> &'static str {
        "idx"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Array(self.parse(&bytes, limits)?))
    }
}

pub fn encode_idx(array: &ArrayData) -> DataResult<Vec<u8>> {
    if array.shape.len() > u8::MAX as usize {
        return Err(DataError::LimitExceeded {
            limit: "max_dims",
            max: u8::MAX as usize,
            actual: array.shape.len(),
        });
    }
    let code = match array.dtype {
        ArrayDType::U8 => 0x08u8,
        ArrayDType::I8 => 0x09u8,
        ArrayDType::I32 => 0x0Cu8,
        ArrayDType::F32 => 0x0Du8,
        ArrayDType::F64 => 0x0Eu8,
        other => {
            return Err(DataError::Unsupported {
                format: "idx",
                feature: format!("encoding dtype {other:?}"),
            });
        }
    };
    let mut out = vec![0, 0, code, array.shape.len() as u8];
    for &d in &array.shape {
        let d32 = u32::try_from(d).map_err(|_| DataError::LimitExceeded {
            limit: "max_elements",
            max: u32::MAX as usize,
            actual: d,
        })?;
        out.extend_from_slice(&d32.to_be_bytes());
    }
    match (&array.data, array.dtype) {
        (ArrayBuffer::U8(v), ArrayDType::U8) => out.extend_from_slice(v),
        (ArrayBuffer::I8(v), ArrayDType::I8) => {
            out.extend(v.iter().map(|&x| x as u8));
        }
        (ArrayBuffer::I32(v), ArrayDType::I32) => {
            for &x in v {
                out.extend_from_slice(&x.to_be_bytes());
            }
        }
        (ArrayBuffer::F32(v), ArrayDType::F32) => {
            for &x in v {
                out.extend_from_slice(&x.to_be_bytes());
            }
        }
        (ArrayBuffer::F64(v), ArrayDType::F64) => {
            for &x in v {
                out.extend_from_slice(&x.to_be_bytes());
            }
        }
        _ => {
            return Err(DataError::Unsupported {
                format: "idx",
                feature: "mismatched ArrayData dtype and buffer".into(),
            });
        }
    }
    Ok(out)
}
