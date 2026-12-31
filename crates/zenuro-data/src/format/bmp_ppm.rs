use crate::decoded::{DecodedData, Image};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy, Default)]
pub struct BmpPpmReader;

impl BmpPpmReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<Image> {
        if bytes.starts_with(b"BM") {
            parse_bmp(bytes, limits)
        } else if bytes.starts_with(b"P") {
            parse_netpbm(bytes, limits)
        } else {
            Err(DataError::Parse {
                format: "bmp_ppm",
                offset: Some(0),
                message: "expected BM (BMP) or P2/P3/P5/P6 (Netpbm) magic".into(),
            })
        }
    }
}

impl FormatReader for BmpPpmReader {
    fn format_name(&self) -> &'static str {
        "bmp_ppm"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Image(self.parse(&bytes, limits)?))
    }
}

fn parse_bmp(bytes: &[u8], limits: &Limits) -> DataResult<Image> {
    if bytes.len() < 54 {
        return Err(DataError::Parse {
            format: "bmp",
            offset: Some(0),
            message: "BMP shorter than 54-byte header".into(),
        });
    }
    let data_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if dib_size < 40 {
        return Err(DataError::Unsupported {
            format: "bmp",
            feature: format!("DIB header size {dib_size}"),
        });
    }

    let width_i32 = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height_i32 = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);

    if width_i32 <= 0 || height_i32 == 0 || planes != 1 || compression != 0 {
        return Err(DataError::Unsupported {
            format: "bmp",
            feature: format!(
                "width={width_i32}, height={height_i32}, planes={planes}, compression={compression}"
            ),
        });
    }

    let channels = match bpp {
        24 => 3usize,
        32 => 4usize,
        other => {
            return Err(DataError::Unsupported {
                format: "bmp",
                feature: format!("{other}-bit BMP"),
            });
        }
    };

    let width = width_i32 as usize;
    let top_down = height_i32 < 0;
    let height = height_i32.unsigned_abs() as usize;
    let (_elems, total_out_bytes) = limits.check_elems_alloc(&[height, width, channels], 1)?;

    let row_bytes = width
        .checked_mul(channels)
        .ok_or(DataError::LimitExceeded {
            limit: "max_alloc_bytes",
            max: limits.max_alloc_bytes,
            actual: usize::MAX,
        })?;
    let padded_stride = (row_bytes + 3) & !3;
    let required_src = padded_stride
        .checked_mul(height)
        .and_then(|s| data_offset.checked_add(s))
        .ok_or(DataError::LimitExceeded {
            limit: "max_file_bytes",
            max: limits.max_file_bytes,
            actual: usize::MAX,
        })?;
    if required_src > bytes.len() {
        return Err(DataError::Parse {
            format: "bmp",
            offset: Some(data_offset),
            message: "BMP pixel data truncated".into(),
        });
    }

    let mut pixels = vec![0u8; total_out_bytes];
    for y in 0..height {
        let src_row = if top_down { y } else { height - 1 - y };
        let src_start = data_offset + src_row * padded_stride;
        let dst_start = y * row_bytes;
        for x in 0..width {
            let s = src_start + x * channels;
            let d = dst_start + x * channels;
            pixels[d] = bytes[s + 2];
            pixels[d + 1] = bytes[s + 1];
            pixels[d + 2] = bytes[s];
            if channels == 4 {
                pixels[d + 3] = bytes[s + 3];
            }
        }
    }

    Ok(Image {
        width,
        height,
        channels,
        pixels,
    })
}

fn parse_netpbm(bytes: &[u8], limits: &Limits) -> DataResult<Image> {
    let mut pos = 0usize;
    let magic = next_pbm_token(bytes, &mut pos).ok_or_else(|| DataError::Parse {
        format: "ppm",
        offset: Some(0),
        message: "missing Netpbm magic".into(),
    })?;
    let (channels, ascii) = match magic.as_str() {
        "P2" => (1usize, true),
        "P3" => (3usize, true),
        "P5" => (1usize, false),
        "P6" => (3usize, false),
        other => {
            return Err(DataError::Unsupported {
                format: "ppm",
                feature: format!("Netpbm variant '{other}'"),
            });
        }
    };

    let width: usize = parse_pbm_usize(bytes, &mut pos, "width")?;
    let height: usize = parse_pbm_usize(bytes, &mut pos, "height")?;
    let maxval: usize = parse_pbm_usize(bytes, &mut pos, "maxval")?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 255 {
        return Err(DataError::Unsupported {
            format: "ppm",
            feature: format!("dimensions {width}x{height} maxval {maxval}"),
        });
    }

    let (elems, _alloc) = limits.check_elems_alloc(&[height, width, channels], 1)?;

    let pixels = if ascii {
        let mut out = Vec::with_capacity(elems);
        for _ in 0..elems {
            let v = parse_pbm_usize(bytes, &mut pos, "pixel")?;
            if v > maxval {
                return Err(DataError::Parse {
                    format: "ppm",
                    offset: Some(pos),
                    message: format!("pixel value {v} exceeds maxval {maxval}"),
                });
            }
            out.push(((v * 255) / maxval) as u8);
        }
        out
    } else {
        if pos >= bytes.len() {
            return Err(DataError::Parse {
                format: "ppm",
                offset: Some(pos),
                message: "truncated binary PPM/PGM header whitespace".into(),
            });
        }
        pos += 1;
        let payload = &bytes[pos..];
        if payload.len() < elems {
            return Err(DataError::Parse {
                format: "ppm",
                offset: Some(pos),
                message: format!(
                    "truncated binary pixel payload: expected {elems} bytes, got {}",
                    payload.len()
                ),
            });
        }
        if maxval == 255 {
            payload[..elems].to_vec()
        } else {
            payload[..elems]
                .iter()
                .map(|&v| ((usize::from(v) * 255) / maxval) as u8)
                .collect()
        }
    };

    Ok(Image {
        width,
        height,
        channels,
        pixels,
    })
}

fn next_pbm_token(bytes: &[u8], pos: &mut usize) -> Option<String> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else if b.is_ascii_whitespace() {
            *pos += 1;
        } else {
            break;
        }
    }
    if *pos >= bytes.len() {
        return None;
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    std::str::from_utf8(&bytes[start..*pos])
        .ok()
        .map(str::to_string)
}

fn parse_pbm_usize(bytes: &[u8], pos: &mut usize, field: &str) -> DataResult<usize> {
    let tok = next_pbm_token(bytes, pos).ok_or_else(|| DataError::Parse {
        format: "ppm",
        offset: Some(*pos),
        message: format!("missing {field} token"),
    })?;
    tok.parse::<usize>().map_err(|_| DataError::Parse {
        format: "ppm",
        offset: Some(*pos),
        message: format!("invalid {field} '{tok}'"),
    })
}

pub fn encode_ppm_p6(img: &Image) -> DataResult<Vec<u8>> {
    if img.channels != 3 {
        return Err(DataError::Unsupported {
            format: "ppm",
            feature: format!("P6 requires 3 channels, got {}", img.channels),
        });
    }
    let mut out = format!("P6\n{} {}\n255\n", img.width, img.height).into_bytes();
    out.extend_from_slice(&img.pixels);
    Ok(out)
}

pub fn encode_bmp_24(img: &Image) -> DataResult<Vec<u8>> {
    if img.channels != 3 {
        return Err(DataError::Unsupported {
            format: "bmp",
            feature: format!("24-bit BMP requires 3 channels, got {}", img.channels),
        });
    }
    let row_bytes = img.width * 3;
    let padded_stride = (row_bytes + 3) & !3;
    let pixel_bytes = padded_stride * img.height;
    let file_size = 54 + pixel_bytes;

    let mut out = vec![0u8; file_size];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(img.width as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(img.height as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

    for y in 0..img.height {
        let dst_row = img.height - 1 - y;
        let dst_start = 54 + dst_row * padded_stride;
        let src_start = y * row_bytes;
        for x in 0..img.width {
            let s = src_start + x * 3;
            let d = dst_start + x * 3;
            out[d] = img.pixels[s + 2];
            out[d + 1] = img.pixels[s + 1];
            out[d + 2] = img.pixels[s];
        }
    }
    Ok(out)
}
