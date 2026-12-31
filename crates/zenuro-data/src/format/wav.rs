use crate::decoded::{Audio, DecodedData};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy, Default)]
pub struct WavReader;

impl WavReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<Audio> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(DataError::Parse {
                format: "wav",
                offset: Some(0),
                message: "missing RIFF/WAVE header".into(),
            });
        }

        let mut pos = 12usize;
        let mut fmt: Option<(u16, u16, u32, u16)> = None;
        let mut data_slice: Option<&[u8]> = None;

        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start
                .checked_add(chunk_size)
                .ok_or(DataError::LimitExceeded {
                    limit: "max_file_bytes",
                    max: limits.max_file_bytes,
                    actual: usize::MAX,
                })?;
            if body_end > bytes.len() {
                return Err(DataError::Parse {
                    format: "wav",
                    offset: Some(pos),
                    message: "chunk extends past end of WAV input".into(),
                });
            }

            if chunk_id == b"fmt " {
                if chunk_size < 16 {
                    return Err(DataError::Parse {
                        format: "wav",
                        offset: Some(body_start),
                        message: "fmt chunk shorter than 16 bytes".into(),
                    });
                }
                let audio_format = u16::from_le_bytes([bytes[body_start], bytes[body_start + 1]]);
                let channels = u16::from_le_bytes([bytes[body_start + 2], bytes[body_start + 3]]);
                let sample_rate = u32::from_le_bytes([
                    bytes[body_start + 4],
                    bytes[body_start + 5],
                    bytes[body_start + 6],
                    bytes[body_start + 7],
                ]);
                let bits_per_sample =
                    u16::from_le_bytes([bytes[body_start + 14], bytes[body_start + 15]]);
                fmt = Some((audio_format, channels, sample_rate, bits_per_sample));
            } else if chunk_id == b"data" {
                data_slice = Some(&bytes[body_start..body_end]);
            }

            pos = body_end + (chunk_size % 2);
        }

        let (audio_format, channels, sample_rate, bits_per_sample) =
            fmt.ok_or_else(|| DataError::Parse {
                format: "wav",
                offset: None,
                message: "missing fmt chunk".into(),
            })?;
        if channels == 0 || sample_rate == 0 {
            return Err(DataError::Parse {
                format: "wav",
                offset: None,
                message: "channels and sample_rate must be non-zero".into(),
            });
        }
        let raw_pcm = data_slice.ok_or_else(|| DataError::Parse {
            format: "wav",
            offset: None,
            message: "missing data chunk".into(),
        })?;

        let sample_bytes = usize::from(bits_per_sample) / 8;
        if sample_bytes == 0 || !raw_pcm.len().is_multiple_of(sample_bytes) {
            return Err(DataError::Parse {
                format: "wav",
                offset: None,
                message: "data chunk length is not aligned to sample size".into(),
            });
        }
        let sample_count = raw_pcm.len() / sample_bytes;
        let (_elems, _alloc) = limits.check_elems_alloc(&[sample_count], 4)?;

        let samples = match (audio_format, bits_per_sample) {
            (1, 8) => raw_pcm
                .iter()
                .map(|&b| (f32::from(b) - 128.0) / 128.0)
                .collect(),
            (1, 16) => raw_pcm
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(|b| f32::from(i16::from_le_bytes(b)) / 32768.0)
                .collect(),
            (1, 24) => raw_pcm
                .as_chunks::<3>()
                .0
                .iter()
                .copied()
                .map(|b| {
                    let sign = if (b[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                    let v = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                    (v as f32) / 8_388_608.0
                })
                .collect(),
            (1, 32) => raw_pcm
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| (i32::from_le_bytes(b) as f64 / 2_147_483_648.0) as f32)
                .collect(),
            (3, 32) => raw_pcm
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            (fmt_code, bps) => {
                return Err(DataError::Unsupported {
                    format: "wav",
                    feature: format!("audio format {fmt_code} at {bps} bits/sample"),
                });
            }
        };

        Ok(Audio {
            sample_rate,
            channels,
            bits_per_sample,
            samples,
        })
    }
}

impl FormatReader for WavReader {
    fn format_name(&self) -> &'static str {
        "wav"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Audio(self.parse(&bytes, limits)?))
    }
}

pub fn encode_wav_pcm16(sample_rate: u32, channels: u16, samples: &[f32]) -> DataResult<Vec<u8>> {
    if sample_rate == 0 || channels == 0 {
        return Err(DataError::Unsupported {
            format: "wav",
            feature: "zero sample_rate or channels".into(),
        });
    }
    let data_bytes = samples.len() * 2;
    let riff_size = 36 + data_bytes;
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(riff_size as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    Ok(out)
}
