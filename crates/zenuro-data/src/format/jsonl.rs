use crate::decoded::{DecodedData, JsonRecords};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;
use std::io::BufRead;

#[derive(Debug, Clone, Copy, Default)]
pub struct JsonlReader;

impl JsonlReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<JsonRecords> {
        let text = std::str::from_utf8(bytes).map_err(|e| DataError::Parse {
            format: "jsonl",
            offset: Some(e.valid_up_to()),
            message: format!("invalid UTF-8: {e}"),
        })?;

        let mut records = Vec::new();
        for (line_idx, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if records.len() >= limits.max_elements {
                return Err(DataError::LimitExceeded {
                    limit: "max_elements",
                    max: limits.max_elements,
                    actual: records.len() + 1,
                });
            }
            let val: serde_json::Value =
                serde_json::from_str(trimmed).map_err(|e| DataError::Parse {
                    format: "jsonl",
                    offset: Some(line_idx + 1),
                    message: format!("invalid JSON object on line {}: {e}", line_idx + 1),
                })?;
            records.push(val);
        }

        Ok(JsonRecords { records })
    }

    pub fn stream(&self, source: &DataSource, limits: &Limits) -> DataResult<JsonlStream> {
        let reader = source.open_buf_reader(limits)?;
        Ok(JsonlStream {
            reader,
            line_no: 0,
            max_records: limits.max_elements,
            yielded: 0,
        })
    }
}

pub struct JsonlStream {
    reader: Box<dyn BufRead>,
    line_no: usize,
    max_records: usize,
    yielded: usize,
}

impl Iterator for JsonlStream {
    type Item = DataResult<serde_json::Value>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut buf = String::new();
        loop {
            buf.clear();
            self.line_no += 1;
            match self.reader.read_line(&mut buf) {
                Ok(0) => return None,
                Ok(_) => {
                    let trimmed = buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if self.yielded >= self.max_records {
                        return Some(Err(DataError::LimitExceeded {
                            limit: "max_elements",
                            max: self.max_records,
                            actual: self.yielded + 1,
                        }));
                    }
                    self.yielded += 1;
                    return Some(serde_json::from_str(trimmed).map_err(|e| DataError::Parse {
                        format: "jsonl",
                        offset: Some(self.line_no),
                        message: format!("invalid JSON on line {}: {e}", self.line_no),
                    }));
                }
                Err(e) => return Some(Err(DataError::Io(e))),
            }
        }
    }
}

impl FormatReader for JsonlReader {
    fn format_name(&self) -> &'static str {
        "jsonl"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::JsonRecords(self.parse(&bytes, limits)?))
    }
}
