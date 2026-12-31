use crate::decoded::{DecodedData, TextData};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy, Default)]
pub struct TextReader;

impl TextReader {
    pub fn new() -> Self {
        Self
    }

    pub fn parse(&self, bytes: &[u8]) -> DataResult<TextData> {
        let content = std::str::from_utf8(bytes)
            .map_err(|e| DataError::Parse {
                format: "text",
                offset: Some(e.valid_up_to()),
                message: format!("invalid UTF-8: {e}"),
            })?
            .to_string();
        let lines = content.lines().map(ToString::to_string).collect();
        Ok(TextData { content, lines })
    }
}

impl FormatReader for TextReader {
    fn format_name(&self) -> &'static str {
        "text"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Text(self.parse(&bytes)?))
    }
}
