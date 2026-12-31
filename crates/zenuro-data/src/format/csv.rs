use crate::decoded::{Cell, DecodedData, Table};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy)]
pub struct CsvReader {
    pub delimiter: u8,
    pub has_headers: bool,
}

impl Default for CsvReader {
    fn default() -> Self {
        Self::csv()
    }
}

impl CsvReader {
    pub fn csv() -> Self {
        Self {
            delimiter: b',',
            has_headers: true,
        }
    }

    pub fn tsv() -> Self {
        Self {
            delimiter: b'\t',
            has_headers: true,
        }
    }

    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = delimiter;
        self
    }

    pub fn with_headers(mut self, has_headers: bool) -> Self {
        self.has_headers = has_headers;
        self
    }

    pub fn parse_raw_records(&self, bytes: &[u8]) -> DataResult<Vec<Vec<String>>> {
        let text = std::str::from_utf8(bytes).map_err(|e| DataError::Parse {
            format: self.format_name(),
            offset: Some(e.valid_up_to()),
            message: format!("invalid UTF-8: {e}"),
        })?;
        parse_delimited_records(text, self.delimiter, self.format_name())
    }

    pub fn parse_table(&self, bytes: &[u8], limits: &Limits) -> DataResult<Table> {
        let mut raw = self.parse_raw_records(bytes)?;
        if raw.is_empty() {
            return Err(DataError::Parse {
                format: self.format_name(),
                offset: Some(0),
                message: "empty delimited input".into(),
            });
        }

        let headers: Vec<String> = if self.has_headers {
            raw.remove(0)
        } else {
            (0..raw[0].len()).map(|i| format!("col_{i}")).collect()
        };

        let num_cols = headers.len();
        limits.check_dims(&[raw.len(), num_cols])?;

        let mut rows = Vec::with_capacity(raw.len());
        for (row_idx, row) in raw.into_iter().enumerate() {
            if row.len() != num_cols {
                return Err(DataError::Parse {
                    format: self.format_name(),
                    offset: None,
                    message: format!(
                        "row {} has {} fields, expected {num_cols}",
                        row_idx + usize::from(self.has_headers),
                        row.len()
                    ),
                });
            }
            rows.push(row.into_iter().map(|s| infer_cell(&s)).collect());
        }

        Ok(Table { headers, rows })
    }
}

impl FormatReader for CsvReader {
    fn format_name(&self) -> &'static str {
        if self.delimiter == b'\t' {
            "tsv"
        } else {
            "csv"
        }
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Table(self.parse_table(&bytes, limits)?))
    }
}

pub fn parse_delimited_records(
    input: &str,
    delimiter: u8,
    format: &'static str,
) -> DataResult<Vec<Vec<String>>> {
    let delim_char = char::from(delimiter);
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut just_closed_quote = false;
    let mut chars = input.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if let Some(&(_, '"')) = chars.peek() {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                    just_closed_quote = true;
                }
            } else {
                field.push(ch);
            }
            continue;
        }

        if at_field_start && ch == '"' {
            in_quotes = true;
            at_field_start = false;
            continue;
        }

        if just_closed_quote {
            if ch == delim_char {
                current_row.push(std::mem::take(&mut field));
                at_field_start = true;
                just_closed_quote = false;
                continue;
            }
            if ch == '\r' {
                if let Some(&(_, '\n')) = chars.peek() {
                    chars.next();
                }
                current_row.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut current_row));
                at_field_start = true;
                just_closed_quote = false;
                continue;
            }
            if ch == '\n' {
                current_row.push(std::mem::take(&mut field));
                records.push(std::mem::take(&mut current_row));
                at_field_start = true;
                just_closed_quote = false;
                continue;
            }
            return Err(DataError::Parse {
                format,
                offset: Some(idx),
                message: format!("unexpected character '{ch}' after closing quote"),
            });
        }

        if ch == delim_char {
            current_row.push(std::mem::take(&mut field));
            at_field_start = true;
        } else if ch == '\r' {
            if let Some(&(_, '\n')) = chars.peek() {
                chars.next();
            }
            current_row.push(std::mem::take(&mut field));
            records.push(std::mem::take(&mut current_row));
            at_field_start = true;
        } else if ch == '\n' {
            current_row.push(std::mem::take(&mut field));
            records.push(std::mem::take(&mut current_row));
            at_field_start = true;
        } else {
            field.push(ch);
            at_field_start = false;
        }
    }

    if in_quotes {
        return Err(DataError::Parse {
            format,
            offset: Some(input.len()),
            message: "unterminated quoted field".into(),
        });
    }

    if !field.is_empty() || !current_row.is_empty() || !at_field_start {
        current_row.push(field);
        records.push(current_row);
    }

    Ok(records)
}

fn infer_cell(raw: &str) -> Cell {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("nan")
    {
        return Cell::Null;
    }
    if trimmed.eq_ignore_ascii_case("true") {
        return Cell::Bool(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return Cell::Bool(false);
    }
    if let Ok(v) = trimmed.parse::<i64>() {
        return Cell::Int(v);
    }
    if let Ok(v) = trimmed.parse::<f64>() {
        return Cell::Float(v);
    }
    Cell::Text(trimmed.to_string())
}
