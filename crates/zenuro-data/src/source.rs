use crate::error::{DataError, DataResult};
use crate::limits::Limits;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
use std::path::{Path, PathBuf};

/// Input source abstraction supporting files on disk and in-memory byte slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataSource {
    File(PathBuf),
    Bytes { name: String, data: Vec<u8> },
}

impl DataSource {
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self::File(path.into())
    }

    pub fn from_bytes(name: impl Into<String>, data: impl Into<Vec<u8>>) -> Self {
        Self::Bytes {
            name: name.into(),
            data: data.into(),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::File(path) => path.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
            Self::Bytes { name, .. } => name,
        }
    }

    pub fn extension(&self) -> Option<&str> {
        let raw = match self {
            Self::File(path) => path.extension().and_then(|s| s.to_str()),
            Self::Bytes { name, .. } => Path::new(name).extension().and_then(|s| s.to_str()),
        };
        raw.filter(|s| !s.is_empty())
    }

    pub fn read_bytes(&self, limits: &Limits) -> DataResult<Vec<u8>> {
        match self {
            Self::File(path) => {
                let meta = std::fs::metadata(path)?;
                let len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
                limits.check_file_len(len)?;
                limits.check_alloc(len)?;
                Ok(std::fs::read(path)?)
            }
            Self::Bytes { data, .. } => {
                limits.check_file_len(data.len())?;
                limits.check_alloc(data.len())?;
                Ok(data.clone())
            }
        }
    }

    pub fn open_buf_reader(&self, limits: &Limits) -> DataResult<Box<dyn BufRead>> {
        match self {
            Self::File(path) => {
                let meta = std::fs::metadata(path)?;
                let len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
                limits.check_file_len(len)?;
                let file = File::open(path)?;
                Ok(Box::new(BufReader::new(file)))
            }
            Self::Bytes { data, .. } => {
                limits.check_file_len(data.len())?;
                if data.len() > limits.max_alloc_bytes {
                    return Err(DataError::LimitExceeded {
                        limit: "max_alloc_bytes",
                        max: limits.max_alloc_bytes,
                        actual: data.len(),
                    });
                }
                Ok(Box::new(BufReader::new(Cursor::new(data.clone()))))
            }
        }
    }
}
