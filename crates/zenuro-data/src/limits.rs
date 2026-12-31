use crate::error::{DataError, DataResult};

/// Resource bounds checked before allocations in every reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_file_bytes: usize,
    pub max_header_bytes: usize,
    pub max_dims: usize,
    pub max_elements: usize,
    pub max_alloc_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: 512 * 1024 * 1024,
            max_header_bytes: 16 * 1024 * 1024,
            max_dims: 16,
            max_elements: 128 * 1024 * 1024,
            max_alloc_bytes: 512 * 1024 * 1024,
        }
    }
}

impl Limits {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_file_bytes(mut self, max_file_bytes: usize) -> Self {
        self.max_file_bytes = max_file_bytes;
        self
    }

    pub fn with_max_header_bytes(mut self, max_header_bytes: usize) -> Self {
        self.max_header_bytes = max_header_bytes;
        self
    }

    pub fn with_max_dims(mut self, max_dims: usize) -> Self {
        self.max_dims = max_dims;
        self
    }

    pub fn with_max_elements(mut self, max_elements: usize) -> Self {
        self.max_elements = max_elements;
        self
    }

    pub fn with_max_alloc_bytes(mut self, max_alloc_bytes: usize) -> Self {
        self.max_alloc_bytes = max_alloc_bytes;
        self
    }

    pub fn check_file_len(&self, actual: usize) -> DataResult<()> {
        if actual > self.max_file_bytes {
            return Err(DataError::LimitExceeded {
                limit: "max_file_bytes",
                max: self.max_file_bytes,
                actual,
            });
        }
        Ok(())
    }

    pub fn check_header_len(&self, actual: usize) -> DataResult<()> {
        if actual > self.max_header_bytes {
            return Err(DataError::LimitExceeded {
                limit: "max_header_bytes",
                max: self.max_header_bytes,
                actual,
            });
        }
        Ok(())
    }

    pub fn check_alloc(&self, actual: usize) -> DataResult<()> {
        if actual > self.max_alloc_bytes {
            return Err(DataError::LimitExceeded {
                limit: "max_alloc_bytes",
                max: self.max_alloc_bytes,
                actual,
            });
        }
        Ok(())
    }

    pub fn check_dims(&self, dims: &[usize]) -> DataResult<usize> {
        if dims.len() > self.max_dims {
            return Err(DataError::LimitExceeded {
                limit: "max_dims",
                max: self.max_dims,
                actual: dims.len(),
            });
        }
        let mut total: usize = 1;
        for &d in dims {
            total = total.checked_mul(d).ok_or(DataError::LimitExceeded {
                limit: "max_elements",
                max: self.max_elements,
                actual: usize::MAX,
            })?;
        }
        if total > self.max_elements {
            return Err(DataError::LimitExceeded {
                limit: "max_elements",
                max: self.max_elements,
                actual: total,
            });
        }
        Ok(total)
    }

    pub fn check_elems_alloc(
        &self,
        dims: &[usize],
        elem_bytes: usize,
    ) -> DataResult<(usize, usize)> {
        let elems = self.check_dims(dims)?;
        let bytes = elems
            .checked_mul(elem_bytes)
            .ok_or(DataError::LimitExceeded {
                limit: "max_alloc_bytes",
                max: self.max_alloc_bytes,
                actual: usize::MAX,
            })?;
        self.check_alloc(bytes)?;
        Ok((elems, bytes))
    }
}
