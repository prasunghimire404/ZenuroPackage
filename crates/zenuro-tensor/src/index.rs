use std::ops::{Bound, RangeBounds};
use zenuro_core::{Error, Result};

/// Represents a slice along a single dimension with start, end (exclusive), and step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    pub start: usize,
    pub end: usize,
    pub step: usize,
}

impl Slice {
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end,
            step: 1,
        }
    }

    pub fn with_step(start: usize, end: usize, step: usize) -> Self {
        Self { start, end, step }
    }

    pub fn full(len: usize) -> Self {
        Self {
            start: 0,
            end: len,
            step: 1,
        }
    }

    pub fn from_range<R: RangeBounds<usize>>(range: R, dim_len: usize) -> Result<Self> {
        let start = match range.start_bound() {
            Bound::Included(&s) => s,
            Bound::Excluded(&s) => s.saturating_add(1),
            Bound::Unbounded => 0,
        };

        let end = match range.end_bound() {
            Bound::Included(&e) => e.saturating_add(1).min(dim_len),
            Bound::Excluded(&e) => e.min(dim_len),
            Bound::Unbounded => dim_len,
        };

        if start > dim_len {
            return Err(Error::OutOfBounds {
                index: start,
                len: dim_len,
            });
        }

        let end = end.max(start);
        Ok(Self {
            start,
            end,
            step: 1,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        if self.step == 0 || self.start >= self.end {
            0
        } else {
            (self.end - self.start).div_ceil(self.step)
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_len() {
        let s = Slice::new(0, 5);
        assert_eq!(s.len(), 5);

        let s2 = Slice::with_step(0, 5, 2);
        assert_eq!(s2.len(), 3);

        let s3 = Slice::with_step(1, 5, 2);
        assert_eq!(s3.len(), 2);
    }

    #[test]
    fn slice_from_ranges() {
        let s = Slice::from_range(1..4, 10).unwrap();
        assert_eq!(s, Slice::new(1, 4));

        let s_full = Slice::from_range(.., 10).unwrap();
        assert_eq!(s_full, Slice::new(0, 10));

        let s_from = Slice::from_range(3.., 10).unwrap();
        assert_eq!(s_from, Slice::new(3, 10));

        let s_to = Slice::from_range(..5, 10).unwrap();
        assert_eq!(s_to, Slice::new(0, 5));

        let s_inc = Slice::from_range(2..=5, 10).unwrap();
        assert_eq!(s_inc, Slice::new(2, 6));

        assert!(Slice::from_range(12..15, 10).is_err());
    }
}
