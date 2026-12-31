use crate::shape::linear_to_indices;
use crate::Tensor;
use std::fmt;

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(")?;
        format_tensor_data(f, self)?;
        write!(
            f,
            ", shape={:?}, dtype={}, device={})",
            self.shape, self.dtype, self.device
        )
    }
}

fn format_tensor_data(f: &mut fmt::Formatter<'_>, tensor: &Tensor) -> fmt::Result {
    let ndim = tensor.ndim();
    if ndim == 0 {
        if let Ok(v) = tensor.item() {
            return write!(f, "{v:.4}");
        } else {
            return write!(f, "[]");
        }
    }

    if tensor.is_empty() {
        return write!(f, "[]");
    }

    let data = tensor.as_slice();
    if ndim == 1 {
        write!(f, "[")?;
        let len = tensor.shape[0];
        let threshold = 10;
        if len <= threshold {
            for (i, &v) in data.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{v:.4}")?;
            }
        } else {
            for &val in &data[0..3] {
                write!(f, "{val:.4}, ")?;
            }
            write!(f, "..., ")?;
            for (idx, &val) in data[len - 3..len].iter().enumerate() {
                write!(f, "{val:.4}")?;
                if idx < 2 {
                    write!(f, ", ")?;
                }
            }
        }
        return write!(f, "]");
    }

    if ndim == 2 {
        let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
        writeln!(f, "[")?;
        let max_rows = 6;
        let print_rows = rows.min(max_rows);
        for r in 0..print_rows {
            write!(f, "  [")?;
            let print_cols = cols.min(8);
            for c in 0..print_cols {
                if c > 0 {
                    write!(f, ", ")?;
                }
                let val = data[r * cols + c];
                write!(f, "{val:8.4}")?;
            }
            if cols > print_cols {
                write!(f, ", ...")?;
            }
            write!(f, "]")?;
            if r < rows - 1 {
                writeln!(f, ",")?;
            }
        }
        if rows > max_rows {
            writeln!(f, "  ...")?;
        }
        return write!(f, "]");
    }

    write!(f, "[")?;
    let total = tensor.numel();
    let display_limit = total.min(16);
    for (i, &val) in data[0..display_limit].iter().enumerate() {
        let coords = linear_to_indices(i, &tensor.shape);
        if i > 0 {
            write!(f, ", ")?;
        }
        write!(f, "at {coords:?}: {val:.4}")?;
    }
    if total > display_limit {
        write!(f, ", ...")?;
    }
    write!(f, "]")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_formats_cleanly() {
        let s = Tensor::scalar(42.0);
        let s_str = format!("{s}");
        assert!(s_str.contains("42.0000"));
        assert!(s_str.contains("shape=[]"));

        let v = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
        let v_str = format!("{v}");
        assert!(v_str.contains("[1.0000, 2.0000, 3.0000]"));
        assert!(v_str.contains("shape=[3]"));

        let m = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let m_str = format!("{m}");
        assert!(m_str.contains("shape=[2, 2]"));
    }
}
