use crate::decoded::{ArrayData, Audio, Graph, Image, Table};
use crate::error::{DataError, DataResult};
use zenuro_tensor::Tensor;

pub trait Transform {
    fn apply(&self, input: Tensor) -> DataResult<Tensor>;
}

#[derive(Debug, Clone, Copy)]
pub struct ScaleOffset {
    pub offset: f64,
    pub scale: f64,
}

impl ScaleOffset {
    pub fn unit_u8() -> Self {
        Self {
            offset: 0.0,
            scale: 1.0 / 255.0,
        }
    }
}

impl Transform for ScaleOffset {
    fn apply(&self, input: Tensor) -> DataResult<Tensor> {
        let shifted = if self.offset == 0.0 {
            input
        } else {
            input.add_scalar(-self.offset)
        };
        if self.scale == 1.0 {
            return Ok(shifted);
        }
        Ok(shifted.mul_scalar(self.scale))
    }
}

pub fn array_to_tensor(array: &ArrayData) -> DataResult<Tensor> {
    let vals = array.data.as_f64_vec()?;
    let shape = if array.shape.is_empty() {
        vec![1]
    } else {
        array.shape.clone()
    };
    Tensor::from_vec(vals, &shape).map_err(|e| DataError::Unsupported {
        format: "transform",
        feature: e.to_string(),
    })
}

pub fn image_to_tensor(image: &Image, normalize: bool, chw: bool) -> DataResult<Tensor> {
    let scale = if normalize { 1.0 / 255.0 } else { 1.0 };
    if !chw {
        let vals: Vec<f64> = image.pixels.iter().map(|&p| f64::from(p) * scale).collect();
        return Tensor::from_vec(vals, &[image.height, image.width, image.channels]).map_err(|e| {
            DataError::Unsupported {
                format: "transform",
                feature: e.to_string(),
            }
        });
    }

    let hw = image.height * image.width;
    let mut out = vec![0.0f64; image.channels * hw];
    for y in 0..image.height {
        for x in 0..image.width {
            let src = (y * image.width + x) * image.channels;
            let dst = y * image.width + x;
            for c in 0..image.channels {
                out[c * hw + dst] = f64::from(image.pixels[src + c]) * scale;
            }
        }
    }
    Tensor::from_vec(out, &[image.channels, image.height, image.width]).map_err(|e| {
        DataError::Unsupported {
            format: "transform",
            feature: e.to_string(),
        }
    })
}

pub fn audio_to_tensor(audio: &Audio) -> DataResult<Tensor> {
    let ch = usize::from(audio.channels.max(1));
    let frames = audio.samples.len() / ch;
    let vals: Vec<f64> = audio.samples.iter().map(|&s| f64::from(s)).collect();
    let shape = if ch == 1 {
        vec![frames]
    } else {
        vec![frames, ch]
    };
    Tensor::from_vec(vals, &shape).map_err(|e| DataError::Unsupported {
        format: "transform",
        feature: e.to_string(),
    })
}

pub fn graph_to_adjacency_tensor(graph: &Graph) -> DataResult<Tensor> {
    let n = graph.num_nodes;
    if n == 0 {
        return Err(DataError::ShapeMismatch {
            expected: vec![1, 1],
            got: vec![0, 0],
        });
    }
    let mut mat = vec![0.0f64; n * n];
    for &(u, v, w) in &graph.edges {
        mat[u * n + v] = w;
        if !graph.directed {
            mat[v * n + u] = w;
        }
    }
    Tensor::from_vec(mat, &[n, n]).map_err(|e| DataError::Unsupported {
        format: "transform",
        feature: e.to_string(),
    })
}

pub fn table_to_xy(
    table: &Table,
    feature_cols: &[usize],
    target_cols: &[usize],
) -> DataResult<(Tensor, Tensor)> {
    if table.rows.is_empty() || feature_cols.is_empty() || target_cols.is_empty() {
        return Err(DataError::ShapeMismatch {
            expected: vec![1, 1],
            got: vec![table.rows.len(), feature_cols.len()],
        });
    }
    let n = table.rows.len();
    let mut x_flat = Vec::with_capacity(n * feature_cols.len());
    let mut y_flat = Vec::with_capacity(n * target_cols.len());
    for row in &table.rows {
        for &c in feature_cols {
            let cell = row.get(c).ok_or_else(|| DataError::ShapeMismatch {
                expected: vec![c + 1],
                got: vec![row.len()],
            })?;
            x_flat.push(cell.as_f64()?);
        }
        for &c in target_cols {
            let cell = row.get(c).ok_or_else(|| DataError::ShapeMismatch {
                expected: vec![c + 1],
                got: vec![row.len()],
            })?;
            y_flat.push(cell.as_f64()?);
        }
    }
    let x =
        Tensor::from_vec(x_flat, &[n, feature_cols.len()]).map_err(|e| DataError::Unsupported {
            format: "transform",
            feature: e.to_string(),
        })?;
    let y =
        Tensor::from_vec(y_flat, &[n, target_cols.len()]).map_err(|e| DataError::Unsupported {
            format: "transform",
            feature: e.to_string(),
        })?;
    Ok((x, y))
}
