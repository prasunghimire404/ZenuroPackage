use crate::engine::{InferError, InferResult};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use zenuro_autograd::{no_grad, Var};
use zenuro_nn::{Module, Softmax};
use zenuro_tensor::Tensor;

pub const SUPPORTED_ONNX_OPS: &[&str] = &[
    "Identity",
    "Add",
    "Sub",
    "Mul",
    "MatMul",
    "Gemm",
    "Relu",
    "Sigmoid",
    "Tanh",
    "Softmax",
    "Clip",
    "Reshape",
    "Flatten",
    "Transpose",
    "Gather",
    "LayerNormalization",
    "Conv",
];

#[derive(Debug, Clone)]
pub struct OnnxNode {
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, OnnxAttr>,
}

#[derive(Debug, Clone)]
pub enum OnnxAttr {
    Float(f64),
    Int(i64),
    Ints(Vec<i64>),
}

#[derive(Debug, Clone)]
pub struct OnnxModel {
    pub ir_version: i64,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
    pub initializers: BTreeMap<String, Tensor>,
    pub nodes: Vec<OnnxNode>,
}

impl OnnxModel {
    pub fn from_file<P: AsRef<Path>>(path: P) -> InferResult<Self> {
        let bytes = fs::read(path).map_err(|e| InferError::OnnxParse(e.to_string()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> InferResult<Self> {
        let mut ir_version = 0i64;
        let mut graph_bytes: Option<&[u8]> = None;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let (field, wire) = read_tag(bytes, &mut pos)?;
            match (field, wire) {
                (1, 0) => ir_version = read_varint(bytes, &mut pos)? as i64,
                (7, 2) => graph_bytes = Some(read_bytes_len(bytes, &mut pos)?),
                (_, w) => skip_field(bytes, &mut pos, w)?,
            }
        }
        let gb = graph_bytes.ok_or_else(|| InferError::OnnxParse("missing GraphProto".into()))?;
        parse_graph(gb, ir_version)
    }

    pub fn run(&self, inputs: &[(&str, Tensor)]) -> InferResult<Tensor> {
        let mut env: BTreeMap<String, Tensor> = self.initializers.clone();
        for (name, tensor) in inputs {
            env.insert((*name).to_string(), tensor.clone());
        }

        for node in &self.nodes {
            let get = |idx: usize| -> InferResult<&Tensor> {
                let name = node.inputs.get(idx).ok_or_else(|| {
                    InferError::OnnxParse(format!("op '{}' missing input #{idx}", node.op_type))
                })?;
                env.get(name).ok_or_else(|| {
                    InferError::OnnxParse(format!(
                        "missing tensor '{name}' for op '{}'",
                        node.op_type
                    ))
                })
            };

            let out = match node.op_type.as_str() {
                "Identity" => get(0)?.clone(),
                "Add" => get(0)?.add(get(1)?)?,
                "Sub" => get(0)?.sub(get(1)?)?,
                "Mul" => get(0)?.mul(get(1)?)?,
                "MatMul" => get(0)?.matmul(get(1)?)?,
                "Gemm" => {
                    let trans_a = matches!(node.attrs.get("transA"), Some(OnnxAttr::Int(1)));
                    let trans_b = matches!(node.attrs.get("transB"), Some(OnnxAttr::Int(1)));
                    let alpha = match node.attrs.get("alpha") {
                        Some(OnnxAttr::Float(v)) => *v,
                        _ => 1.0,
                    };
                    let beta = match node.attrs.get("beta") {
                        Some(OnnxAttr::Float(v)) => *v,
                        _ => 1.0,
                    };
                    let a = if trans_a {
                        get(0)?.t()?
                    } else {
                        get(0)?.clone()
                    };
                    let b = if trans_b {
                        get(1)?.t()?
                    } else {
                        get(1)?.clone()
                    };
                    let mut prod = a.matmul(&b)?;
                    if (alpha - 1.0).abs() > f64::EPSILON {
                        prod = prod.mul_scalar(alpha);
                    }
                    if node.inputs.len() >= 3 && !node.inputs[2].is_empty() {
                        let c = get(2)?;
                        let scaled_c = if (beta - 1.0).abs() > f64::EPSILON {
                            c.mul_scalar(beta)
                        } else {
                            c.clone()
                        };
                        prod = prod.add(&scaled_c)?;
                    }
                    prod
                }
                "Relu" => no_grad(|| {
                    zenuro_core::Result::Ok(Var::from_tensor(get(0)?.clone()).relu().data())
                })?,
                "Sigmoid" => no_grad(|| {
                    zenuro_core::Result::Ok(Var::from_tensor(get(0)?.clone()).sigmoid().data())
                })?,
                "Tanh" => no_grad(|| {
                    zenuro_core::Result::Ok(Var::from_tensor(get(0)?.clone()).tanh().data())
                })?,
                "Softmax" => {
                    let t = get(0)?;
                    let raw_axis = match node.attrs.get("axis") {
                        Some(OnnxAttr::Int(a)) => *a,
                        _ => -1,
                    };
                    let ndim = t.ndim() as i64;
                    let axis = if raw_axis < 0 {
                        ndim + raw_axis
                    } else {
                        raw_axis
                    };
                    if axis < 0 || axis >= ndim {
                        return Err(InferError::OnnxParse(format!(
                            "invalid softmax axis {raw_axis}"
                        )));
                    }
                    no_grad(|| {
                        Softmax::new(axis as usize)
                            .forward(&Var::from_tensor(t.clone()))
                            .map(|v| v.data())
                    })?
                }
                "Clip" => {
                    let t = get(0)?;
                    let min = match node.attrs.get("min") {
                        Some(OnnxAttr::Float(v)) => *v,
                        _ => f64::NEG_INFINITY,
                    };
                    let max = match node.attrs.get("max") {
                        Some(OnnxAttr::Float(v)) => *v,
                        _ => f64::INFINITY,
                    };
                    t.clamp(min, max)
                }
                "Flatten" => {
                    let t = get(0)?;
                    let raw_axis = match node.attrs.get("axis") {
                        Some(OnnxAttr::Int(a)) => *a,
                        _ => 1,
                    };
                    let ndim = t.ndim() as i64;
                    let axis = if raw_axis < 0 {
                        ndim + raw_axis
                    } else {
                        raw_axis
                    };
                    if axis < 0 || axis > ndim {
                        return Err(InferError::OnnxParse(format!(
                            "invalid Flatten axis {raw_axis}"
                        )));
                    }
                    let ax = axis as usize;
                    let outer: usize = t.shape()[..ax].iter().product();
                    let inner: usize = t.shape()[ax..].iter().product();
                    t.reshape(&[outer, inner])?
                }
                "Reshape" => {
                    let t = get(0)?;
                    let shape_t = get(1)?;
                    let total = t.numel();
                    let mut target = Vec::with_capacity(shape_t.numel());
                    let mut infer_idx = None;
                    let mut known_prod = 1usize;
                    for (idx, &v) in shape_t.as_slice().iter().enumerate() {
                        let d = v.round() as i64;
                        if d == -1 {
                            if infer_idx.is_some() {
                                return Err(InferError::OnnxParse(
                                    "Reshape allows at most one -1 dim".into(),
                                ));
                            }
                            infer_idx = Some(idx);
                            target.push(0);
                        } else if d == 0 {
                            let orig = t.shape().get(idx).copied().ok_or_else(|| {
                                InferError::OnnxParse("Reshape 0 dim out of bounds".into())
                            })?;
                            known_prod *= orig;
                            target.push(orig);
                        } else if d > 0 {
                            let u = d as usize;
                            known_prod *= u;
                            target.push(u);
                        } else {
                            return Err(InferError::OnnxParse(format!("invalid Reshape dim {d}")));
                        }
                    }
                    if let Some(i) = infer_idx {
                        if known_prod == 0 || !total.is_multiple_of(known_prod) {
                            return Err(InferError::OnnxParse(
                                "cannot infer Reshape -1 dim".into(),
                            ));
                        }
                        target[i] = total / known_prod;
                    }
                    t.reshape(&target)?
                }
                "Transpose" => {
                    let t = get(0)?;
                    let perm: Vec<usize> = match node.attrs.get("perm") {
                        Some(OnnxAttr::Ints(dims)) => dims.iter().map(|&d| d as usize).collect(),
                        _ => (0..t.ndim()).rev().collect(),
                    };
                    t.permute(&perm)?
                }
                "Gather" => {
                    let data = get(0)?;
                    let indices_t = get(1)?;
                    let raw_axis = match node.attrs.get("axis") {
                        Some(OnnxAttr::Int(a)) => *a,
                        _ => 0,
                    };
                    let ndim = data.ndim() as i64;
                    let axis = if raw_axis < 0 {
                        ndim + raw_axis
                    } else {
                        raw_axis
                    };
                    if axis < 0 || axis >= ndim {
                        return Err(InferError::OnnxParse(format!(
                            "invalid Gather axis {raw_axis}"
                        )));
                    }
                    let ax = axis as usize;
                    let dim_len = data.shape()[ax] as i64;
                    let idx_vec: Vec<usize> = indices_t
                        .as_slice()
                        .iter()
                        .map(|&v| {
                            let raw = v.round() as i64;
                            let norm = if raw < 0 { dim_len + raw } else { raw };
                            if norm < 0 || norm >= dim_len {
                                Err(InferError::OnnxParse(format!(
                                    "Gather index {raw} out of bounds for len {dim_len}"
                                )))
                            } else {
                                Ok(norm as usize)
                            }
                        })
                        .collect::<InferResult<Vec<_>>>()?;
                    let gathered = data.index_select(ax, &idx_vec)?;
                    if indices_t.ndim() == 0 {
                        gathered.squeeze(Some(ax))?
                    } else if indices_t.ndim() > 1 {
                        let mut out_shape = Vec::new();
                        out_shape.extend_from_slice(&data.shape()[..ax]);
                        out_shape.extend_from_slice(indices_t.shape());
                        out_shape.extend_from_slice(&data.shape()[ax + 1..]);
                        gathered.reshape(&out_shape)?
                    } else {
                        gathered
                    }
                }
                "LayerNormalization" | "LayerNorm" => {
                    let x = get(0)?;
                    let scale = get(1)?;
                    let bias = if node.inputs.len() >= 3 && !node.inputs[2].is_empty() {
                        Some(get(2)?)
                    } else {
                        None
                    };
                    let eps = match node.attrs.get("epsilon") {
                        Some(OnnxAttr::Float(v)) => *v,
                        _ => 1e-5,
                    };
                    let raw_axis = match node.attrs.get("axis") {
                        Some(OnnxAttr::Int(a)) => *a,
                        _ => -1,
                    };
                    let ndim = x.ndim() as i64;
                    let axis = if raw_axis < 0 {
                        ndim + raw_axis
                    } else {
                        raw_axis
                    };
                    if axis < 0 || axis >= ndim {
                        return Err(InferError::OnnxParse(format!(
                            "invalid LayerNorm axis {raw_axis}"
                        )));
                    }
                    let ax = axis as usize;
                    let outer: usize = x.shape()[..ax].iter().product();
                    let inner: usize = x.shape()[ax..].iter().product();
                    let xs = x.as_slice();
                    let ss = scale.as_slice();
                    let bs = bias.map(Tensor::as_slice);
                    if ss.len() != inner || bs.is_some_and(|b| b.len() != inner) {
                        return Err(InferError::OnnxParse(
                            "LayerNormalization scale/bias size mismatch".into(),
                        ));
                    }
                    let mut out = Vec::with_capacity(xs.len());
                    for row in xs.chunks_exact(inner).take(outer) {
                        let mean = row.iter().sum::<f64>() / (inner as f64);
                        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
                            / (inner as f64);
                        let inv_std = 1.0 / (var + eps).sqrt();
                        for (i, &v) in row.iter().enumerate() {
                            let norm = (v - mean) * inv_std * ss[i] + bs.map_or(0.0, |b| b[i]);
                            out.push(norm);
                        }
                    }
                    Tensor::from_vec(out, x.shape())?
                }
                "Conv" => run_onnx_conv(
                    get(0)?,
                    get(1)?,
                    if node.inputs.len() >= 3 && !node.inputs[2].is_empty() {
                        Some(get(2)?)
                    } else {
                        None
                    },
                    &node.attrs,
                )?,
                other => return Err(InferError::UnsupportedOnnxOp(other.to_string())),
            };

            let out_name = node.outputs.first().ok_or_else(|| {
                InferError::OnnxParse(format!("op '{}' has no output", node.op_type))
            })?;
            env.insert(out_name.clone(), out);
        }

        let target = self
            .output_names
            .first()
            .ok_or_else(|| InferError::OnnxParse("graph defines no outputs".into()))?;
        env.get(target)
            .cloned()
            .ok_or_else(|| InferError::OnnxParse(format!("missing graph output '{target}'")))
    }
}

pub fn encode_onnx_mlp(
    layers: &[(&str, &Tensor, &Tensor, Option<&str>)],
    input_name: &str,
    output_name: &str,
) -> Vec<u8> {
    let mut graph_buf = Vec::new();
    let mut cur_name = input_name.to_string();

    write_len_field(&mut graph_buf, 11, value_info_proto(input_name).as_slice());

    for (idx, (prefix, w, b, act)) in layers.iter().enumerate() {
        let w_name = format!("{prefix}_w");
        let b_name = format!("{prefix}_b");
        write_len_field(&mut graph_buf, 5, tensor_proto(&w_name, w).as_slice());
        write_len_field(&mut graph_buf, 5, tensor_proto(&b_name, b).as_slice());

        let gemm_out = if act.is_none() && idx + 1 == layers.len() {
            output_name.to_string()
        } else {
            format!("{prefix}_linear")
        };
        let node = node_proto("Gemm", &[&cur_name, &w_name, &b_name], &[&gemm_out]);
        write_len_field(&mut graph_buf, 1, &node);
        cur_name = gemm_out;

        if let Some(op) = act {
            let act_out = if idx + 1 == layers.len() {
                output_name.to_string()
            } else {
                format!("{prefix}_{op}")
            };
            let act_node = node_proto(op, &[&cur_name], &[&act_out]);
            write_len_field(&mut graph_buf, 1, &act_node);
            cur_name = act_out;
        }
    }

    write_len_field(&mut graph_buf, 12, value_info_proto(output_name).as_slice());

    let mut model_buf = Vec::new();
    write_tag(&mut model_buf, 1, 0);
    write_varint(&mut model_buf, 8);
    write_len_field(&mut model_buf, 7, &graph_buf);
    model_buf
}

fn parse_graph(bytes: &[u8], ir_version: i64) -> InferResult<OnnxModel> {
    let mut nodes = Vec::new();
    let mut initializers = BTreeMap::new();
    let mut input_names = Vec::new();
    let mut output_names = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field, wire) = read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (1, 2) => nodes.push(parse_node(read_bytes_len(bytes, &mut pos)?)?),
            (5, 2) => {
                let (name, tensor) = parse_tensor_proto(read_bytes_len(bytes, &mut pos)?)?;
                initializers.insert(name, tensor);
            }
            (11, 2) => {
                if let Some(name) = parse_name_only(read_bytes_len(bytes, &mut pos)?)? {
                    input_names.push(name);
                }
            }
            (12, 2) => {
                if let Some(name) = parse_name_only(read_bytes_len(bytes, &mut pos)?)? {
                    output_names.push(name);
                }
            }
            (_, w) => skip_field(bytes, &mut pos, w)?,
        }
    }

    Ok(OnnxModel {
        ir_version,
        input_names,
        output_names,
        initializers,
        nodes,
    })
}

fn parse_node(bytes: &[u8]) -> InferResult<OnnxNode> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut op_type = String::new();
    let mut attrs = BTreeMap::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field, wire) = read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (1, 2) => inputs.push(read_string(bytes, &mut pos)?),
            (2, 2) => outputs.push(read_string(bytes, &mut pos)?),
            (4, 2) => op_type = read_string(bytes, &mut pos)?,
            (5, 2) => {
                let (k, v) = parse_attr(read_bytes_len(bytes, &mut pos)?)?;
                if let Some(val) = v {
                    attrs.insert(k, val);
                }
            }
            (_, w) => skip_field(bytes, &mut pos, w)?,
        }
    }

    Ok(OnnxNode {
        op_type,
        inputs,
        outputs,
        attrs,
    })
}

fn parse_attr(bytes: &[u8]) -> InferResult<(String, Option<OnnxAttr>)> {
    let mut name = String::new();
    let mut attr_val = None;
    let mut ints = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (1, 2) => name = read_string(bytes, &mut pos)?,
            (2, 5) => attr_val = Some(OnnxAttr::Float(f64::from(read_f32_le(bytes, &mut pos)?))),
            (3, 0) => attr_val = Some(OnnxAttr::Int(read_varint(bytes, &mut pos)? as i64)),
            (8, 0) => ints.push(read_varint(bytes, &mut pos)? as i64),
            (8, 2) => {
                let packed = read_bytes_len(bytes, &mut pos)?;
                let mut p = 0;
                while p < packed.len() {
                    ints.push(read_varint(packed, &mut p)? as i64);
                }
            }
            (_, w) => skip_field(bytes, &mut pos, w)?,
        }
    }
    if attr_val.is_none() && !ints.is_empty() {
        attr_val = Some(OnnxAttr::Ints(ints));
    }
    Ok((name, attr_val))
}

fn run_onnx_conv(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    attrs: &BTreeMap<String, OnnxAttr>,
) -> InferResult<Tensor> {
    if x.ndim() != 4 || w.ndim() != 4 {
        return Err(InferError::OnnxParse(
            "Conv requires 4D NCHW input and 4D OIHW weights".into(),
        ));
    }
    let (n, c_in, h, width) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (c_out, w_cin, kh, kw) = (w.shape()[0], w.shape()[1], w.shape()[2], w.shape()[3]);
    if c_in != w_cin {
        return Err(InferError::OnnxParse("Conv channel count mismatch".into()));
    }
    let (stride_h, stride_w) = match attrs.get("strides") {
        Some(OnnxAttr::Ints(v)) if v.len() >= 2 => (v[0].max(1) as usize, v[1].max(1) as usize),
        _ => (1, 1),
    };
    let (pad_top, pad_left, pad_bot, pad_right) = match attrs.get("pads") {
        Some(OnnxAttr::Ints(v)) if v.len() >= 4 => (
            v[0].max(0) as usize,
            v[1].max(0) as usize,
            v[2].max(0) as usize,
            v[3].max(0) as usize,
        ),
        _ => (0, 0, 0, 0),
    };
    let h_out = (h + pad_top + pad_bot).saturating_sub(kh) / stride_h + 1;
    let w_out = (width + pad_left + pad_right).saturating_sub(kw) / stride_w + 1;
    let xs = x.as_slice();
    let ws = w.as_slice();
    let bs = bias.map(Tensor::as_slice);
    let mut out = vec![0.0f64; n * c_out * h_out * w_out];

    for b in 0..n {
        for oc in 0..c_out {
            let b_val = bs.map_or(0.0, |bv| bv[oc]);
            for oy in 0..h_out {
                for ox in 0..w_out {
                    let mut acc = b_val;
                    for ic in 0..c_in {
                        for ky in 0..kh {
                            let iy_s = (oy * stride_h + ky) as isize - pad_top as isize;
                            if iy_s < 0 || iy_s >= h as isize {
                                continue;
                            }
                            let iy = iy_s as usize;
                            for kx in 0..kw {
                                let ix_s = (ox * stride_w + kx) as isize - pad_left as isize;
                                if ix_s < 0 || ix_s >= width as isize {
                                    continue;
                                }
                                let ix = ix_s as usize;
                                acc += xs[((b * c_in + ic) * h + iy) * width + ix]
                                    * ws[((oc * c_in + ic) * kh + ky) * kw + kx];
                            }
                        }
                    }
                    out[((b * c_out + oc) * h_out + oy) * w_out + ox] = acc;
                }
            }
        }
    }
    Ok(Tensor::from_vec(out, &[n, c_out, h_out, w_out])?)
}

fn parse_tensor_proto(bytes: &[u8]) -> InferResult<(String, Tensor)> {
    let mut dims = Vec::new();
    let mut data_type = 1i64;
    let mut f32_vals = Vec::new();
    let mut f64_vals = Vec::new();
    let mut i64_vals = Vec::new();
    let mut raw_data: Option<&[u8]> = None;
    let mut name = String::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (field, wire) = read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (1, 0) => dims.push(read_varint(bytes, &mut pos)? as usize),
            (1, 2) => {
                let packed = read_bytes_len(bytes, &mut pos)?;
                let mut p = 0;
                while p < packed.len() {
                    dims.push(read_varint(packed, &mut p)? as usize);
                }
            }
            (2, 0) => data_type = read_varint(bytes, &mut pos)? as i64,
            (4, 5) => f32_vals.push(read_f32_le(bytes, &mut pos)?),
            (4, 2) => {
                let packed = read_bytes_len(bytes, &mut pos)?;
                for &b in packed.as_chunks::<4>().0 {
                    f32_vals.push(f32::from_le_bytes(b));
                }
            }
            (7, 0) => i64_vals.push(read_varint(bytes, &mut pos)? as i64),
            (7, 2) => {
                let packed = read_bytes_len(bytes, &mut pos)?;
                let mut p = 0;
                while p < packed.len() {
                    i64_vals.push(read_varint(packed, &mut p)? as i64);
                }
            }
            (8, 2) => name = read_string(bytes, &mut pos)?,
            (9, 2) => raw_data = Some(read_bytes_len(bytes, &mut pos)?),
            (10, 1) => f64_vals.push(read_f64_le(bytes, &mut pos)?),
            (_, w) => skip_field(bytes, &mut pos, w)?,
        }
    }

    let data: Vec<f64> = if let Some(raw) = raw_data {
        match data_type {
            1 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| f64::from(f32::from_le_bytes(b)))
                .collect(),
            6 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(|b| f64::from(i32::from_le_bytes(b)))
                .collect(),
            7 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(|b| i64::from_le_bytes(b) as f64)
                .collect(),
            11 => raw
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect(),
            other => {
                return Err(InferError::OnnxParse(format!(
                    "unsupported TensorProto raw data_type {other}"
                )));
            }
        }
    } else if !f64_vals.is_empty() {
        f64_vals
    } else if !i64_vals.is_empty() {
        i64_vals.into_iter().map(|v| v as f64).collect()
    } else {
        f32_vals.into_iter().map(f64::from).collect()
    };

    if dims.is_empty() {
        dims.push(data.len());
    }
    let tensor = Tensor::from_vec(data, &dims)?;
    Ok((name, tensor))
}

fn parse_name_only(bytes: &[u8]) -> InferResult<Option<String>> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = read_tag(bytes, &mut pos)?;
        if field == 1 && wire == 2 {
            return Ok(Some(read_string(bytes, &mut pos)?));
        }
        skip_field(bytes, &mut pos, wire)?;
    }
    Ok(None)
}

fn value_info_proto(name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    write_len_field(&mut out, 1, name.as_bytes());
    out
}

fn node_proto(op_type: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for inp in inputs {
        write_len_field(&mut out, 1, inp.as_bytes());
    }
    for o in outputs {
        write_len_field(&mut out, 2, o.as_bytes());
    }
    write_len_field(&mut out, 4, op_type.as_bytes());
    out
}

fn tensor_proto(name: &str, t: &Tensor) -> Vec<u8> {
    let mut out = Vec::new();
    for &d in t.shape() {
        write_tag(&mut out, 1, 0);
        write_varint(&mut out, d as u64);
    }
    write_tag(&mut out, 2, 0);
    write_varint(&mut out, 11);
    write_len_field(&mut out, 8, name.as_bytes());
    let mut raw = Vec::with_capacity(t.numel() * 8);
    for &v in t.as_slice() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_len_field(&mut out, 9, &raw);
    out
}

fn read_tag(bytes: &[u8], pos: &mut usize) -> InferResult<(u32, u8)> {
    let v = read_varint(bytes, pos)?;
    Ok(((v >> 3) as u32, (v & 0x7) as u8))
}

fn read_varint(bytes: &[u8], pos: &mut usize) -> InferResult<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        result |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err(InferError::OnnxParse("varint overflow".into()));
        }
    }
    Err(InferError::OnnxParse("unexpected EOF in varint".into()))
}

fn read_bytes_len<'a>(bytes: &'a [u8], pos: &mut usize) -> InferResult<&'a [u8]> {
    let len = read_varint(bytes, pos)? as usize;
    let end = pos
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| InferError::OnnxParse("length-delimited field out of bounds".into()))?;
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

fn read_string(bytes: &[u8], pos: &mut usize) -> InferResult<String> {
    let raw = read_bytes_len(bytes, pos)?;
    std::str::from_utf8(raw)
        .map(str::to_string)
        .map_err(|e| InferError::OnnxParse(format!("invalid UTF-8 string: {e}")))
}

fn read_f32_le(bytes: &[u8], pos: &mut usize) -> InferResult<f32> {
    if *pos + 4 > bytes.len() {
        return Err(InferError::OnnxParse("unexpected EOF reading f32".into()));
    }
    let v = f32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]);
    *pos += 4;
    Ok(v)
}

fn read_f64_le(bytes: &[u8], pos: &mut usize) -> InferResult<f64> {
    if *pos + 8 > bytes.len() {
        return Err(InferError::OnnxParse("unexpected EOF reading f64".into()));
    }
    let v = f64::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
        bytes[*pos + 4],
        bytes[*pos + 5],
        bytes[*pos + 6],
        bytes[*pos + 7],
    ]);
    *pos += 8;
    Ok(v)
}

fn skip_field(bytes: &[u8], pos: &mut usize, wire: u8) -> InferResult<()> {
    match wire {
        0 => {
            read_varint(bytes, pos)?;
        }
        1 => {
            if *pos + 8 > bytes.len() {
                return Err(InferError::OnnxParse("EOF skipping 64-bit field".into()));
            }
            *pos += 8;
        }
        2 => {
            read_bytes_len(bytes, pos)?;
        }
        5 => {
            if *pos + 4 > bytes.len() {
                return Err(InferError::OnnxParse("EOF skipping 32-bit field".into()));
            }
            *pos += 4;
        }
        other => {
            return Err(InferError::OnnxParse(format!(
                "unsupported wire type {other}"
            )));
        }
    }
    Ok(())
}

fn write_tag(buf: &mut Vec<u8>, field: u32, wire: u8) {
    write_varint(buf, (u64::from(field) << 3) | u64::from(wire));
}

fn write_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn write_len_field(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    write_tag(buf, field, 2);
    write_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Predictor;
    use zenuro_autograd::Var;
    use zenuro_core::{Device, Tolerance};
    use zenuro_io::{save_checkpoint, CheckpointMetadata};
    use zenuro_nn::{Linear, Module, Sequential, Tanh};

    #[test]
    fn checkpoint_predictor_and_batched_inference_match() {
        let model = Sequential::new()
            .add(Linear::with_seed(4, 16, 1).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(16, 2, 2).unwrap());

        let dir = std::env::temp_dir().join("zenuro_infer_ckpt_test.safetensors");
        let meta = CheckpointMetadata::new("mlp_test", 7, serde_json::json!({"in": 4, "out": 2}));
        save_checkpoint(&dir, &model, &meta).unwrap();

        let fresh = Sequential::new()
            .add(Linear::with_seed(4, 16, 99).unwrap())
            .add(Tanh)
            .add(Linear::with_seed(16, 2, 98).unwrap());
        let predictor = Predictor::from_checkpoint(&dir, fresh, Device::Cpu).unwrap();

        let x = Tensor::arange(0.0, 20.0, 1.0)
            .unwrap()
            .reshape(&[5, 4])
            .unwrap()
            .on(Device::Cpu)
            .unwrap();
        let full = predictor.predict(&x).unwrap();
        let batched = predictor.predict_batched(&x, 2).unwrap();
        assert_eq!(full.shape(), &[5, 2]);
        assert_eq!(full.shape(), batched.shape());
        for (&a, &b) in full.as_slice().iter().zip(batched.as_slice()) {
            assert!(Tolerance::F64_DEFAULT.is_close(a, b));
        }

        assert!(predictor.predict_batched(&x, 0).is_err());
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn onnx_mlp_import_matches_zenuro_nn() {
        let l1 = Linear::with_seed(2, 4, 21).unwrap();
        let l2 = Linear::with_seed(4, 1, 22).unwrap();

        let l1_w = l1.weight.data().t().unwrap();
        let l1_b = l1.bias.as_ref().unwrap().data();
        let l2_w = l2.weight.data().t().unwrap();
        let l2_b = l2.bias.as_ref().unwrap().data();

        let onnx_bytes = encode_onnx_mlp(
            &[
                ("l1", &l1_w, &l1_b, Some("Tanh")),
                ("l2", &l2_w, &l2_b, None),
            ],
            "x",
            "y",
        );
        let model_onnx = OnnxModel::from_bytes(&onnx_bytes).unwrap();

        let seq = Sequential::new().add(l1).add(Tanh).add(l2);
        let x = Tensor::from_slice(&[0.0, 1.0, 1.0, 0.0, 0.5, -0.5], &[3, 2]).unwrap();

        let y_seq = seq.forward(&Var::from_tensor(x.clone())).unwrap().data();
        let y_onnx = model_onnx.run(&[("x", x)]).unwrap();

        assert_eq!(y_seq.shape(), y_onnx.shape());
        for (&a, &b) in y_seq.as_slice().iter().zip(y_onnx.as_slice()) {
            assert!(Tolerance::F64_DEFAULT.is_close(a, b));
        }
    }

    #[test]
    fn onnx_conv_reshape_transpose_layernorm_gather_work() {
        let mut init = BTreeMap::new();
        init.insert(
            "conv_w".into(),
            Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 2, 2]).unwrap(),
        );
        init.insert(
            "shape".into(),
            Tensor::from_slice(&[1.0, 4.0], &[2]).unwrap(),
        );
        init.insert("scale".into(), Tensor::ones(&[4]));
        init.insert("idx".into(), Tensor::from_slice(&[0.0, 3.0], &[2]).unwrap());

        let mut tp_attrs = BTreeMap::new();
        tp_attrs.insert("perm".into(), OnnxAttr::Ints(vec![1, 0]));
        let mut g_attrs = BTreeMap::new();
        g_attrs.insert("axis".into(), OnnxAttr::Int(0));

        let model = OnnxModel {
            ir_version: 8,
            input_names: vec!["x".into()],
            output_names: vec!["out".into()],
            initializers: init,
            nodes: vec![
                OnnxNode {
                    op_type: "Conv".into(),
                    inputs: vec!["x".into(), "conv_w".into()],
                    outputs: vec!["c".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    op_type: "Reshape".into(),
                    inputs: vec!["c".into(), "shape".into()],
                    outputs: vec!["r".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    op_type: "LayerNormalization".into(),
                    inputs: vec!["r".into(), "scale".into()],
                    outputs: vec!["ln".into()],
                    attrs: BTreeMap::new(),
                },
                OnnxNode {
                    op_type: "Transpose".into(),
                    inputs: vec!["ln".into()],
                    outputs: vec!["tp".into()],
                    attrs: tp_attrs,
                },
                OnnxNode {
                    op_type: "Gather".into(),
                    inputs: vec!["tp".into(), "idx".into()],
                    outputs: vec!["out".into()],
                    attrs: g_attrs,
                },
            ],
        };

        let x = Tensor::from_slice(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            &[1, 1, 3, 3],
        )
        .unwrap();
        let out = model.run(&[("x", x)]).unwrap();
        assert_eq!(out.shape(), &[2, 1]);
    }
}
