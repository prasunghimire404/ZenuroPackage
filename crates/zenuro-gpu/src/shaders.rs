pub const ELEMENTWISE_WGSL: &str = r#"
struct Params {
    len: u32,
    op: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.len) {
        return;
    }
    let va = a[idx];
    let vb = b[idx];
    if (params.op == 0u) {
        out[idx] = va + vb;
    } else if (params.op == 1u) {
        out[idx] = va - vb;
    } else if (params.op == 2u) {
        out[idx] = va * vb;
    } else {
        out[idx] = va / vb;
    }
}
"#;

pub const REDUCE_WGSL: &str = r#"
struct Params {
    len: u32,
    op: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> shared_data: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let tid = lid.x;
    let idx = gid.x;
    if (idx < params.len) {
        shared_data[tid] = input[idx];
    } else {
        shared_data[tid] = select(-3.4028234e38, 0.0, params.op == 0u);
    }
    workgroupBarrier();

    var stride: u32 = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            if (params.op == 0u) {
                shared_data[tid] = shared_data[tid] + shared_data[tid + stride];
            } else {
                shared_data[tid] = max(shared_data[tid], shared_data[tid + stride]);
            }
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        output[wid.x] = shared_data[0];
    }
}
"#;

pub const MATMUL_WGSL: &str = r#"
struct Params {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= params.m || col >= params.n) {
        return;
    }
    var acc: f32 = 0.0;
    for (var p: u32 = 0u; p < params.k; p = p + 1u) {
        acc = acc + a[row * params.k + p] * b[p * params.n + col];
    }
    c[row * params.n + col] = acc;
}
"#;

pub const SOFTMAX_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.rows) {
        return;
    }
    let base = row * params.cols;
    var max_val: f32 = input[base];
    for (var c: u32 = 1u; c < params.cols; c = c + 1u) {
        max_val = max(max_val, input[base + c]);
    }
    var sum_exp: f32 = 0.0;
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        let e = exp(input[base + c] - max_val);
        output[base + c] = e;
        sum_exp = sum_exp + e;
    }
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        output[base + c] = output[base + c] / sum_exp;
    }
}
"#;
