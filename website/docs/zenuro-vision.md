# `zenuro-vision`

**Path:** [`Zenuro/crates/zenuro-vision`](../Zenuro/crates/zenuro-vision)

Image loading/decoding (`image` crate PNG/JPEG/BMP/PPM) and differentiable 2D convolution, pooling, and batch normalization (`Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `Flatten`) implementing `zenuro_nn::Module`.

## Exports
- `load_image_chw(path, resize)` / `image_bytes_to_chw(bytes, resize)` -> `[3, H, W]` normalized `Tensor`
- `Conv2d::with_seed(in_channels, out_channels, kernel_size, stride, padding, seed)` (verified with `zenuro_autograd::gradcheck`)
- `MaxPool2d::new(kernel_size, stride)`
- `AvgPool2d::new(kernel_size, stride)`
- `BatchNorm2d::new(num_features)`
- `Flatten`
