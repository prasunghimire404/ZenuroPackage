use std::path::Path;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

pub fn load_image_chw<P: AsRef<Path>>(path: P, resize: Option<(u32, u32)>) -> Result<Tensor> {
    let img = image::open(path.as_ref())
        .map_err(|e| Error::InvalidConfig(format!("failed to load image: {e}")))?;
    dynamic_image_to_chw(img, resize)
}

pub fn image_bytes_to_chw(bytes: &[u8], resize: Option<(u32, u32)>) -> Result<Tensor> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| Error::InvalidConfig(format!("failed to decode image bytes: {e}")))?;
    dynamic_image_to_chw(img, resize)
}

fn dynamic_image_to_chw(
    mut img: image::DynamicImage,
    resize: Option<(u32, u32)>,
) -> Result<Tensor> {
    if let Some((w, h)) = resize {
        img = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
    }
    let rgb = img.to_rgb8();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let hw = h * w;
    let mut chw = vec![0.0f64; 3 * hw];
    for y in 0..h {
        for x in 0..w {
            let p = rgb.get_pixel(x as u32, y as u32);
            let idx = y * w + x;
            chw[idx] = f64::from(p[0]) / 255.0;
            chw[hw + idx] = f64::from(p[1]) / 255.0;
            chw[2 * hw + idx] = f64::from(p[2]) / 255.0;
        }
    }
    Tensor::from_vec(chw, &[3, h, w])
}
