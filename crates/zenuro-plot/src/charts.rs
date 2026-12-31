use plotters::prelude::*;
use std::path::Path;
use zenuro_core::{Error, Result};

fn write_svg<P: AsRef<Path>>(path: P, svg: &str) -> Result<()> {
    if let Some(parent) = path.as_ref().parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::InvalidConfig(format!("create plot dir failed: {e}")))?;
    }
    std::fs::write(path, svg).map_err(|e| Error::InvalidConfig(format!("write svg failed: {e}")))
}

fn map_plot_err<E: std::fmt::Display>(ctx: &str, err: E) -> Error {
    Error::InvalidConfig(format!("{ctx}: {err}"))
}

pub fn render_loss_svg(
    title: &str,
    train_losses: &[f64],
    val_losses: Option<&[f64]>,
    width: u32,
    height: u32,
) -> Result<String> {
    if train_losses.is_empty() {
        return Err(Error::EmptyTensor);
    }
    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (width, height)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut all_vals: Vec<f64> = train_losses.to_vec();
        if let Some(val) = val_losses {
            all_vals.extend_from_slice(val);
        }
        let max_len = train_losses
            .len()
            .max(val_losses.map_or(0, <[f64]>::len))
            .max(1);
        let y_min = all_vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min)
            .min(0.0);
        let y_max = all_vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
            .max(y_min + 1e-6);

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20))
            .margin(14)
            .x_label_area_size(34)
            .y_label_area_size(52)
            .build_cartesian_2d(0usize..max_len, y_min..y_max)
            .map_err(|e| map_plot_err("chart build", e))?;

        chart
            .configure_mesh()
            .x_desc("Epoch")
            .y_desc("Value")
            .draw()
            .map_err(|e| map_plot_err("mesh draw", e))?;

        chart
            .draw_series(LineSeries::new(
                train_losses.iter().copied().enumerate(),
                BLUE.stroke_width(2),
            ))
            .map_err(|e| map_plot_err("series draw", e))?
            .label("train")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 15, y)], BLUE));

        if let Some(val) = val_losses {
            if !val.is_empty() {
                chart
                    .draw_series(LineSeries::new(
                        val.iter().copied().enumerate(),
                        RED.stroke_width(2),
                    ))
                    .map_err(|e| map_plot_err("val series draw", e))?
                    .label("val")
                    .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 15, y)], RED));
            }
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()
            .map_err(|e| map_plot_err("legend draw", e))?;

        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    Ok(svg)
}

pub fn plot_loss_curves<P: AsRef<Path>>(
    path: P,
    title: &str,
    train_losses: &[f64],
    val_losses: Option<&[f64]>,
) -> Result<()> {
    let svg = render_loss_svg(title, train_losses, val_losses, 800, 480)?;
    write_svg(path, &svg)
}

pub fn plot_metric_series<P: AsRef<Path>>(
    path: P,
    metric_name: &str,
    values: &[f64],
) -> Result<()> {
    plot_loss_curves(path, metric_name, values, None)
}

pub fn plot_bar_chart<P: AsRef<Path>>(
    path: P,
    title: &str,
    y_label: &str,
    categories: &[&str],
    values: &[f64],
) -> Result<()> {
    if categories.is_empty() || categories.len() != values.len() {
        return Err(Error::InvalidConfig(
            "categories and values must be non-empty and equal length".into(),
        ));
    }
    let y_max = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max)
        .max(1e-6)
        * 1.15;

    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (820, 480)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20))
            .margin(18)
            .x_label_area_size(46)
            .y_label_area_size(58)
            .build_cartesian_2d(0f64..(categories.len() as f64), 0f64..y_max)
            .map_err(|e| map_plot_err("bar chart build", e))?;

        chart
            .configure_mesh()
            .disable_x_mesh()
            .y_desc(y_label)
            .x_labels(categories.len())
            .x_label_formatter(&|x| {
                let idx = x.floor() as isize;
                if idx >= 0 && (idx as usize) < categories.len() {
                    categories[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .draw()
            .map_err(|e| map_plot_err("bar mesh", e))?;

        let palette = [
            RGBColor(37, 99, 235),
            RGBColor(16, 185, 129),
            RGBColor(245, 158, 11),
            RGBColor(239, 68, 68),
            RGBColor(139, 92, 246),
        ];

        for (i, &val) in values.iter().enumerate() {
            let color = palette[i % palette.len()];
            let x0 = i as f64 + 0.18;
            let x1 = i as f64 + 0.82;
            chart
                .draw_series(std::iter::once(Rectangle::new(
                    [(x0, 0.0), (x1, val.max(0.0))],
                    color.filled(),
                )))
                .map_err(|e| map_plot_err("bar draw", e))?;
            chart
                .draw_series(std::iter::once(Text::new(
                    format!("{val:.2}"),
                    (i as f64 + 0.5, val.max(0.0) + y_max * 0.025),
                    ("sans-serif", 13).into_font().color(&BLACK),
                )))
                .map_err(|e| map_plot_err("bar label", e))?;
        }

        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    write_svg(path, &svg)
}

#[allow(clippy::too_many_arguments)]
pub fn plot_grouped_bar_chart<P: AsRef<Path>>(
    path: P,
    title: &str,
    y_label: &str,
    categories: &[&str],
    series_a_name: &str,
    series_a: &[f64],
    series_b_name: &str,
    series_b: &[f64],
) -> Result<()> {
    if categories.is_empty()
        || categories.len() != series_a.len()
        || categories.len() != series_b.len()
    {
        return Err(Error::InvalidConfig(
            "categories and both grouped bar series must be non-empty and match length".into(),
        ));
    }
    let y_max = series_a
        .iter()
        .chain(series_b.iter())
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max)
        .max(1e-6)
        * 1.18;

    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (840, 480)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20))
            .margin(18)
            .x_label_area_size(46)
            .y_label_area_size(58)
            .build_cartesian_2d(0f64..(categories.len() as f64), 0f64..y_max)
            .map_err(|e| map_plot_err("grouped chart build", e))?;

        chart
            .configure_mesh()
            .disable_x_mesh()
            .y_desc(y_label)
            .x_labels(categories.len())
            .x_label_formatter(&|x| {
                let idx = x.floor() as isize;
                if idx >= 0 && (idx as usize) < categories.len() {
                    categories[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .draw()
            .map_err(|e| map_plot_err("grouped mesh", e))?;

        let color_a = RGBColor(59, 130, 246);
        let color_b = RGBColor(16, 185, 129);

        chart
            .draw_series(series_a.iter().enumerate().map(|(i, &val)| {
                Rectangle::new(
                    [(i as f64 + 0.12, 0.0), (i as f64 + 0.46, val.max(0.0))],
                    color_a.filled(),
                )
            }))
            .map_err(|e| map_plot_err("grouped series A", e))?
            .label(series_a_name)
            .legend(move |(x, y)| Rectangle::new([(x, y - 5), (x + 12, y + 5)], color_a.filled()));

        chart
            .draw_series(series_b.iter().enumerate().map(|(i, &val)| {
                Rectangle::new(
                    [(i as f64 + 0.50, 0.0), (i as f64 + 0.84, val.max(0.0))],
                    color_b.filled(),
                )
            }))
            .map_err(|e| map_plot_err("grouped series B", e))?
            .label(series_b_name)
            .legend(move |(x, y)| Rectangle::new([(x, y - 5), (x + 12, y + 5)], color_b.filled()));

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()
            .map_err(|e| map_plot_err("grouped legend", e))?;

        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    write_svg(path, &svg)
}

pub fn plot_confusion_matrix<P: AsRef<Path>>(
    path: P,
    title: &str,
    labels: &[&str],
    matrix: &[Vec<usize>],
) -> Result<()> {
    let n = labels.len();
    if n == 0 || matrix.len() != n || matrix.iter().any(|r| r.len() != n) {
        return Err(Error::InvalidConfig(
            "confusion matrix dimensions must match labels".into(),
        ));
    }
    let max_count = matrix
        .iter()
        .flat_map(|r| r.iter())
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f64;

    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (640, 560)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20))
            .margin(24)
            .x_label_area_size(50)
            .y_label_area_size(80)
            .build_cartesian_2d(0f64..(n as f64), 0f64..(n as f64))
            .map_err(|e| map_plot_err("cm build", e))?;

        chart
            .configure_mesh()
            .disable_mesh()
            .x_desc("Predicted")
            .y_desc("Actual")
            .x_labels(n)
            .y_labels(n)
            .x_label_formatter(&|x| {
                let idx = x.floor() as isize;
                if idx >= 0 && (idx as usize) < n {
                    labels[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .y_label_formatter(&|y| {
                let idx = n as isize - 1 - y.floor() as isize;
                if idx >= 0 && (idx as usize) < n {
                    labels[idx as usize].to_string()
                } else {
                    String::new()
                }
            })
            .draw()
            .map_err(|e| map_plot_err("cm mesh", e))?;

        for (r, row) in matrix.iter().enumerate() {
            for (c, &count) in row.iter().enumerate() {
                let intensity = ((count as f64) / max_count).clamp(0.0, 1.0);
                let fill = RGBColor(
                    (239.0 - intensity * 190.0) as u8,
                    (246.0 - intensity * 150.0) as u8,
                    (255.0 - intensity * 30.0) as u8,
                );
                let y0 = (n - 1 - r) as f64;
                let y1 = (n - r) as f64;
                let x0 = c as f64;
                let x1 = (c + 1) as f64;
                chart
                    .draw_series(std::iter::once(Rectangle::new(
                        [(x0, y0), (x1, y1)],
                        fill.filled(),
                    )))
                    .map_err(|e| map_plot_err("cm rect", e))?;
                chart
                    .draw_series(std::iter::once(Rectangle::new(
                        [(x0, y0), (x1, y1)],
                        BLACK.stroke_width(1),
                    )))
                    .map_err(|e| map_plot_err("cm border", e))?;

                let txt_color = if intensity > 0.55 { &WHITE } else { &BLACK };
                chart
                    .draw_series(std::iter::once(Text::new(
                        format!("{count}"),
                        (x0 + 0.45, y0 + 0.48),
                        ("sans-serif", 22).into_font().color(txt_color),
                    )))
                    .map_err(|e| map_plot_err("cm text", e))?;
            }
        }
        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    write_svg(path, &svg)
}

pub fn plot_roc_curve<P: AsRef<Path>>(
    path: P,
    title: &str,
    y_true: &[usize],
    y_scores: &[f64],
    auc: f64,
) -> Result<()> {
    if y_true.is_empty() || y_true.len() != y_scores.len() {
        return Err(Error::ShapeMismatch {
            expected: vec![y_true.len()],
            got: vec![y_scores.len()],
        });
    }
    let pos_total = y_true.iter().filter(|&&y| y == 1).count() as f64;
    let neg_total = y_true.iter().filter(|&&y| y == 0).count() as f64;
    if pos_total == 0.0 || neg_total == 0.0 {
        return Err(Error::NumericalError(
            "ROC curve requires both positive and negative samples".into(),
        ));
    }

    let mut pairs: Vec<(f64, usize)> = y_scores
        .iter()
        .copied()
        .zip(y_true.iter().copied())
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut pts = vec![(0.0, 0.0)];
    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let score = pairs[idx].0;
        while idx < pairs.len() && pairs[idx].0 == score {
            if pairs[idx].1 == 1 {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            idx += 1;
        }
        pts.push((fp / neg_total, tp / pos_total));
    }

    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (680, 520)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut chart = ChartBuilder::on(&root)
            .caption(format!("{title} (AUC = {auc:.4})"), ("sans-serif", 20))
            .margin(16)
            .x_label_area_size(38)
            .y_label_area_size(48)
            .build_cartesian_2d(0f64..1.02, 0f64..1.02)
            .map_err(|e| map_plot_err("roc build", e))?;

        chart
            .configure_mesh()
            .x_desc("False Positive Rate")
            .y_desc("True Positive Rate")
            .draw()
            .map_err(|e| map_plot_err("roc mesh", e))?;

        chart
            .draw_series(LineSeries::new(pts, RGBColor(37, 99, 235).stroke_width(3)))
            .map_err(|e| map_plot_err("roc line", e))?
            .label(format!("Model (AUC={auc:.3})"))
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 15, y)], RGBColor(37, 99, 235)));

        chart
            .draw_series(LineSeries::new(
                [(0.0, 0.0), (1.0, 1.0)],
                BLACK.mix(0.45).stroke_width(1),
            ))
            .map_err(|e| map_plot_err("roc diag", e))?
            .label("Random baseline")
            .legend(|(x, y)| PathElement::new(vec![(x, y), (x + 15, y)], BLACK.mix(0.45)));

        chart
            .configure_series_labels()
            .position(SeriesLabelPosition::LowerRight)
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()
            .map_err(|e| map_plot_err("roc legend", e))?;

        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    write_svg(path, &svg)
}

#[allow(clippy::too_many_arguments)]
pub fn plot_dual_histogram<P: AsRef<Path>>(
    path: P,
    title: &str,
    x_label: &str,
    bins: usize,
    min_val: f64,
    max_val: f64,
    neg_vals: &[f64],
    pos_vals: &[f64],
    neg_label: &str,
    pos_label: &str,
) -> Result<()> {
    let bins = bins.max(2);
    let span = (max_val - min_val).max(1e-9);
    let mut neg_counts = vec![0usize; bins];
    let mut pos_counts = vec![0usize; bins];

    let bin_idx = |v: f64| -> usize {
        let norm = ((v - min_val) / span).clamp(0.0, 0.999999);
        (norm * (bins as f64)) as usize
    };
    for &v in neg_vals {
        if v.is_finite() {
            neg_counts[bin_idx(v)] += 1;
        }
    }
    for &v in pos_vals {
        if v.is_finite() {
            pos_counts[bin_idx(v)] += 1;
        }
    }
    let y_max = neg_counts
        .iter()
        .chain(pos_counts.iter())
        .copied()
        .max()
        .unwrap_or(1)
        .max(1) as f64
        * 1.15;

    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, (820, 480)).into_drawing_area();
        root.fill(&WHITE)
            .map_err(|e| map_plot_err("plot fill", e))?;

        let mut chart = ChartBuilder::on(&root)
            .caption(title, ("sans-serif", 20))
            .margin(16)
            .x_label_area_size(40)
            .y_label_area_size(48)
            .build_cartesian_2d(min_val..max_val, 0f64..y_max)
            .map_err(|e| map_plot_err("hist build", e))?;

        chart
            .configure_mesh()
            .x_desc(x_label)
            .y_desc("Sample Count")
            .draw()
            .map_err(|e| map_plot_err("hist mesh", e))?;

        let step = span / (bins as f64);
        let neg_color = RGBColor(59, 130, 246).mix(0.6);
        let pos_color = RGBColor(239, 68, 68).mix(0.6);

        chart
            .draw_series(neg_counts.iter().enumerate().map(|(i, &c)| {
                let x0 = min_val + (i as f64) * step;
                let x1 = x0 + step * 0.48;
                Rectangle::new([(x0, 0.0), (x1, c as f64)], neg_color.filled())
            }))
            .map_err(|e| map_plot_err("hist neg", e))?
            .label(neg_label)
            .legend(move |(x, y)| {
                Rectangle::new([(x, y - 5), (x + 12, y + 5)], neg_color.filled())
            });

        chart
            .draw_series(pos_counts.iter().enumerate().map(|(i, &c)| {
                let x0 = min_val + (i as f64) * step + step * 0.48;
                let x1 = x0 + step * 0.48;
                Rectangle::new([(x0, 0.0), (x1, c as f64)], pos_color.filled())
            }))
            .map_err(|e| map_plot_err("hist pos", e))?
            .label(pos_label)
            .legend(move |(x, y)| {
                Rectangle::new([(x, y - 5), (x + 12, y + 5)], pos_color.filled())
            });

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.85))
            .border_style(BLACK)
            .draw()
            .map_err(|e| map_plot_err("hist legend", e))?;

        root.present().map_err(|e| map_plot_err("present", e))?;
    }
    write_svg(path, &svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_curve_renders_svg_file() {
        let tmp = std::env::temp_dir().join("zenuro_plot_loss.svg");
        plot_loss_curves(
            &tmp,
            "XOR Loss",
            &[0.8, 0.4, 0.15, 0.03],
            Some(&[0.9, 0.5, 0.2, 0.05]),
        )
        .unwrap();
        let svg = std::fs::read_to_string(&tmp).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("<polyline") || svg.contains("<path"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn bar_cm_roc_and_histogram_render_valid_svgs() {
        let dir = std::env::temp_dir().join("zenuro_plot_suite");
        let bar = dir.join("bar.svg");
        let grp = dir.join("grouped.svg");
        let cm = dir.join("cm.svg");
        let roc = dir.join("roc.svg");
        let hist = dir.join("hist.svg");

        plot_bar_chart(&bar, "Metrics", "Score", &["Acc", "F1"], &[0.92, 0.89]).unwrap();
        plot_grouped_bar_chart(
            &grp,
            "Before vs After",
            "Std",
            &["Age", "Spend"],
            "Raw",
            &[12.0, 45.0],
            "Scaled",
            &[1.0, 1.0],
        )
        .unwrap();
        plot_confusion_matrix(&cm, "CM", &["Neg", "Pos"], &[vec![14, 1], vec![2, 13]]).unwrap();
        plot_roc_curve(&roc, "ROC", &[0, 0, 1, 1], &[0.1, 0.4, 0.7, 0.9], 0.95).unwrap();
        plot_dual_histogram(
            &hist,
            "Scores",
            "Prob",
            5,
            0.0,
            1.0,
            &[0.1, 0.2, 0.3],
            &[0.7, 0.8, 0.9],
            "Class 0",
            "Class 1",
        )
        .unwrap();

        for file in [&bar, &grp, &cm, &roc, &hist] {
            let s = std::fs::read_to_string(file).unwrap();
            assert!(s.contains("<svg"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
