# `zenuro-plot`

**Path:** [`Zenuro/crates/zenuro-plot`](../Zenuro/crates/zenuro-plot)

Loss curves, bar charts, confusion matrix heatmaps, ROC curves, and histograms backed by pure-Rust `plotters` (`SVGBackend`).

## Exports
- `render_loss_svg(title, train_losses, val_losses, width, height) -> Result<String>`
- `plot_loss_curves(path, title, train_losses, val_losses) -> Result<()>`
- `plot_metric_series(path, metric_name, values) -> Result<()>`
- `plot_bar_chart(path, title, y_label, categories, values) -> Result<()>`
- `plot_grouped_bar_chart(path, title, y_label, categories, series_a_name, series_a, series_b_name, series_b) -> Result<()>`
- `plot_confusion_matrix(path, title, labels, matrix) -> Result<()>`
- `plot_roc_curve(path, title, y_true, y_scores, auc) -> Result<()>`
- `plot_dual_histogram(path, title, x_label, bins, min_val, max_val, neg_vals, pos_vals, neg_label, pos_label) -> Result<()>`

## Usage Example

```rust
use zenuro_plot::render_loss_svg;

fn main() -> zenuro_core::Result<()> {
    let svg = render_loss_svg("Demo Loss", &[1.0, 0.5, 0.2], None, 320, 200)?;
    assert!(svg.contains("<svg"));
    Ok(())
}
```
