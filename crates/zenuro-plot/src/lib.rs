//! Loss curve, bar chart, confusion matrix heatmap, ROC curve, and histogram visualization backed by `plotters` (SVG).
//!
//! ```rust
//! use zenuro_plot::render_loss_svg;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let svg = render_loss_svg("Demo Loss", &[1.0, 0.5, 0.2], None, 320, 200)?;
//! assert!(svg.contains("<svg"));
//! # Ok(())
//! # }
//! ```

pub mod charts;

pub use charts::{
    plot_bar_chart, plot_confusion_matrix, plot_dual_histogram, plot_grouped_bar_chart,
    plot_loss_curves, plot_metric_series, plot_roc_curve, render_loss_svg,
};
