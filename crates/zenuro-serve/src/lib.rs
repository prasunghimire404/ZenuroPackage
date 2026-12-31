//! Axum + Tokio HTTP serving server with async offloading, batch window, auth, timeouts, and shutdown.
//!
//! ```rust
//! use zenuro_serve::ServeConfig;
//!
//! let cfg = ServeConfig::default();
//! assert_eq!(cfg.max_batch_size, 32);
//! assert!(cfg.batch_window_ms > 0);
//! ```

pub mod server;

pub use server::{
    build_router, serve, serve_with_shutdown, AppState, HealthResponse, PredictRequest,
    PredictResponse, ServeConfig, ServeError, ServeResult,
};
