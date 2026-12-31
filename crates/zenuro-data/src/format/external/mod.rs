#[cfg(feature = "external-parquet")]
pub mod parquet;

#[cfg(feature = "external-parquet")]
pub use parquet::ParquetReader;
