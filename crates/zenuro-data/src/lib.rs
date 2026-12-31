//! Data format readers, sources, safety limits, transforms, DataFrames, and loaders for Zenuro.
//!
//! ```rust
//! use zenuro_data::{DataLoader, Dataset, TensorDataset};
//! use zenuro_tensor::Tensor;
//!
//! # fn main() -> zenuro_core::Result<()> {
//! let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
//! let y = Tensor::from_slice(&[0.0, 1.0], &[2, 1])?;
//! let ds = TensorDataset::new(x, y)?;
//! assert_eq!(ds.len(), 2);
//! let batches: Vec<_> = DataLoader::new(&ds, 1).iter().collect();
//! assert_eq!(batches.len(), 2);
//! # Ok(())
//! # }
//! ```

#[cfg(all(
    feature = "tensor",
    feature = "external-csv",
    feature = "external-parquet"
))]
pub mod dataframe;
#[cfg(feature = "tensor")]
pub mod dataset;
pub mod decoded;
pub mod error;
pub mod format;
pub mod limits;
pub mod source;
#[cfg(feature = "tensor")]
pub mod split;
#[cfg(feature = "tensor")]
pub mod transform;

#[cfg(all(
    feature = "tensor",
    feature = "external-csv",
    feature = "external-parquet"
))]
pub use dataframe::{Column, DataFrame, DatasetProvenance};
#[cfg(feature = "tensor")]
pub use dataset::{
    DataLoader, DataLoaderIter, Dataset, IterableDataset, JsonlIterableDataset, TableDataset,
    TensorDataset,
};
pub use decoded::{
    ArrayBuffer, ArrayDType, ArrayData, Audio, Cell, DecodedData, Graph, Image, JsonRecords, Table,
    TensorMap, TextData,
};
pub use error::{DataError, DataResult};
pub use format::{detect_format, FormatKind, FormatReader, FormatRegistry};
pub use limits::Limits;
pub use source::DataSource;
#[cfg(feature = "tensor")]
pub use split::{train_test_split, train_val_test_split, SplitData};
#[cfg(feature = "tensor")]
pub use transform::{
    array_to_tensor, audio_to_tensor, graph_to_adjacency_tensor, image_to_tensor, table_to_xy,
    ScaleOffset, Transform,
};
