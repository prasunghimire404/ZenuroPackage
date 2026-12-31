use crate::decoded::{Cell, DecodedData, Table};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, StringArray,
    UInt32Array, UInt64Array,
};
use arrow_schema::DataType;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[derive(Debug, Clone, Copy, Default)]
pub struct ParquetReader;

impl ParquetReader {
    pub fn new() -> Self {
        Self
    }
}

impl FormatReader for ParquetReader {
    fn format_name(&self) -> &'static str {
        "parquet"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let raw = source.read_bytes(limits)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(raw)).map_err(|e| {
            DataError::Parse {
                format: "parquet",
                offset: None,
                message: format!("invalid parquet container: {e}"),
            }
        })?;
        let reader = builder.build().map_err(|e| DataError::Parse {
            format: "parquet",
            offset: None,
            message: format!("failed to build parquet reader: {e}"),
        })?;

        let mut headers = Vec::new();
        let mut rows: Vec<Vec<Cell>> = Vec::new();

        for batch_res in reader {
            let batch = batch_res.map_err(|e| DataError::Parse {
                format: "parquet",
                offset: None,
                message: format!("failed to decode parquet batch: {e}"),
            })?;
            if headers.is_empty() {
                headers = batch
                    .schema()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
            }

            let num_rows = batch.num_rows();
            let num_cols = batch.num_columns();
            limits.check_dims(&[rows.len() + num_rows, num_cols])?;

            for r in 0..num_rows {
                let mut row = Vec::with_capacity(num_cols);
                for (c, field) in batch.schema().fields().iter().enumerate() {
                    let col = batch.column(c);
                    row.push(arrow_cell(col.as_ref(), field.data_type(), r)?);
                }
                rows.push(row);
            }
        }

        Ok(DecodedData::Table(Table { headers, rows }))
    }
}

fn arrow_cell(col: &dyn Array, dtype: &DataType, row: usize) -> DataResult<Cell> {
    if col.is_null(row) {
        return Ok(Cell::Null);
    }
    match dtype {
        DataType::Float64 => {
            let arr = col.as_any().downcast_ref::<Float64Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Float(arr.value(row)))
        }
        DataType::Float32 => {
            let arr = col.as_any().downcast_ref::<Float32Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Float(f64::from(arr.value(row))))
        }
        DataType::Int64 => {
            let arr = col.as_any().downcast_ref::<Int64Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Int(arr.value(row)))
        }
        DataType::Int32 => {
            let arr = col.as_any().downcast_ref::<Int32Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Int(i64::from(arr.value(row))))
        }
        DataType::UInt64 => {
            let arr = col.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Int(arr.value(row) as i64))
        }
        DataType::UInt32 => {
            let arr = col.as_any().downcast_ref::<UInt32Array>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Int(i64::from(arr.value(row))))
        }
        DataType::Boolean => {
            let arr = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Bool(arr.value(row)))
        }
        DataType::Utf8 => {
            let arr = col.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
                DataError::Unsupported {
                    format: "parquet",
                    feature: format!("{dtype:?}"),
                }
            })?;
            Ok(Cell::Text(arr.value(row).to_string()))
        }
        other => Err(DataError::Unsupported {
            format: "parquet",
            feature: format!("arrow dtype {other:?}"),
        }),
    }
}
