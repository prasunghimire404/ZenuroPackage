use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    StringArray, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use zenuro_core::{Error, Result};
use zenuro_tensor::Tensor;

#[derive(Debug, Clone, PartialEq)]
pub enum Column {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Text(Vec<String>),
    Bool(Vec<bool>),
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Int(v) => v.len(),
            Self::Text(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f64(&self) -> Result<Vec<f64>> {
        match self {
            Self::Float(v) => Ok(v.clone()),
            Self::Int(v) => Ok(v.iter().map(|&x| x as f64).collect()),
            Self::Bool(v) => Ok(v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
            Self::Text(_) => Err(Error::InvalidConfig(
                "cannot convert text column directly to f64 tensor".into(),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetProvenance {
    pub name: String,
    pub source: String,
    pub num_rows: usize,
    pub num_cols: usize,
    pub columns: Vec<String>,
    pub fingerprint: String,
}

fn fnv1a_fingerprint(names: &[String], cols: &[Column]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    let prime: u64 = 0x100000001b3;
    for name in names {
        for &b in name.as_bytes() {
            hash ^= b as u64;
            hash = hash.wrapping_mul(prime);
        }
    }
    for col in cols {
        match col {
            Column::Float(v) => {
                for &x in v {
                    for b in x.to_bits().to_le_bytes() {
                        hash ^= b as u64;
                        hash = hash.wrapping_mul(prime);
                    }
                }
            }
            Column::Int(v) => {
                for &x in v {
                    for b in x.to_le_bytes() {
                        hash ^= b as u64;
                        hash = hash.wrapping_mul(prime);
                    }
                }
            }
            Column::Bool(v) => {
                for &x in v {
                    hash ^= x as u64;
                    hash = hash.wrapping_mul(prime);
                }
            }
            Column::Text(v) => {
                for s in v {
                    for &b in s.as_bytes() {
                        hash ^= b as u64;
                        hash = hash.wrapping_mul(prime);
                    }
                }
            }
        }
    }
    format!("{hash:016x}")
}

#[derive(Debug, Clone)]
pub struct DataFrame {
    names: Vec<String>,
    columns: Vec<Column>,
    num_rows: usize,
    provenance: DatasetProvenance,
}

impl DataFrame {
    pub fn from_columns(
        names: Vec<String>,
        columns: Vec<Column>,
        name: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<Self> {
        if names.len() != columns.len() {
            return Err(Error::ShapeMismatch {
                expected: vec![names.len()],
                got: vec![columns.len()],
            });
        }
        let num_rows = columns.first().map_or(0, Column::len);
        for col in &columns {
            if col.len() != num_rows {
                return Err(Error::ShapeMismatch {
                    expected: vec![num_rows],
                    got: vec![col.len()],
                });
            }
        }
        let fingerprint = fnv1a_fingerprint(&names, &columns);
        let provenance = DatasetProvenance {
            name: name.into(),
            source: source.into(),
            num_rows,
            num_cols: columns.len(),
            columns: names.clone(),
            fingerprint,
        };
        Ok(Self {
            names,
            columns,
            num_rows,
            provenance,
        })
    }

    pub fn from_csv<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| Error::InvalidConfig(format!("failed to open CSV: {e}")))?;
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(file);
        let name = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("csv_dataset")
            .to_string();
        Self::read_csv_records(&mut reader, name, path_ref.display().to_string())
    }

    pub fn from_csv_str(csv_data: &str, name: impl Into<String>) -> Result<Self> {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(csv_data.as_bytes());
        Self::read_csv_records(&mut reader, name, "memory:csv".to_string())
    }

    fn read_csv_records<R: std::io::Read>(
        reader: &mut csv::Reader<R>,
        name: impl Into<String>,
        source: String,
    ) -> Result<Self> {
        let headers: Vec<String> = reader
            .headers()
            .map_err(|e| Error::InvalidConfig(format!("failed to read CSV headers: {e}")))?
            .iter()
            .map(ToString::to_string)
            .collect();

        let num_cols = headers.len();
        let mut raw_cols: Vec<Vec<String>> = vec![Vec::new(); num_cols];

        for record_res in reader.records() {
            let record = record_res
                .map_err(|e| Error::InvalidConfig(format!("failed to parse CSV row: {e}")))?;
            if record.len() != num_cols {
                return Err(Error::ShapeMismatch {
                    expected: vec![num_cols],
                    got: vec![record.len()],
                });
            }
            for (c, val) in record.iter().enumerate() {
                raw_cols[c].push(val.trim().to_string());
            }
        }

        let columns: Vec<Column> = raw_cols.into_iter().map(infer_column).collect();
        Self::from_columns(headers, columns, name, source)
    }

    pub fn from_parquet<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .map_err(|e| Error::InvalidConfig(format!("failed to open Parquet: {e}")))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| Error::InvalidConfig(format!("invalid Parquet file: {e}")))?;
        let reader = builder
            .build()
            .map_err(|e| Error::InvalidConfig(format!("failed to build Parquet reader: {e}")))?;

        let mut batches = Vec::new();
        for batch_res in reader {
            let batch = batch_res
                .map_err(|e| Error::InvalidConfig(format!("failed to read Parquet batch: {e}")))?;
            batches.push(batch);
        }

        if batches.is_empty() {
            return Err(Error::EmptyTensor);
        }

        let schema = batches[0].schema();
        let names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        let mut columns = Vec::with_capacity(names.len());

        for (col_idx, field) in schema.fields().iter().enumerate() {
            let col = extract_arrow_column(&batches, col_idx, field.data_type())?;
            columns.push(col);
        }

        let name = path_ref
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("parquet_dataset")
            .to_string();
        Self::from_columns(names, columns, name, path_ref.display().to_string())
    }

    pub fn to_parquet<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let mut fields = Vec::with_capacity(self.columns.len());
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(self.columns.len());

        for (name, col) in self.names.iter().zip(self.columns.iter()) {
            match col {
                Column::Float(v) => {
                    fields.push(Field::new(name, DataType::Float64, false));
                    arrays.push(Arc::new(Float64Array::from(v.clone())));
                }
                Column::Int(v) => {
                    fields.push(Field::new(name, DataType::Int64, false));
                    arrays.push(Arc::new(Int64Array::from(v.clone())));
                }
                Column::Bool(v) => {
                    fields.push(Field::new(name, DataType::Boolean, false));
                    arrays.push(Arc::new(BooleanArray::from(v.clone())));
                }
                Column::Text(v) => {
                    fields.push(Field::new(name, DataType::Utf8, false));
                    arrays.push(Arc::new(StringArray::from(v.clone())));
                }
            }
        }

        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays)
            .map_err(|e| Error::InvalidConfig(format!("failed to build RecordBatch: {e}")))?;
        let file = File::create(path.as_ref())
            .map_err(|e| Error::InvalidConfig(format!("failed to create Parquet file: {e}")))?;
        let mut writer = ArrowWriter::try_new(file, schema, None)
            .map_err(|e| Error::InvalidConfig(format!("failed to init Parquet writer: {e}")))?;
        writer
            .write(&batch)
            .map_err(|e| Error::InvalidConfig(format!("failed to write Parquet batch: {e}")))?;
        writer
            .close()
            .map_err(|e| Error::InvalidConfig(format!("failed to close Parquet writer: {e}")))?;
        Ok(())
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.num_rows, self.columns.len())
    }

    pub fn columns(&self) -> &[String] {
        &self.names
    }

    pub fn provenance(&self) -> &DatasetProvenance {
        &self.provenance
    }

    pub fn column(&self, name: &str) -> Result<&Column> {
        let idx = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| Error::InvalidConfig(format!("column '{name}' not found")))?;
        Ok(&self.columns[idx])
    }

    pub fn to_tensor(&self, cols: &[&str]) -> Result<Tensor> {
        if cols.is_empty() || self.num_rows == 0 {
            return Err(Error::EmptyTensor);
        }
        let mut col_vecs = Vec::with_capacity(cols.len());
        for &c in cols {
            col_vecs.push(self.column(c)?.as_f64()?);
        }
        let mut flat = Vec::with_capacity(self.num_rows * cols.len());
        for r in 0..self.num_rows {
            for col in &col_vecs {
                flat.push(col[r]);
            }
        }
        Tensor::from_vec(flat, &[self.num_rows, cols.len()])
    }

    pub fn to_xy(&self, feature_cols: &[&str], target_col: &str) -> Result<(Tensor, Tensor)> {
        let x = self.to_tensor(feature_cols)?;
        let y = self.to_tensor(&[target_col])?;
        Ok((x, y))
    }
}

fn is_missing_token(s: &str) -> bool {
    s.is_empty() || s.eq_ignore_ascii_case("na") || s.eq_ignore_ascii_case("nan")
}

fn infer_column(values: Vec<String>) -> Column {
    if values.is_empty() {
        return Column::Float(Vec::new());
    }

    if values
        .iter()
        .all(|s| s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("false"))
    {
        return Column::Bool(
            values
                .iter()
                .map(|s| s.eq_ignore_ascii_case("true"))
                .collect(),
        );
    }

    if values.iter().all(|s| s.parse::<i64>().is_ok()) {
        return Column::Int(values.iter().map(|s| s.parse::<i64>().unwrap()).collect());
    }

    if values
        .iter()
        .all(|s| is_missing_token(s) || s.parse::<f64>().is_ok())
    {
        return Column::Float(
            values
                .iter()
                .map(|s| {
                    if is_missing_token(s) {
                        f64::NAN
                    } else {
                        s.parse::<f64>().unwrap()
                    }
                })
                .collect(),
        );
    }

    Column::Text(values)
}

fn extract_arrow_column(
    batches: &[RecordBatch],
    col_idx: usize,
    dtype: &DataType,
) -> Result<Column> {
    match dtype {
        DataType::Float64 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected Float64Array".into()))?;
                for i in 0..arr.len() {
                    out.push(if arr.is_null(i) {
                        f64::NAN
                    } else {
                        arr.value(i)
                    });
                }
            }
            Ok(Column::Float(out))
        }
        DataType::Float32 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected Float32Array".into()))?;
                for i in 0..arr.len() {
                    out.push(if arr.is_null(i) {
                        f64::NAN
                    } else {
                        arr.value(i) as f64
                    });
                }
            }
            Ok(Column::Float(out))
        }
        DataType::Int64 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected Int64Array".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i));
                }
            }
            Ok(Column::Int(out))
        }
        DataType::Int32 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected Int32Array".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i) as i64);
                }
            }
            Ok(Column::Int(out))
        }
        DataType::UInt64 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected UInt64Array".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i) as i64);
                }
            }
            Ok(Column::Int(out))
        }
        DataType::UInt32 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| Error::InvalidConfig("expected UInt32Array".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i) as i64);
                }
            }
            Ok(Column::Int(out))
        }
        DataType::Boolean => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| Error::InvalidConfig("expected BooleanArray".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i));
                }
            }
            Ok(Column::Bool(out))
        }
        DataType::Utf8 => {
            let mut out = Vec::new();
            for b in batches {
                let arr = b
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| Error::InvalidConfig("expected StringArray".into()))?;
                for i in 0..arr.len() {
                    out.push(arr.value(i).to_string());
                }
            }
            Ok(Column::Text(out))
        }
        other => Err(Error::InvalidConfig(format!(
            "unsupported Parquet column type: {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_to_tensor_and_provenance() {
        let csv_text = "x1,x2,label,city\n1.0,2.5,0,np\n3.0,4.5,1,us\n5.0,NA,1,uk\n";
        let df = DataFrame::from_csv_str(csv_text, "sample").unwrap();
        assert_eq!(df.shape(), (3, 4));
        assert_eq!(df.provenance().name, "sample");
        assert_eq!(df.provenance().fingerprint.len(), 16);

        let (x, y) = df.to_xy(&["x1", "x2"], "label").unwrap();
        assert_eq!(x.shape(), &[3, 2]);
        assert_eq!(y.shape(), &[3, 1]);
        assert!(x.get(&[2, 1]).unwrap().is_nan());
        assert!(df.to_tensor(&["city"]).is_err());
    }

    #[test]
    fn parquet_roundtrip() {
        let csv_text = "f1,f2,target\n1.5,2.5,0\n3.5,4.5,1\n";
        let df = DataFrame::from_csv_str(csv_text, "pq_test").unwrap();

        let tmp = std::env::temp_dir().join("zenuro_data_roundtrip.parquet");
        df.to_parquet(&tmp).unwrap();
        let loaded = DataFrame::from_parquet(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.shape(), (2, 3));
        let (x1, y1) = df.to_xy(&["f1", "f2"], "target").unwrap();
        let (x2, y2) = loaded.to_xy(&["f1", "f2"], "target").unwrap();
        assert_eq!(x1.as_slice(), x2.as_slice());
        assert_eq!(y1.as_slice(), y2.as_slice());
    }
}
