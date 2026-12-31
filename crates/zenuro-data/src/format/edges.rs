use crate::decoded::{DecodedData, Graph};
use crate::error::{DataError, DataResult};
use crate::format::FormatReader;
use crate::limits::Limits;
use crate::source::DataSource;

#[derive(Debug, Clone, Copy, Default)]
pub struct EdgeListReader {
    pub directed: bool,
}

impl EdgeListReader {
    pub fn new(directed: bool) -> Self {
        Self { directed }
    }

    pub fn parse(&self, bytes: &[u8], limits: &Limits) -> DataResult<Graph> {
        let text = std::str::from_utf8(bytes).map_err(|e| DataError::Parse {
            format: "edges",
            offset: Some(e.valid_up_to()),
            message: format!("invalid UTF-8: {e}"),
        })?;

        let mut edges = Vec::new();
        let mut max_node: Option<usize> = None;

        for (line_idx, raw_line) in text.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('%') {
                continue;
            }
            if edges.len() >= limits.max_elements {
                return Err(DataError::LimitExceeded {
                    limit: "max_elements",
                    max: limits.max_elements,
                    actual: edges.len() + 1,
                });
            }

            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() != 2 && parts.len() != 3 {
                return Err(DataError::Parse {
                    format: "edges",
                    offset: Some(line_idx + 1),
                    message: format!(
                        "line {} must contain 'u v' or 'u v weight', got {} tokens",
                        line_idx + 1,
                        parts.len()
                    ),
                });
            }

            let u: usize = parts[0].parse().map_err(|_| DataError::Parse {
                format: "edges",
                offset: Some(line_idx + 1),
                message: format!("invalid source node '{}'", parts[0]),
            })?;
            let v: usize = parts[1].parse().map_err(|_| DataError::Parse {
                format: "edges",
                offset: Some(line_idx + 1),
                message: format!("invalid target node '{}'", parts[1]),
            })?;
            let w: f64 = if parts.len() == 3 {
                parts[2].parse().map_err(|_| DataError::Parse {
                    format: "edges",
                    offset: Some(line_idx + 1),
                    message: format!("invalid edge weight '{}'", parts[2]),
                })?
            } else {
                1.0
            };

            let local_max = u.max(v);
            max_node = Some(max_node.map_or(local_max, |m| m.max(local_max)));
            edges.push((u, v, w));
        }

        let num_nodes = max_node.map_or(0, |m| m + 1);
        Ok(Graph {
            num_nodes,
            directed: self.directed,
            edges,
        })
    }
}

impl FormatReader for EdgeListReader {
    fn format_name(&self) -> &'static str {
        "edges"
    }

    fn read(&self, source: &DataSource, limits: &Limits) -> DataResult<DecodedData> {
        let bytes = source.read_bytes(limits)?;
        Ok(DecodedData::Graph(self.parse(&bytes, limits)?))
    }
}
