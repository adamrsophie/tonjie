//! Reader for the conformance fixture text format (spec section 14.1), used
//! by the unit tests and, through a `#[path]` include, by the integration
//! tests.

use std::collections::HashMap;

/// The records of one fixture file, by key.
pub struct Fixture {
    records: HashMap<String, Vec<f64>>,
}

impl Fixture {
    /// Reads `inst/conformance/fixtures/<name>.txt`. Panics on a malformed file,
    /// which is a broken test setup rather than a test outcome.
    pub fn load(name: &str) -> Self {
        let path = format!(
            "{}/../../inst/conformance/fixtures/{}.txt",
            env!("CARGO_MANIFEST_DIR"),
            name
        );
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {}", path, e));
        let mut records = HashMap::new();
        for line in text.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split(' ');
            let key = fields.next().unwrap().to_string();
            let count: usize = fields
                .next()
                .and_then(|c| c.parse().ok())
                .expect("record count");
            let values: Vec<f64> = fields.map(|v| v.parse().expect("number")).collect();
            assert_eq!(values.len(), count, "{}: record {}", path, key);
            records.insert(key, values);
        }
        Fixture { records }
    }

    /// The values of record `key`; panics when the record is missing.
    pub fn get(&self, key: &str) -> &[f64] {
        self.records
            .get(key)
            .unwrap_or_else(|| panic!("missing record {}", key))
    }
}
