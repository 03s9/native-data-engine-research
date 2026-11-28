//! Run-length encoded `i64` column. Aggregates and filters work per run, so their cost is O(runs), not O(rows).

use crate::{Bitmap, Cmp};

/// Set bits `[start, end)` in `words`, writing whole words for the interior.
fn set_range(words: &mut [u64], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (sw, sb) = (start / 64, start % 64);
    let (ew, eb) = ((end - 1) / 64, (end - 1) % 64);
    if sw == ew {
        // Bits sb..=eb, i.e. eb - sb + 1 bits.
        words[sw] |= (!0u64 >> (63 - (eb - sb))) << sb;
    } else {
        words[sw] |= !0u64 << sb;
        for w in &mut words[sw + 1..ew] {
            *w = !0u64;
        }
        words[ew] |= !0u64 >> (63 - eb);
    }
}

/// `values[i]` repeats for logical rows `[run_ends[i-1], run_ends[i])`. Invariants: `run_ends`
/// strictly increasing, last entry equals the logical length, no zero-length runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RleI64 {
    values: Vec<i64>,
    run_ends: Vec<usize>,
}

impl RleI64 {
    pub fn encode(input: &[i64]) -> Self {
        let mut values: Vec<i64> = Vec::new();
        let mut run_ends: Vec<usize> = Vec::new();
        for (i, &v) in input.iter().enumerate() {
            if values.last() == Some(&v) {
                if let Some(end) = run_ends.last_mut() {
                    *end = i + 1;
                }
            } else {
                values.push(v);
                run_ends.push(i + 1);
            }
        }
        RleI64 { values, run_ends }
    }

    /// Builds a column directly from `(value, length)` runs without materializing rows.
    /// Zero-length runs are dropped. Adjacent runs with equal values are kept as given.
    /// Panics if the slices differ in length or the total row count overflows `usize`.
    pub fn from_runs(values: &[i64], lengths: &[usize]) -> Self {
        assert_eq!(
            values.len(),
            lengths.len(),
            "values and lengths must have the same length"
        );
        let mut out_values = Vec::with_capacity(values.len());
        let mut run_ends = Vec::with_capacity(values.len());
        let mut end = 0usize;
        for (&v, &n) in values.iter().zip(lengths) {
            if n == 0 {
                continue;
            }
            end = end
                .checked_add(n)
                .unwrap_or_else(|| panic!("run lengths overflow usize"));
            out_values.push(v);
            run_ends.push(end);
        }
        RleI64 {
            values: out_values,
            run_ends,
        }
    }

    pub fn decode(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.len());
        for (&v, &end) in self.values.iter().zip(&self.run_ends) {
            out.resize(end, v);
        }
        out
    }

    /// Logical row count.
    pub fn len(&self) -> usize {
        self.run_ends.last().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn runs(&self) -> usize {
        self.values.len()
    }

    /// `(value, start, end)` for each run, all O(1) per run.
    fn bounds(&self) -> impl Iterator<Item = (i64, usize, usize)> + '_ {
        let starts = std::iter::once(0).chain(self.run_ends.iter().copied());
        self.values
            .iter()
            .zip(starts)
            .zip(&self.run_ends)
            .map(|((&v, start), &end)| (v, start, end))
    }

    /// Sum over rows as `i128`, computed as `value * run_length` per run. Cannot overflow:
    /// `|value| <= 2^63` and row count `<= usize::MAX < 2^64`, so `|sum| < 2^127`.
    pub fn sum(&self) -> i128 {
        self.bounds()
            .map(|(v, start, end)| v as i128 * (end - start) as i128)
            .sum()
    }

    /// Row count, i.e. the sum of run lengths.
    pub fn count(&self) -> usize {
        self.len()
    }

    /// Zero-length runs are never stored, so the min over run values is the min over rows.
    pub fn min(&self) -> Option<i64> {
        self.values.iter().copied().min()
    }

    pub fn max(&self) -> Option<i64> {
        self.values.iter().copied().max()
    }

    /// Evaluates the operator once per run and sets each passing run's row range in one go.
    pub fn filter_cmp(&self, op: Cmp, rhs: i64) -> Bitmap {
        let mut out = Bitmap::new(self.len());
        for (v, start, end) in self.bounds() {
            if op.apply(v, rhs) {
                set_range(out.words_mut(), start, end);
            }
        }
        out
    }

    /// Oracle: decode, then compare each row with `Cmp::apply`.
    pub fn filter_cmp_decoded(&self, op: Cmp, rhs: i64) -> Bitmap {
        let bools: Vec<bool> = self
            .decode()
            .into_iter()
            .map(|v| op.apply(v, rhs))
            .collect();
        Bitmap::from_bools(&bools)
    }
}
