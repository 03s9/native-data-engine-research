//! Dictionary-encoded columns. `dict` is sorted and unique, so code order equals value order.
//! Filters translate the scalar into the code domain once and scan `u32` codes only.

use std::collections::HashSet;

use crate::{Bitmap, Cmp};

/// Build a bitmap over `codes` where bit `i` is `pred(codes[i])`. Whole words are written at once.
pub(crate) fn bitmap_from_codes(codes: &[u32], pred: impl Fn(u32) -> bool) -> Bitmap {
    let mut out = Bitmap::new(codes.len());
    for (word, chunk) in out.words_mut().iter_mut().zip(codes.chunks(64)) {
        let mut acc = 0u64;
        for (j, &c) in chunk.iter().enumerate() {
            acc |= (pred(c) as u64) << j;
        }
        *word = acc;
    }
    out
}

/// Bitmask over the code domain of size `dict_len`, with bit `i` set for each `i` in `hits`.
fn code_mask(dict_len: usize, hits: impl Iterator<Item = usize>) -> Vec<u64> {
    let mut mask = vec![0u64; dict_len.div_ceil(64)];
    for i in hits {
        mask[i / 64] |= 1u64 << (i % 64);
    }
    mask
}

fn mask_has(mask: &[u64], c: usize) -> bool {
    mask[c / 64] >> (c % 64) & 1 == 1
}

fn assert_code_capacity(rows: usize) {
    assert!(
        rows <= u32::MAX as usize + 1,
        "{rows} rows exceed u32 code capacity"
    );
}

/// Dictionary-encoded `i64` column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DictI64 {
    dict: Vec<i64>,
    codes: Vec<u32>,
}

impl DictI64 {
    /// Sorts row indices by value so each row gets its code in one pass. No lookups, no unwrap.
    pub fn encode(values: &[i64]) -> Self {
        assert_code_capacity(values.len());
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_unstable_by_key(|&i| values[i]);
        let mut dict: Vec<i64> = Vec::new();
        let mut codes = vec![0u32; values.len()];
        for &i in &order {
            if dict.last() != Some(&values[i]) {
                dict.push(values[i]);
            }
            codes[i] = (dict.len() - 1) as u32;
        }
        DictI64 { dict, codes }
    }

    pub fn decode(&self) -> Vec<i64> {
        self.codes.iter().map(|&c| self.dict[c as usize]).collect()
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn dict(&self) -> &[i64] {
        &self.dict
    }

    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    /// Binary-searches `rhs` once. Each operator becomes a half-open code range `[a, b)`, optionally negated.
    pub fn filter_cmp(&self, op: Cmp, rhs: i64) -> Bitmap {
        let k = self.dict.len();
        let lo = self.dict.partition_point(|&d| d < rhs);
        let hi = self.dict.partition_point(|&d| d <= rhs);
        let (a, b, negate) = match op {
            Cmp::Lt => (0, lo, false),
            Cmp::Le => (0, hi, false),
            Cmp::Gt => (hi, k, false),
            Cmp::Ge => (lo, k, false),
            // `[lo, hi)` holds one code when `rhs` is in the dict, none otherwise.
            Cmp::Eq => (lo, hi, false),
            Cmp::Ne => (lo, hi, true),
        };
        bitmap_from_codes(&self.codes, |c| {
            let c = c as usize;
            (c >= a && c < b) != negate
        })
    }

    /// Oracle: decode, then compare each value with `Cmp::apply`.
    pub fn filter_cmp_decoded(&self, op: Cmp, rhs: i64) -> Bitmap {
        let bools: Vec<bool> = self
            .decode()
            .into_iter()
            .map(|v| op.apply(v, rhs))
            .collect();
        Bitmap::from_bools(&bools)
    }

    /// Marks the codes of values present in the dict, then scans codes against that mask.
    pub fn filter_in(&self, values: &[i64]) -> Bitmap {
        let mask = code_mask(
            self.dict.len(),
            values
                .iter()
                .filter_map(|v| self.dict.binary_search(v).ok()),
        );
        bitmap_from_codes(&self.codes, |c| mask_has(&mask, c as usize))
    }

    /// Oracle: decode, then test set membership.
    pub fn filter_in_decoded(&self, values: &[i64]) -> Bitmap {
        let set: HashSet<i64> = values.iter().copied().collect();
        let bools: Vec<bool> = self
            .decode()
            .into_iter()
            .map(|v| set.contains(&v))
            .collect();
        Bitmap::from_bools(&bools)
    }
}

/// Dictionary-encoded string column. Strings are ordered by bytes (`String` `Ord`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DictStr {
    dict: Vec<String>,
    codes: Vec<u32>,
}

impl DictStr {
    pub fn encode(values: &[&str]) -> Self {
        assert_code_capacity(values.len());
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_unstable_by(|&a, &b| values[a].cmp(values[b]));
        let mut dict: Vec<String> = Vec::new();
        let mut codes = vec![0u32; values.len()];
        for &i in &order {
            if dict.last().map(String::as_str) != Some(values[i]) {
                dict.push(values[i].to_string());
            }
            codes[i] = (dict.len() - 1) as u32;
        }
        DictStr { dict, codes }
    }

    pub fn decode(&self) -> Vec<String> {
        self.codes
            .iter()
            .map(|&c| self.dict[c as usize].clone())
            .collect()
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn dict(&self) -> &[String] {
        &self.dict
    }

    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    fn code_of(&self, v: &str) -> Option<usize> {
        self.dict.binary_search_by(|d| d.as_str().cmp(v)).ok()
    }

    /// A value absent from the dict returns all-false without scanning codes.
    pub fn filter_eq(&self, v: &str) -> Bitmap {
        match self.code_of(v) {
            Some(code) => bitmap_from_codes(&self.codes, |c| c as usize == code),
            None => Bitmap::new(self.codes.len()),
        }
    }

    /// Oracle: decode, then compare each string.
    pub fn filter_eq_decoded(&self, v: &str) -> Bitmap {
        let bools: Vec<bool> = self.decode().iter().map(|s| s == v).collect();
        Bitmap::from_bools(&bools)
    }

    pub fn filter_in(&self, values: &[&str]) -> Bitmap {
        let mask = code_mask(
            self.dict.len(),
            values.iter().filter_map(|v| self.code_of(v)),
        );
        bitmap_from_codes(&self.codes, |c| mask_has(&mask, c as usize))
    }

    /// Oracle: decode, then test set membership.
    pub fn filter_in_decoded(&self, values: &[&str]) -> Bitmap {
        let set: HashSet<&str> = values.iter().copied().collect();
        let bools: Vec<bool> = self
            .decode()
            .iter()
            .map(|s| set.contains(s.as_str()))
            .collect();
        Bitmap::from_bools(&bools)
    }
}
