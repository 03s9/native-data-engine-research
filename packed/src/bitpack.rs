//! Int64 column as frame-of-reference + bit-packing, one block of `BLOCK` values at a time.
//!
//! Block layout: `base` is the block minimum, `width` the bits needed for `max - min` (0 when constant),
//! and codes `value - base` are packed little-endian into `words[word_off..]`. Values never cross a block
//! boundary; inside a block a code may span two adjacent words.
//!
//! `filter_cmp` compares codes against a translated rhs and never decodes (NEON where available);
//! `filter_cmp_scalar` is the scalar reference kernel and `filter_cmp_decoded` the oracle.

use crate::{bitmap::Bitmap, simd::Neon, Cmp};

pub const BLOCK: usize = 1024;

/// Bytes per block header counted by `packed_bytes`: base (8) + width (1) + word offset (8).
const HEADER_BYTES: usize = 8 + 1 + 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    base: i64,
    width: u32,
    word_off: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedColumn {
    blocks: Vec<Block>,
    words: Vec<u64>,
    len: usize,
}

impl PackedColumn {
    pub fn encode(values: &[i64]) -> PackedColumn {
        let mut blocks = Vec::with_capacity(values.len().div_ceil(BLOCK));
        let mut words: Vec<u64> = Vec::new();
        for chunk in values.chunks(BLOCK) {
            let min = *chunk.iter().min().expect("chunks are non-empty");
            let max = *chunk.iter().max().expect("chunks are non-empty");
            // wrapping_sub then reinterpret: exact unsigned difference even for i64::MIN..i64::MAX.
            let range = max.wrapping_sub(min) as u64;
            let width = 64 - range.leading_zeros();
            let word_off = words.len();
            words.resize(word_off + (chunk.len() * width as usize).div_ceil(64), 0);
            for (i, &v) in chunk.iter().enumerate() {
                put_code(&mut words[word_off..], width, i, v.wrapping_sub(min) as u64);
            }
            blocks.push(Block {
                base: min,
                width,
                word_off,
            });
        }
        PackedColumn {
            blocks,
            words,
            len: values.len(),
        }
    }

    pub fn decode(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(self.len);
        for (b, blk) in self.blocks.iter().enumerate() {
            let codes = &self.words[blk.word_off..];
            for i in 0..self.block_len(b) {
                out.push(blk.base.wrapping_add(get_code(codes, blk.width, i) as i64));
            }
        }
        out
    }

    /// Decodes block `b` (rows `b * BLOCK..`) into `out` with the same per-code decoder as `decode`, and
    /// returns the block's row count. Lets a caller decode-then-scan without allocating 8 bytes per row.
    pub fn decode_block(&self, b: usize, out: &mut [i64; BLOCK]) -> usize {
        let blk = self.blocks[b];
        let n = self.block_len(b);
        let codes = &self.words[blk.word_off..];
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = blk.base.wrapping_add(get_code(codes, blk.width, i) as i64);
        }
        n
    }

    /// `(base, width, packed words)` of block `b`; lets a benchmark write its own decoder. The slice runs to
    /// the end of the column's word buffer, so a caller reads only the first `ceil(len * width / 64)` words.
    pub fn block_parts(&self, b: usize) -> (i64, u32, &[u64]) {
        let blk = self.blocks[b];
        (blk.base, blk.width, &self.words[blk.word_off..])
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bit width of each block, in block order.
    pub fn block_widths(&self) -> impl Iterator<Item = u32> + '_ {
        self.blocks.iter().map(|b| b.width)
    }

    /// Payload bytes: packed words plus `HEADER_BYTES` per block.
    pub fn packed_bytes(&self) -> usize {
        self.words.len() * 8 + self.blocks.len() * HEADER_BYTES
    }

    pub fn get(&self, i: usize) -> i64 {
        assert!(i < self.len, "index {i} out of range {}", self.len);
        let blk = self.blocks[i / BLOCK];
        let code = get_code(&self.words[blk.word_off..], blk.width, i % BLOCK);
        blk.base.wrapping_add(code as i64)
    }

    /// Compare-on-codes filter. Output bit `i` is set iff `value[i] op rhs`. Uses the NEON kernel when it
    /// is detected at runtime (aarch64) and the block width has one (see `simd.rs`); otherwise identical to
    /// `filter_cmp_scalar`.
    pub fn filter_cmp(&self, op: Cmp, rhs: i64) -> Bitmap {
        self.filter_with(op, rhs, Neon::detect())
    }

    /// Scalar reference kernel on packed codes: one `get_code` per row, no SIMD.
    pub fn filter_cmp_scalar(&self, op: Cmp, rhs: i64) -> Bitmap {
        self.filter_with(op, rhs, None)
    }

    fn filter_with(&self, op: Cmp, rhs: i64, neon: Option<Neon>) -> Bitmap {
        let mut bm = Bitmap::new(self.len);
        let out = bm.words_mut();
        for (b, blk) in self.blocks.iter().enumerate() {
            let n = self.block_len(b);
            let row0 = b * BLOCK;
            // Every value in the block is base + code with code in [0, max_code].
            let max_code = (1i128 << blk.width) - 1;
            let r = rhs as i128 - blk.base as i128;
            if r < 0 {
                // rhs is below every value in the block.
                if matches!(op, Cmp::Ne | Cmp::Gt | Cmp::Ge) {
                    set_run(out, row0, n);
                }
                continue;
            }
            if r > max_code {
                // rhs is above every value in the block.
                if matches!(op, Cmp::Ne | Cmp::Lt | Cmp::Le) {
                    set_run(out, row0, n);
                }
                continue;
            }
            let r = r as u64;
            let codes =
                &self.words[blk.word_off..blk.word_off + (n * blk.width as usize).div_ceil(64)];
            // Blocks start at multiples of 64 rows, so group g of the block is output word row0 / 64 + g.
            let done = match neon {
                Some(neon) => neon.groups(codes, blk.width, n / 64, op, r, &mut out[row0 / 64..]),
                None => 0,
            };
            for i in done..n {
                if cmp_code(op, get_code(codes, blk.width, i), r) {
                    let row = row0 + i;
                    out[row / 64] |= 1u64 << (row % 64);
                }
            }
        }
        bm
    }

    /// Oracle: decode, then apply `Cmp::apply` row by row.
    pub fn filter_cmp_decoded(&self, op: Cmp, rhs: i64) -> Bitmap {
        let bools: Vec<bool> = self
            .decode()
            .into_iter()
            .map(|v| op.apply(v, rhs))
            .collect();
        Bitmap::from_bools(&bools)
    }

    fn block_len(&self, b: usize) -> usize {
        (self.len - b * BLOCK).min(BLOCK)
    }
}

/// Writes code `i` (already masked to `width` bits) into `words`. `words` must be zeroed beforehand.
fn put_code(words: &mut [u64], width: u32, i: usize, code: u64) {
    if width == 0 {
        return;
    }
    let bit = i * width as usize;
    let (w, s) = (bit / 64, bit % 64);
    words[w] |= code << s;
    if s + width as usize > 64 {
        // s > 0 here, because width <= 64.
        words[w + 1] |= code >> (64 - s);
    }
}

fn get_code(words: &[u64], width: u32, i: usize) -> u64 {
    if width == 0 {
        return 0;
    }
    let bit = i * width as usize;
    let (w, s) = (bit / 64, bit % 64);
    let mut v = words[w] >> s;
    if s + width as usize > 64 {
        v |= words[w + 1] << (64 - s);
    }
    if width == 64 {
        v
    } else {
        v & ((1u64 << width) - 1)
    }
}

fn cmp_code(op: Cmp, code: u64, r: u64) -> bool {
    match op {
        Cmp::Eq => code == r,
        Cmp::Ne => code != r,
        Cmp::Lt => code < r,
        Cmp::Le => code <= r,
        Cmp::Gt => code > r,
        Cmp::Ge => code >= r,
    }
}

/// Sets bits `row0..row0 + n` in the output words.
fn set_run(out: &mut [u64], row0: usize, n: usize) {
    for row in row0..row0 + n {
        out[row / 64] |= 1u64 << (row % 64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const ALL_OPS: [Cmp; 6] = [Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Le, Cmp::Gt, Cmp::Ge];

    /// Largest offset representable in `width` bits.
    fn max_offset(width: u32) -> u64 {
        if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        }
    }

    fn assert_roundtrip(values: &[i64]) {
        let col = PackedColumn::encode(values);
        assert_eq!(col.len(), values.len());
        assert_eq!(col.decode(), values);
        for (i, &v) in values.iter().enumerate().step_by(37) {
            assert_eq!(col.get(i), v, "get({i})");
        }
        if let Some(&last) = values.last() {
            assert_eq!(col.get(values.len() - 1), last);
        }
    }

    /// rhs candidates: extremes plus every value and its neighbours (capped for speed).
    fn rhs_candidates(values: &[i64]) -> Vec<i64> {
        let mut c = vec![i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        for &v in values.iter().step_by(values.len() / 40 + 1) {
            c.push(v);
            c.push(v.wrapping_add(1));
            c.push(v.wrapping_sub(1));
        }
        c
    }

    fn assert_filters_match(values: &[i64]) {
        let col = PackedColumn::encode(values);
        for rhs in rhs_candidates(values) {
            for op in ALL_OPS {
                assert_eq!(
                    col.filter_cmp(op, rhs),
                    col.filter_cmp_decoded(op, rhs),
                    "op={op:?} rhs={rhs} n={}",
                    values.len()
                );
            }
        }
    }

    #[test]
    fn roundtrip_boundary_lengths() {
        let mut rng = StdRng::seed_from_u64(11);
        for n in [0usize, 1, 2, 63, 64, 65, 1023, 1024, 1025, 2049] {
            let v: Vec<i64> = (0..n).map(|_| rng.gen()).collect();
            assert_roundtrip(&v);
        }
    }

    #[test]
    fn decode_block_matches_decode() {
        let values: Vec<i64> = (0..2500).map(|i| (i * 7919) % 3001 - 1500).collect();
        let col = PackedColumn::encode(&values);
        let mut buf = [0i64; BLOCK];
        let mut all = Vec::new();
        for b in 0..values.len().div_ceil(BLOCK) {
            let n = col.decode_block(b, &mut buf);
            all.extend_from_slice(&buf[..n]);
        }
        assert_eq!(all, values);
    }

    #[test]
    fn empty_column() {
        let col = PackedColumn::encode(&[]);
        assert!(col.is_empty());
        assert_eq!(col.packed_bytes(), 0);
        assert!(col.decode().is_empty());
        assert_eq!(col.filter_cmp(Cmp::Eq, 0).len(), 0);
    }

    #[test]
    fn every_width_roundtrips_and_is_detected() {
        let mut rng = StdRng::seed_from_u64(12);
        for width in 0..=64u32 {
            let max_off = max_offset(width);
            for _ in 0..3 {
                // No wrap past i64::MAX, so the signed span equals the offset span. A wrapping block
                // still roundtrips but gets width 64 (see encode), which this test does not expect.
                let base: i64 = if width == 64 {
                    rng.gen()
                } else {
                    rng.gen_range(i64::MIN..=i64::MAX - max_off as i64)
                };
                // Force offsets 0 and max_off so the block range is exactly `width` bits.
                let mut offs: Vec<u64> = vec![0, max_off];
                offs.extend((0..1500).map(|_| rng.gen_range(0..=max_off)));
                let values: Vec<i64> = offs.iter().map(|&o| base.wrapping_add(o as i64)).collect();
                let col = PackedColumn::encode(&values);
                assert_eq!(col.blocks[0].width, width, "width {width}");
                assert_roundtrip(&values);
                assert_filters_match(&values[..200]);
            }
        }
    }

    #[test]
    fn extremes_mixed() {
        let values = [i64::MIN, i64::MAX, 0, -1, 1, i64::MIN, i64::MAX];
        assert_roundtrip(&values);
        assert_filters_match(&values);
        let col = PackedColumn::encode(&values);
        assert_eq!(col.blocks[0].width, 64);
    }

    #[test]
    fn constant_column_has_zero_width_and_no_words() {
        for v in [0i64, -7, i64::MIN, i64::MAX] {
            let values = vec![v; 2049];
            let col = PackedColumn::encode(&values);
            assert!(col.blocks.iter().all(|b| b.width == 0));
            assert!(col.words.is_empty());
            assert_eq!(col.packed_bytes(), 3 * HEADER_BYTES);
            assert_roundtrip(&values);
            assert_filters_match(&values);
        }
    }

    #[test]
    fn packed_bytes_counts_words_and_headers() {
        let values: Vec<i64> = (0..BLOCK as i64).collect(); // max code 1023 -> width 10
        let col = PackedColumn::encode(&values);
        assert_eq!(col.blocks[0].width, 10);
        assert_eq!(col.packed_bytes(), 160 * 8 + HEADER_BYTES); // 1024 * 10 bits = 160 words
    }

    #[test]
    fn filters_match_oracle_on_small_columns() {
        let mut rng = StdRng::seed_from_u64(13);
        for n in [0usize, 1, 2, 5, 63, 64, 65, 1025] {
            let v: Vec<i64> = (0..n).map(|_| rng.gen_range(-50..50)).collect();
            assert_filters_match(&v);
        }
    }

    #[test]
    fn filter_bits_beyond_len_stay_zero() {
        let values: Vec<i64> = (0..70).collect();
        let col = PackedColumn::encode(&values);
        let bm = col.filter_cmp(Cmp::Ge, 0);
        assert_eq!(bm.count_ones(), 70);
        assert_eq!(bm.words()[1] >> 6, 0);
    }
}
