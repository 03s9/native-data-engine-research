//! Differential tests for the dispatching kernel (`filter_cmp`, NEON on aarch64) against both the scalar
//! kernel (`filter_cmp_scalar`) and the decode-then-compare oracle (`filter_cmp_decoded`).
//! Columns are built so every block has exactly the requested width, otherwise the specialised NEON
//! widths (2, 4, 8, 16, 32, 64) would almost never be exercised.

use packed::bitpack::{PackedColumn, BLOCK};
use packed::{Bitmap, Cmp};
use rand::{rngs::StdRng, Rng, SeedableRng};

const ALL_OPS: [Cmp; 6] = [Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Le, Cmp::Gt, Cmp::Ge];
const LENGTHS: [usize; 14] = [
    0, 1, 2, 15, 16, 17, 63, 64, 65, 1023, 1024, 1025, 1090, 2049,
];

fn max_offset(width: u32) -> u64 {
    if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// `values[skip..skip + n]` of a buffer where every block of the slice spans exactly `width` bits:
/// offsets 0 and max are forced at the first two positions of each block, the rest is random.
/// `skip` makes the slice start at an odd position of the generated buffer.
fn column_of_width(rng: &mut StdRng, width: u32, n: usize, skip: usize) -> Vec<i64> {
    let max_off = max_offset(width);
    let base: i64 = if width == 64 {
        i64::MIN
    } else {
        rng.gen_range(i64::MIN..=i64::MAX - max_off as i64)
    };
    // Bias some offsets to the extremes so Eq/Le/Ge at the boundaries have hits.
    let buf: Vec<i64> = (0..skip + n)
        .map(|i| {
            let off = if i < skip {
                rng.gen()
            } else {
                match ((i - skip) % BLOCK, rng.gen_range(0..8)) {
                    (0, _) => 0,
                    (1, _) => max_off,
                    (_, 0) => 0,
                    (_, 1) => max_off,
                    _ => rng.gen_range(0..=max_off),
                }
            };
            base.wrapping_add(off as i64)
        })
        .collect();
    buf[skip..].to_vec()
}

fn rhs_cases(rng: &mut StdRng, values: &[i64]) -> Vec<i64> {
    let mut c = vec![i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX, 0, -1, 1];
    let lo = values.iter().copied().min();
    let hi = values.iter().copied().max();
    for v in lo.into_iter().chain(hi) {
        c.extend([v, v.wrapping_add(1), v.wrapping_sub(1)]);
    }
    if let (Some(lo), Some(hi)) = (lo, hi) {
        // Midpoint without overflow, and a few random values inside the range.
        c.push(lo + ((hi as i128 - lo as i128) / 2) as i64);
        for _ in 0..3 {
            c.push(values[rng.gen_range(0..values.len())]);
        }
    }
    c
}

fn check_tail_zero(bm: &Bitmap, ctx: &str) {
    assert_eq!(bm.words().len(), bm.len().div_ceil(64), "{ctx}: word count");
    if !bm.len().is_multiple_of(64) {
        let last = *bm.words().last().expect("non-empty");
        assert_eq!(last >> (bm.len() % 64), 0, "{ctx}: bits beyond len");
    }
}

/// Returns the number of (rhs, op) comparisons checked; panics on the first divergence.
fn check_column(rng: &mut StdRng, values: &[i64], ctx: &str) -> u64 {
    let col = PackedColumn::encode(values);
    assert_eq!(col.decode(), values, "{ctx}: roundtrip");
    let mut cases = 0;
    for rhs in rhs_cases(rng, values) {
        for op in ALL_OPS {
            let fast = col.filter_cmp(op, rhs);
            let scalar = col.filter_cmp_scalar(op, rhs);
            let oracle = col.filter_cmp_decoded(op, rhs);
            let c = format!("{ctx} op={op:?} rhs={rhs}");
            assert_eq!(fast.len(), values.len(), "{c}: len");
            check_tail_zero(&fast, &c);
            assert_eq!(fast, oracle, "{c}: dispatching kernel vs oracle");
            assert_eq!(scalar, oracle, "{c}: scalar kernel vs oracle");
            cases += 1;
        }
    }
    cases
}

#[test]
fn every_width_every_boundary_length() {
    let mut rng = StdRng::seed_from_u64(0x0E0_4D1F);
    let mut cases = 0;
    for width in 0..=64u32 {
        for &n in &LENGTHS {
            for skip in [0usize, 3] {
                let values = column_of_width(&mut rng, width, n, skip);
                let col = PackedColumn::encode(&values);
                // Blocks with at least two rows hold offsets 0 and max, so their width is exact.
                for (b, w) in col.block_widths().enumerate() {
                    if (n - b * BLOCK).min(BLOCK) >= 2 {
                        assert_eq!(w, width, "block {b} width, n={n}");
                    }
                }
                cases += check_column(
                    &mut rng,
                    &values,
                    &format!("width={width} n={n} skip={skip}"),
                );
            }
        }
    }
    eprintln!("neon differential (boundary lengths): {cases} comparisons, 0 divergences");
}

#[test]
fn random_widths_lengths_and_offsets() {
    let mut rng = StdRng::seed_from_u64(0x5EED_4E0E);
    let specialised = [1u32, 2, 4, 8, 16, 32, 64];
    let mut cases = 0;
    for iter in 0..3000u32 {
        // Two thirds of the columns use a width with a specialised kernel.
        let width = if iter % 3 == 0 {
            rng.gen_range(0..=64)
        } else {
            specialised[rng.gen_range(0..specialised.len())]
        };
        let n = rng.gen_range(0..=2200);
        let skip = rng.gen_range(0..8);
        let values = column_of_width(&mut rng, width, n, skip);
        cases += check_column(
            &mut rng,
            &values,
            &format!("iter={iter} width={width} n={n} skip={skip}"),
        );
    }
    eprintln!("neon differential (random): {cases} comparisons, 0 divergences");
}

#[test]
fn mixed_widths_across_blocks() {
    // Consecutive blocks of different widths exercise the per-block dispatch and word offsets.
    let mut rng = StdRng::seed_from_u64(99);
    for _ in 0..50 {
        let mut values = Vec::new();
        for _ in 0..rng.gen_range(1..6) {
            let width = [0u32, 1, 2, 3, 4, 8, 13, 16, 32, 33, 64][rng.gen_range(0..11)];
            values.extend(column_of_width(&mut rng, width, BLOCK, 0));
        }
        let tail = rng.gen_range(0..BLOCK);
        values.extend(column_of_width(&mut rng, 8, tail, 0));
        check_column(&mut rng, &values, "mixed");
    }
}
