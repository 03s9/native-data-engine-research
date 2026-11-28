//! Differential tests: compare-on-codes kernel (`filter_cmp`) against the decode-then-`Cmp::apply` oracle.

use packed::bitpack::{PackedColumn, BLOCK};
use packed::Cmp;
use rand::{rngs::StdRng, Rng, SeedableRng};

const ALL_OPS: [Cmp; 6] = [Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Le, Cmp::Gt, Cmp::Ge];

/// Column of `n` values whose block ranges are chosen by `mode`.
fn random_column(rng: &mut StdRng, n: usize, mode: u32) -> Vec<i64> {
    match mode % 5 {
        // Random full-range values: width 64 in nearly every block.
        0 => (0..n).map(|_| rng.gen::<i64>()).collect(),
        // Narrow range around a random base, which may sit near either i64 extreme.
        1 => {
            let base: i64 = rng.gen();
            let bits: u32 = rng.gen_range(0..=20);
            let span = rng.gen_range(0..=(1u64 << bits));
            (0..n)
                .map(|_| base.wrapping_add(rng.gen_range(0..=span) as i64))
                .collect()
        }
        // Random width per block, values spanning exactly that width.
        2 => {
            let mut out = Vec::with_capacity(n);
            while out.len() < n {
                let width = rng.gen_range(0..=64u32);
                let max_off = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                let base: i64 = rng.gen();
                let take = (n - out.len()).min(BLOCK);
                for _ in 0..take {
                    out.push(base.wrapping_add(rng.gen_range(0..=max_off) as i64));
                }
            }
            out
        }
        // Mixed extremes and small values.
        3 => {
            let pool = [i64::MIN, i64::MAX, 0, -1, 1, i64::MIN + 1, i64::MAX - 1];
            (0..n)
                .map(|_| {
                    if rng.gen_bool(0.5) {
                        pool[rng.gen_range(0..pool.len())]
                    } else {
                        rng.gen_range(-8..8)
                    }
                })
                .collect()
        }
        // Constant column.
        _ => vec![rng.gen::<i64>(); n],
    }
}

/// rhs values exercising below-range, at-min, inside, at-max, above-range, and i64 extremes.
fn rhs_cases(rng: &mut StdRng, values: &[i64]) -> Vec<i64> {
    let mut c = vec![i64::MIN, i64::MAX, 0, -1, 1];
    let lo = values.iter().copied().min();
    let hi = values.iter().copied().max();
    for v in lo.into_iter().chain(hi) {
        c.extend([v, v.wrapping_add(1), v.wrapping_sub(1)]);
    }
    if !values.is_empty() {
        for _ in 0..4 {
            let v = values[rng.gen_range(0..values.len())];
            c.extend([v, v.wrapping_add(1), v.wrapping_sub(1)]);
        }
    }
    c.push(rng.gen());
    c
}

#[test]
fn random_cases_zero_divergences() {
    let mut rng = StdRng::seed_from_u64(0xB17_9AC4);
    let lengths = [0usize, 1, 2, 63, 64, 65, 1023, 1024, 1025, 2049, 3000];
    let mut cases = 0u64;
    let mut divergences = 0u64;
    for iter in 0..3000u32 {
        let n = if iter % 3 == 0 {
            rng.gen_range(0..=2100)
        } else {
            lengths[rng.gen_range(0..lengths.len())]
        };
        let mode: u32 = rng.gen();
        let values = random_column(&mut rng, n, mode);
        let col = PackedColumn::encode(&values);
        assert_eq!(col.decode(), values, "roundtrip iter={iter} n={n}");
        for rhs in rhs_cases(&mut rng, &values) {
            for op in ALL_OPS {
                cases += 1;
                if col.filter_cmp(op, rhs) != col.filter_cmp_decoded(op, rhs) {
                    divergences += 1;
                    eprintln!("divergence: iter={iter} n={n} op={op:?} rhs={rhs}");
                }
            }
        }
    }
    eprintln!("bitpack differential: {cases} comparisons, {divergences} divergences");
    assert_eq!(divergences, 0);
}

#[test]
fn every_width_all_ops_at_boundaries() {
    let mut rng = StdRng::seed_from_u64(7);
    for width in 0..=64u32 {
        let max_off = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        for _ in 0..4 {
            let base: i64 = rng.gen();
            let mut values: Vec<i64> = vec![base, base.wrapping_add(max_off as i64)];
            values.extend((0..1100).map(|_| base.wrapping_add(rng.gen_range(0..=max_off) as i64)));
            let col = PackedColumn::encode(&values);
            assert_eq!(col.decode(), values, "width {width}");
            for rhs in rhs_cases(&mut rng, &values) {
                for op in ALL_OPS {
                    assert_eq!(
                        col.filter_cmp(op, rhs),
                        col.filter_cmp_decoded(op, rhs),
                        "width={width} op={op:?} rhs={rhs}"
                    );
                }
            }
        }
    }
}
