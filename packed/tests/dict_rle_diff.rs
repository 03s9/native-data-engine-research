//! Differential tests: dictionary and RLE kernels vs decode-then-scalar oracles (`Cmp::apply`).

use packed::dict::{DictI64, DictStr};
use packed::rle::RleI64;
use packed::{Bitmap, Cmp};
use rand::{rngs::StdRng, Rng, SeedableRng};

const OPS: [Cmp; 6] = [Cmp::Eq, Cmp::Ne, Cmp::Lt, Cmp::Le, Cmp::Gt, Cmp::Ge];
const LENGTHS: [usize; 7] = [0, 1, 2, 63, 64, 65, 1000];

fn oracle_cmp(values: &[i64], op: Cmp, rhs: i64) -> Bitmap {
    let bools: Vec<bool> = values.iter().map(|&v| op.apply(v, rhs)).collect();
    Bitmap::from_bools(&bools)
}

fn oracle_in(values: &[i64], set: &[i64]) -> Bitmap {
    let bools: Vec<bool> = values.iter().map(|v| set.contains(v)).collect();
    Bitmap::from_bools(&bools)
}

fn oracle_str_eq(values: &[String], v: &str) -> Bitmap {
    let bools: Vec<bool> = values.iter().map(|s| s == v).collect();
    Bitmap::from_bools(&bools)
}

fn oracle_str_in(values: &[String], set: &[&str]) -> Bitmap {
    let bools: Vec<bool> = values.iter().map(|s| set.contains(&s.as_str())).collect();
    Bitmap::from_bools(&bools)
}

/// Column shapes: random full-range, heavy duplicates, i64 extremes, narrow range.
fn i64_column(rng: &mut StdRng, n: usize, kind: usize) -> Vec<i64> {
    match kind % 4 {
        0 => (0..n).map(|_| rng.gen()).collect(),
        1 => {
            let pool: Vec<i64> = (0..rng.gen_range(1..=5)).map(|_| rng.gen()).collect();
            (0..n).map(|_| pool[rng.gen_range(0..pool.len())]).collect()
        }
        2 => {
            let pool = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
            (0..n).map(|_| pool[rng.gen_range(0..pool.len())]).collect()
        }
        _ => {
            let base: i64 = rng.gen_range(-1000..1000);
            (0..n).map(|_| base + rng.gen_range(-3..=3)).collect()
        }
    }
}

/// rhs values: extremes, present values and their neighbours, and random (often absent) values.
fn rhs_candidates(rng: &mut StdRng, values: &[i64]) -> Vec<i64> {
    let mut out = vec![i64::MIN, i64::MAX, 0, -1, 1];
    for _ in 0..8 {
        if values.is_empty() {
            break;
        }
        let v = values[rng.gen_range(0..values.len())];
        out.push(v);
        out.push(v.saturating_sub(1));
        out.push(v.saturating_add(1));
    }
    out.push(rng.gen());
    out.push(rng.gen());
    out
}

fn random_subset(rng: &mut StdRng, values: &[i64]) -> Vec<i64> {
    (0..rng.gen_range(0..=6))
        .map(|_| {
            if !values.is_empty() && rng.gen_bool(0.6) {
                values[rng.gen_range(0..values.len())]
            } else {
                rng.gen()
            }
        })
        .collect()
}

fn assert_sorted_unique<T: Ord>(dict: &[T]) {
    assert!(
        dict.windows(2).all(|w| w[0] < w[1]),
        "dict not sorted-unique"
    );
}

#[test]
fn dict_i64_filters_match_scalar_oracle() {
    let mut rng = StdRng::seed_from_u64(0xD1C7_0001);
    let mut checks = 0usize;
    for &n in &LENGTHS {
        for trial in 0..300 {
            let values = i64_column(&mut rng, n, trial);
            let d = DictI64::encode(&values);
            assert_eq!(d.len(), n);
            assert_eq!(d.is_empty(), n == 0);
            assert_eq!(d.decode(), values, "roundtrip n={n} trial={trial}");
            assert_sorted_unique(d.dict());
            assert!(d.codes().iter().all(|&c| (c as usize) < d.dict().len()));

            for rhs in rhs_candidates(&mut rng, &values) {
                for op in OPS {
                    let want = oracle_cmp(&values, op, rhs);
                    assert_eq!(
                        d.filter_cmp(op, rhs),
                        want,
                        "{op:?} {rhs} n={n} trial={trial}"
                    );
                    assert_eq!(d.filter_cmp_decoded(op, rhs), want);
                    checks += 1;
                }
            }
            for _ in 0..4 {
                let set = random_subset(&mut rng, &values);
                assert_eq!(d.filter_in(&set), oracle_in(&values, &set), "in {set:?}");
                assert_eq!(d.filter_in_decoded(&set), oracle_in(&values, &set));
                checks += 1;
            }
        }
    }
    assert!(checks > 100_000, "too few checks: {checks}");
}

#[test]
fn dict_i64_rhs_absent_below_inside_above_range() {
    let d = DictI64::encode(&[10, 20, 30, 20]);
    let values = [10, 20, 30, 20];
    for rhs in [i64::MIN, 5, 9, 10, 11, 15, 20, 25, 30, 31, 35, i64::MAX] {
        for op in OPS {
            assert_eq!(
                d.filter_cmp(op, rhs),
                oracle_cmp(&values, op, rhs),
                "{op:?} {rhs}"
            );
        }
    }
    // Absent Eq selects nothing; absent Ne selects everything.
    assert_eq!(d.filter_cmp(Cmp::Eq, 15).count_ones(), 0);
    assert_eq!(d.filter_cmp(Cmp::Ne, 15).count_ones(), 4);
}

#[test]
fn dict_i64_empty_single_and_all_distinct() {
    let empty = DictI64::encode(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.decode(), Vec::<i64>::new());
    for op in OPS {
        assert_eq!(empty.filter_cmp(op, 0).len(), 0);
        assert_eq!(empty.filter_cmp(op, 0), oracle_cmp(&[], op, 0));
    }
    assert_eq!(empty.filter_in(&[1, 2]).len(), 0);

    let single = DictI64::encode(&[i64::MIN]);
    assert_eq!(single.dict(), &[i64::MIN]);
    assert_eq!(single.filter_cmp(Cmp::Eq, i64::MIN).count_ones(), 1);
    assert_eq!(single.filter_cmp(Cmp::Lt, i64::MIN).count_ones(), 0);

    let distinct: Vec<i64> = (0..200).rev().map(|x| x * 7 - 300).collect();
    let d = DictI64::encode(&distinct);
    assert_eq!(d.dict().len(), 200);
    assert_eq!(d.decode(), distinct);
    for rhs in [-301, -300, 0, 6, 7, 1393, 1400] {
        for op in OPS {
            assert_eq!(d.filter_cmp(op, rhs), oracle_cmp(&distinct, op, rhs));
        }
    }
}

const STR_POOL: [&str; 11] = [
    "",
    "a",
    "ab",
    "abc",
    "b",
    "é",
    "日本",
    "日本語",
    "🦀",
    "Z",
    "a\u{0}",
];
const STR_CHARS: [char; 5] = ['a', 'b', 'é', '日', '🦀'];

fn random_str(rng: &mut StdRng) -> String {
    let n = rng.gen_range(0..5);
    (0..n)
        .map(|_| STR_CHARS[rng.gen_range(0..STR_CHARS.len())])
        .collect()
}

fn string_column(rng: &mut StdRng, n: usize, kind: usize) -> Vec<String> {
    match kind % 3 {
        0 => (0..n).map(|_| random_str(rng)).collect(),
        1 => (0..n)
            .map(|_| STR_POOL[rng.gen_range(0..STR_POOL.len())].to_string())
            .collect(),
        _ => {
            let pool: Vec<String> = (0..rng.gen_range(1..=4)).map(|_| random_str(rng)).collect();
            (0..n)
                .map(|_| pool[rng.gen_range(0..pool.len())].clone())
                .collect()
        }
    }
}

#[test]
fn dict_str_filters_match_scalar_oracle() {
    let mut rng = StdRng::seed_from_u64(0xD1C7_0002);
    let mut checks = 0usize;
    for &n in &LENGTHS {
        for trial in 0..300 {
            let values = string_column(&mut rng, n, trial);
            let refs: Vec<&str> = values.iter().map(String::as_str).collect();
            let d = DictStr::encode(&refs);
            assert_eq!(d.len(), n);
            assert_eq!(d.is_empty(), n == 0);
            assert_eq!(d.decode(), values, "roundtrip n={n} trial={trial}");
            assert_sorted_unique(d.dict());

            let mut probes: Vec<String> = values.iter().take(6).cloned().collect();
            probes.push(random_str(&mut rng));
            probes.push("zzz-absent".to_string());
            probes.extend(STR_POOL.iter().map(|s| s.to_string()));
            for p in &probes {
                assert_eq!(d.filter_eq(p), oracle_str_eq(&values, p), "eq {p:?} n={n}");
                assert_eq!(d.filter_eq_decoded(p), oracle_str_eq(&values, p));
                checks += 1;
            }
            for _ in 0..4 {
                let set: Vec<&str> = (0..rng.gen_range(0..=5))
                    .map(|_| probes[rng.gen_range(0..probes.len())].as_str())
                    .collect();
                assert_eq!(
                    d.filter_in(&set),
                    oracle_str_in(&values, &set),
                    "in {set:?}"
                );
                assert_eq!(d.filter_in_decoded(&set), oracle_str_in(&values, &set));
                checks += 1;
            }
        }
    }
    assert!(checks > 40_000, "too few checks: {checks}");
}

#[test]
fn dict_str_empty_string_and_unicode_are_distinct_values() {
    let values = ["日本", "", "🦀", "", "é", "日本語"];
    let d = DictStr::encode(&values);
    assert_eq!(d.dict().len(), 5);
    assert_eq!(d.filter_eq("").count_ones(), 2);
    assert_eq!(d.filter_eq("日本").count_ones(), 1);
    assert_eq!(d.filter_eq("日").count_ones(), 0);
    assert_eq!(d.filter_in(&["", "🦀", "missing"]).count_ones(), 3);
    let empty = DictStr::encode(&[]);
    assert_eq!(empty.filter_eq("x").len(), 0);
    assert_eq!(empty.filter_in(&["x"]).len(), 0);
}

fn random_runs(rng: &mut StdRng) -> (Vec<i64>, Vec<usize>) {
    const LEN_CHOICES: [usize; 9] = [1, 2, 63, 64, 65, 127, 128, 129, 200];
    let runs = rng.gen_range(0..=12);
    let mut values = Vec::with_capacity(runs);
    let mut lengths = Vec::with_capacity(runs);
    for _ in 0..runs {
        values.push(match rng.gen_range(0..3) {
            0 => rng.gen(),
            1 => [i64::MIN, -1, 0, 1, i64::MAX][rng.gen_range(0..5)],
            _ => rng.gen_range(-4..4),
        });
        lengths.push(if rng.gen_bool(0.5) {
            LEN_CHOICES[rng.gen_range(0..LEN_CHOICES.len())]
        } else {
            rng.gen_range(1..200)
        });
    }
    (values, lengths)
}

fn expand(values: &[i64], lengths: &[usize]) -> Vec<i64> {
    values
        .iter()
        .zip(lengths)
        .flat_map(|(&v, &n)| std::iter::repeat_n(v, n))
        .collect()
}

fn oracle_sum(rows: &[i64]) -> i128 {
    rows.iter().map(|&v| v as i128).sum()
}

fn assert_rle_matches(r: &RleI64, rows: &[i64], rhs_list: &[i64]) {
    assert_eq!(r.len(), rows.len());
    assert_eq!(r.count(), rows.len());
    assert_eq!(r.decode(), rows);
    assert_eq!(r.sum(), oracle_sum(rows), "sum");
    assert_eq!(r.min(), rows.iter().copied().min(), "min");
    assert_eq!(r.max(), rows.iter().copied().max(), "max");
    for &rhs in rhs_list {
        for op in OPS {
            let want = oracle_cmp(rows, op, rhs);
            assert_eq!(r.filter_cmp(op, rhs), want, "{op:?} {rhs}");
            assert_eq!(r.filter_cmp_decoded(op, rhs), want);
        }
    }
}

#[test]
fn rle_random_runs_match_oracle() {
    let mut rng = StdRng::seed_from_u64(0x51E0_0001);
    for trial in 0..2000 {
        let (values, lengths) = random_runs(&mut rng);
        let rows = expand(&values, &lengths);
        let from = RleI64::from_runs(&values, &lengths);
        assert_eq!(from.runs(), lengths.iter().filter(|&&n| n > 0).count());
        let mut rhs = vec![i64::MIN, i64::MAX, 0, -1, 1, rng.gen()];
        rhs.extend(
            values
                .iter()
                .flat_map(|&v| [v, v.saturating_add(1), v.saturating_sub(1)]),
        );
        assert_rle_matches(&from, &rows, &rhs);
        // encode() merges adjacent equal runs, so run count may shrink but rows must not change.
        let enc = RleI64::encode(&rows);
        assert!(enc.runs() <= from.runs(), "trial {trial}");
        assert_rle_matches(&enc, &rows, &rhs);
    }
}

#[test]
fn rle_encode_matches_oracle_for_all_lengths_and_shapes() {
    let mut rng = StdRng::seed_from_u64(0x51E0_0002);
    for &n in &LENGTHS {
        for trial in 0..300 {
            let values = i64_column(&mut rng, n, trial);
            let enc = RleI64::encode(&values);
            let rhs = rhs_candidates(&mut rng, &values);
            assert_rle_matches(&enc, &values, &rhs);
        }
    }
}

#[test]
fn rle_run_placement_across_word_boundaries_exhaustive() {
    // A target run of length `len` at every start offset `a` in 0..=70, so it starts and ends
    // on every bit position of a 64-bit word and crosses word boundaries.
    for a in 0..=70usize {
        for len in 0..=140usize {
            let values = [0i64, 7, 0];
            let lengths = [a, len, 5];
            let rows = expand(&values, &lengths);
            let r = RleI64::from_runs(&values, &lengths);
            for op in [Cmp::Eq, Cmp::Ne, Cmp::Gt, Cmp::Le] {
                assert_eq!(
                    r.filter_cmp(op, 7),
                    oracle_cmp(&rows, op, 7),
                    "a={a} len={len} {op:?}"
                );
            }
            assert_eq!(r.sum(), oracle_sum(&rows), "a={a} len={len}");
        }
    }
}

#[test]
fn rle_long_run_over_64_bits() {
    let r = RleI64::from_runs(&[1, 2, 3, 4], &[100, 1, 63, 130]);
    let rows = r.decode();
    assert_eq!(rows.len(), 294);
    for rhs in [0, 1, 2, 3, 4, 5] {
        for op in OPS {
            assert_eq!(r.filter_cmp(op, rhs), oracle_cmp(&rows, op, rhs));
        }
    }
    assert_eq!(r.filter_cmp(Cmp::Eq, 1).count_ones(), 100);
    assert_eq!(r.filter_cmp(Cmp::Eq, 4).count_ones(), 130);
}

#[test]
fn rle_empty_and_single_run() {
    let empty = RleI64::encode(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.runs(), 0);
    assert_eq!(empty.sum(), 0);
    assert_eq!(empty.count(), 0);
    assert_eq!(empty.min(), None);
    assert_eq!(empty.max(), None);
    assert_eq!(empty.filter_cmp(Cmp::Ge, 0).len(), 0);
    assert_eq!(RleI64::from_runs(&[5], &[0]).len(), 0);

    let single = RleI64::encode(&[-9; 70]);
    assert_eq!(single.runs(), 1);
    assert_eq!(single.sum(), -630);
    assert_eq!(single.min(), Some(-9));
    assert_eq!(single.max(), Some(-9));
    assert_eq!(single.filter_cmp(Cmp::Eq, -9).count_ones(), 70);
}

#[test]
fn rle_aggregates_at_i64_and_usize_extremes() {
    let r = RleI64::from_runs(&[i64::MAX, i64::MIN], &[usize::MAX / 2, 1]);
    let expected = i64::MAX as i128 * (usize::MAX / 2) as i128 + i64::MIN as i128;
    assert_eq!(r.sum(), expected);
    assert_eq!(r.min(), Some(i64::MIN));
    assert_eq!(r.max(), Some(i64::MAX));

    // Largest possible logical column (one run of usize::MAX rows): the sum must still fit in i128.
    let big = RleI64::from_runs(&[i64::MIN], &[usize::MAX]);
    assert_eq!(big.len(), usize::MAX);
    assert_eq!(big.count(), usize::MAX);
    assert_eq!(big.sum(), i64::MIN as i128 * usize::MAX as i128);
    assert_eq!(
        RleI64::from_runs(&[i64::MAX], &[usize::MAX]).sum(),
        i64::MAX as i128 * usize::MAX as i128
    );
}

#[test]
fn rle_billion_rows_from_three_runs_is_exact() {
    // 10^9 logical rows from three runs. Aggregates are O(runs), so no row is materialized.
    let r = RleI64::from_runs(&[5, -3, 7], &[400_000_000, 300_000_000, 300_000_000]);
    assert_eq!(r.len(), 1_000_000_000);
    assert_eq!(r.count(), 1_000_000_000);
    assert_eq!(r.runs(), 3);
    assert_eq!(
        r.sum(),
        5 * 400_000_000i128 - 3 * 300_000_000i128 + 7 * 300_000_000i128
    );
    assert_eq!(r.min(), Some(-3));
    assert_eq!(r.max(), Some(7));
}
