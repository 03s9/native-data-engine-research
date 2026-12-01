//! packed_bench: filter on a bit-packed Int64 column, compare-on-codes vs decode-then-scan vs plain scan.
//! Decision rule and results: docs/RESULTS-PACKED.md. Std only; hand-rolled RNG.
//!
//! Arms (all build a fresh `Bitmap` per call):
//!   a   plain `Vec<i64>` scan, one output word per 64 rows (whatever LLVM emits for it)
//!   b   `PackedColumn::decode()` (allocates 8 bytes/row) then the same scan as `a`
//!   b2  `decode_block` into a 1024-value stack buffer, then the same scan (no 8N allocation)
//!   c   `PackedColumn::filter_cmp` (NEON kernel where the width has one)
//!   d   `PackedColumn::filter_cmp_scalar` (control: compare-on-codes without SIMD)
//!   a2  plain `Vec<i64>` scan with explicit NEON 64-bit compares (fair uncompressed baseline; = `a` off aarch64)
//!   b3  per-width specialised decoder into a 1024-value stack buffer, then the same scan as `a` (fair decode baseline)

use packed::bitpack::{PackedColumn, BLOCK};
use packed::{Bitmap, Cmp};
use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

type BoxResult<T> = Result<T, Box<dyn std::error::Error>>;

const WIDTHS: [u32; 6] = [1, 4, 8, 16, 32, 64];
const SELS: [f64; 3] = [0.01, 0.5, 0.99];
const OPS: [Cmp; 2] = [Cmp::Gt, Cmp::Eq];
const ARMS: [&str; 7] = ["a", "b", "b2", "c", "d", "a2", "b3"];
const FULL_NS: [usize; 4] = [1 << 16, 1 << 20, 1 << 24, 1 << 26];
const QUICK_NS: [usize; 2] = [1 << 16, 1 << 20];
const MIN_REGION_NS: f64 = 1e6;

struct Opts {
    csv: Option<String>,
    quick: bool,
}

struct Row {
    width: u32,
    n: usize,
    sel_target: f64,
    sel_measured: f64,
    op: Cmp,
    arm: &'static str,
    rep: usize,
    k: usize,
    ns_per_call: f64,
    packed_bytes: usize,
}

/// One grid point: medians per arm in ns/tuple, in `ARMS` order.
struct Point {
    width: u32,
    n: usize,
    sel_target: f64,
    op: Cmp,
    med: [f64; 7],
}

struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        // xorshift64*; state never zero (seeded with an odd constant).
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in [0, bound) for bound >= 1 (modulo bias is irrelevant here).
    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

fn max_code(width: u32) -> u64 {
    if width == 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// Values `base + code`. Code = max with probability `sel`, otherwise uniform in [0, max). Rows 0 and 1 of
/// every block are forced to codes 0 and max so every block has exactly `width` bits. Then `Gt base+max-1`
/// and `Eq base+max` both select the `max` rows (about `sel` of them).
fn gen(width: u32, n: usize, sel: f64) -> (Vec<i64>, i64) {
    let m = max_code(width);
    let base = if width == 64 { i64::MIN } else { -12_345 };
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15 ^ ((width as u64) << 32) ^ n as u64);
    let values = (0..n)
        .map(|i| {
            let code = match i % BLOCK {
                0 => 0,
                1 => m,
                _ if rng.unit() < sel => m,
                _ => rng.below(m),
            };
            base.wrapping_add(code as i64)
        })
        .collect();
    (values, base)
}

#[inline(always)]
fn scan_into(values: &[i64], out: &mut [u64], f: impl Fn(i64) -> bool) {
    for (o, chunk) in out.iter_mut().zip(values.chunks(64)) {
        let mut w = 0u64;
        for (j, &v) in chunk.iter().enumerate() {
            w |= (f(v) as u64) << j;
        }
        *o = w;
    }
}

/// Monomorphises `scan_into` per operator so the comparison is not a runtime branch per row.
fn scan_op(values: &[i64], out: &mut [u64], op: Cmp, rhs: i64) {
    match op {
        Cmp::Eq => scan_into(values, out, |v| v == rhs),
        Cmp::Ne => scan_into(values, out, |v| v != rhs),
        Cmp::Lt => scan_into(values, out, |v| v < rhs),
        Cmp::Le => scan_into(values, out, |v| v <= rhs),
        Cmp::Gt => scan_into(values, out, |v| v > rhs),
        Cmp::Ge => scan_into(values, out, |v| v >= rhs),
    }
}

fn arm_a(values: &[i64], op: Cmp, rhs: i64) -> Bitmap {
    let mut bm = Bitmap::new(values.len());
    scan_op(values, bm.words_mut(), op, rhs);
    bm
}

fn arm_b(col: &PackedColumn, op: Cmp, rhs: i64) -> Bitmap {
    let decoded = col.decode();
    arm_a(&decoded, op, rhs)
}

fn arm_b2(col: &PackedColumn, op: Cmp, rhs: i64) -> Bitmap {
    let mut bm = Bitmap::new(col.len());
    let out = bm.words_mut();
    let mut buf = [0i64; BLOCK];
    for b in 0..col.len().div_ceil(BLOCK) {
        let n = col.decode_block(b, &mut buf);
        scan_op(&buf[..n], &mut out[b * (BLOCK / 64)..], op, rhs);
    }
    bm
}

/// Plain scan with NEON 64-bit compares: two rows per vector, mask bits packed with a weighted horizontal add.
#[cfg(target_arch = "aarch64")]
fn arm_a2(values: &[i64], op: Cmp, rhs: i64) -> Bitmap {
    use std::arch::aarch64::*;
    #[inline(always)]
    fn go(values: &[i64], out: &mut [u64], cmp: impl Fn(int64x2_t) -> uint64x2_t) {
        // SAFETY: NEON is mandatory on aarch64; every load reads 2 i64 from a 2-element chunk.
        unsafe {
            let weights = vld1q_u64([1u64, 2].as_ptr());
            for (o, chunk) in out.iter_mut().zip(values.chunks(64)) {
                let mut w = 0u64;
                let (pairs, tail) = chunk.as_chunks::<2>();
                for (j, p) in pairs.iter().enumerate() {
                    let m = cmp(vld1q_s64(p.as_ptr()));
                    w |= vaddvq_u64(vandq_u64(m, weights)) << (2 * j);
                }
                if let [v] = tail {
                    // Odd last row: compare it in a lane pair with a duplicate, keep lane 0.
                    let pair = [*v, *v];
                    let m = cmp(vld1q_s64(pair.as_ptr()));
                    w |= (vgetq_lane_u64(m, 0) & 1) << (chunk.len() - 1);
                }
                *o = w;
            }
        }
    }
    let mut bm = Bitmap::new(values.len());
    let out = bm.words_mut();
    // SAFETY: NEON is mandatory on aarch64; `vdupq_n_s64` has no memory precondition.
    let r = unsafe { vdupq_n_s64(rhs) };
    // SAFETY (all closures): register-only NEON compares.
    match op {
        Cmp::Gt => go(values, out, |v| unsafe { vcgtq_s64(v, r) }),
        Cmp::Ge => go(values, out, |v| unsafe { vcgeq_s64(v, r) }),
        Cmp::Lt => go(values, out, |v| unsafe { vcltq_s64(v, r) }),
        Cmp::Le => go(values, out, |v| unsafe { vcleq_s64(v, r) }),
        Cmp::Eq => go(values, out, |v| unsafe { vceqq_s64(v, r) }),
        Cmp::Ne => go(values, out, |v| unsafe {
            veorq_u64(vceqq_s64(v, r), vdupq_n_u64(u64::MAX))
        }),
    }
    bm
}

#[cfg(not(target_arch = "aarch64"))]
fn arm_a2(values: &[i64], op: Cmp, rhs: i64) -> Bitmap {
    arm_a(values, op, rhs)
}

/// Decoder specialised by width: fixed-lane shifts out of each packed word, no per-code branch.
#[inline(always)]
fn unpack<const W: u32>(base: i64, words: &[u64], out: &mut [i64]) {
    let per = (64 / W) as usize;
    let mask = (1u64 << W) - 1;
    for (w, chunk) in words.iter().zip(out.chunks_mut(per)) {
        for (j, o) in chunk.iter_mut().enumerate() {
            *o = base.wrapping_add(((w >> (j as u32 * W)) & mask) as i64);
        }
    }
}

fn decode_block_fast(col: &PackedColumn, b: usize, buf: &mut [i64; BLOCK]) -> usize {
    let n = (col.len() - b * BLOCK).min(BLOCK);
    let (base, width, words) = col.block_parts(b);
    match width {
        0 => buf[..n].fill(base),
        1 => unpack::<1>(base, words, &mut buf[..n]),
        2 => unpack::<2>(base, words, &mut buf[..n]),
        4 => unpack::<4>(base, words, &mut buf[..n]),
        8 => unpack::<8>(base, words, &mut buf[..n]),
        16 => unpack::<16>(base, words, &mut buf[..n]),
        32 => unpack::<32>(base, words, &mut buf[..n]),
        64 => unpack_64(base, words, &mut buf[..n]),
        _ => return col.decode_block(b, buf),
    }
    n
}

fn unpack_64(base: i64, words: &[u64], out: &mut [i64]) {
    for (w, o) in words.iter().zip(out.iter_mut()) {
        *o = base.wrapping_add(*w as i64);
    }
}

fn arm_b3(col: &PackedColumn, op: Cmp, rhs: i64) -> Bitmap {
    let mut bm = Bitmap::new(col.len());
    let out = bm.words_mut();
    let mut buf = [0i64; BLOCK];
    for b in 0..col.len().div_ceil(BLOCK) {
        let n = decode_block_fast(col, b, &mut buf);
        scan_op(&buf[..n], &mut out[b * (BLOCK / 64)..], op, rhs);
    }
    bm
}

fn run_arm(arm: &str, values: &[i64], col: &PackedColumn, op: Cmp, rhs: i64) -> Bitmap {
    match arm {
        "a" => arm_a(values, op, rhs),
        "b" => arm_b(col, op, rhs),
        "b2" => arm_b2(col, op, rhs),
        "c" => col.filter_cmp(op, rhs),
        "a2" => arm_a2(values, op, rhs),
        "b3" => arm_b3(col, op, rhs),
        _ => col.filter_cmp_scalar(op, rhs),
    }
}

/// Runs `f` K times in one region and returns mean ns per call. The last output is dropped after the clock.
fn time_region(k: usize, n: usize, f: &mut dyn FnMut() -> Bitmap) -> BoxResult<f64> {
    let start = Instant::now();
    let mut keep = None;
    for i in 0..k {
        let out = black_box(f());
        if out.len() != n {
            return Err(format!("output has {} rows, expected {n}", out.len()).into());
        }
        if i + 1 == k {
            keep = Some(out);
        }
    }
    let total = start.elapsed().as_nanos() as f64;
    drop(keep);
    Ok(total / k as f64)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn shell(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|e| format!("({cmd} failed: {e})"))
}

#[allow(clippy::too_many_arguments)]
fn run_point(
    width: u32,
    n: usize,
    sel: f64,
    op: Cmp,
    values: &[i64],
    col: &PackedColumn,
    base: i64,
    reps: usize,
    rows: &mut Vec<Row>,
) -> BoxResult<Point> {
    let m = max_code(width);
    let rhs = match op {
        Cmp::Gt => base.wrapping_add(m.wrapping_sub(1) as i64),
        _ => base.wrapping_add(m as i64),
    };

    // Correctness before timing: every arm equals arm a, and c equals the scalar kernel bit for bit.
    let reference = arm_a(values, op, rhs);
    for arm in ARMS {
        if run_arm(arm, values, col, op, rhs) != reference {
            return Err(
                format!("w={width} n={n} sel={sel} op={op:?}: arm {arm} differs from a").into(),
            );
        }
    }
    let sel_measured = reference.count_ones() as f64 / n as f64;
    drop(reference);

    // Calibrate K on the fastest arm (one untimed warm-up call each, then one timed call each).
    let mut fastest = f64::MAX;
    for arm in ARMS {
        let mut f = || run_arm(arm, values, col, op, rhs);
        time_region(1, n, &mut f)?;
        fastest = fastest.min(time_region(1, n, &mut f)?);
    }
    let k = ((MIN_REGION_NS / fastest.max(1.0)).ceil() as usize).clamp(1, 100_000);

    let mut samples: [Vec<f64>; 7] = Default::default();
    for rep in 0..reps {
        // Arms alternate inside each repetition, all with the same K.
        for (ai, arm) in ARMS.iter().enumerate() {
            let mut f = || run_arm(arm, black_box(values), black_box(col), op, black_box(rhs));
            let t = time_region(k, n, &mut f)?;
            samples[ai].push(t / n as f64);
            rows.push(Row {
                width,
                n,
                sel_target: sel,
                sel_measured,
                op,
                arm,
                rep,
                k,
                ns_per_call: t,
                packed_bytes: col.packed_bytes(),
            });
        }
    }
    let mut med = [0.0; 7];
    for (m, s) in med.iter_mut().zip(samples.iter_mut()) {
        *m = median(s);
    }

    let pb = col.packed_bytes() as f64;
    let [a, b, b2, c, d, a2, b3] = med;
    println!(
        "w={width:<2} N={n:<9} sel={sel:<4} (meas {sel_measured:.4}) op={:<2} K={k:<5} ratio={:>5.2}x | ns/t a={a:.3} b={b:.3} b2={b2:.3} c={c:.3} d={d:.3} a2={a2:.3} b3={b3:.3} | b2/c={:.2} b/c={:.2} a/c={:.2} d/c={:.2} a2/c={:.2} b3/c={:.2} | GB/s c={:.1} a={:.1}",
        format!("{op:?}"),
        8.0 * n as f64 / pb,
        b2 / c,
        b / c,
        a / c,
        d / c,
        a2 / c,
        b3 / c,
        pb / (c * n as f64),
        8.0 / a,
    );
    Ok(Point {
        width,
        n,
        sel_target: sel,
        op,
        med,
    })
}

/// Applies the rule written in docs/RESULTS-PACKED.md to this run alone. The verdict needs both runs.
fn verdict(points: &[Point]) {
    println!("\n== Rule check for THIS run (the hypotheses need both complete runs; see docs/RESULTS-PACKED.md)");
    let check =
        |name: &str, pred: &dyn Fn(&Point) -> bool, ratio: &dyn Fn(&Point) -> f64, thr: f64| {
            let judged: Vec<&Point> = points.iter().filter(|p| pred(p)).collect();
            let fails: Vec<&&Point> = judged.iter().filter(|p| ratio(p) < thr).collect();
            let min = judged
                .iter()
                .map(|p| ratio(p))
                .fold(f64::INFINITY, f64::min);
            println!(
                "{name}: {} points judged, {} below {thr}, min ratio {min:.2} -> {}",
                judged.len(),
                fails.len(),
                if judged.is_empty() {
                    "NO DATA"
                } else if fails.is_empty() {
                    "PASS"
                } else {
                    "FAIL"
                }
            );
            for p in fails {
                println!(
                    "  below: w={} N={} sel={} op={:?} ratio={:.2}",
                    p.width,
                    p.n,
                    p.sel_target,
                    p.op,
                    ratio(p)
                );
            }
        };
    check(
        "H-P1 b2/c (width<=16, all N)",
        &|p| p.width <= 16,
        &|p| p.med[2] / p.med[3],
        1.5,
    );
    check(
        "H-P2 a/c (width<=16, N=64M)",
        &|p| p.width <= 16 && p.n == 1 << 26,
        &|p| p.med[0] / p.med[3],
        1.2,
    );
    check(
        "info: a/c at width 32/64, N=64M",
        &|p| p.width > 16 && p.n == 1 << 26,
        &|p| p.med[0] / p.med[3],
        1.2,
    );
}

fn write_csv(path: &str, rows: &[Row]) -> BoxResult<()> {
    use std::fmt::Write as _;
    let mut s = String::from(
        "width,n,sel_target,sel_measured,op,arm,rep,k,ns_per_call,ns_per_tuple,packed_bytes,plain_bytes\n",
    );
    for r in rows {
        writeln!(
            s,
            "{},{},{},{:.6},{:?},{},{},{},{:.1},{:.4},{},{}",
            r.width,
            r.n,
            r.sel_target,
            r.sel_measured,
            r.op,
            r.arm,
            r.rep,
            r.k,
            r.ns_per_call,
            r.ns_per_call / r.n as f64,
            r.packed_bytes,
            8 * r.n
        )?;
    }
    std::fs::write(path, s)?;
    Ok(())
}

fn parse_args() -> Result<Opts, String> {
    let mut opts = Opts {
        csv: None,
        quick: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--csv" => opts.csv = Some(it.next().ok_or("--csv needs a path")?),
            "--quick" => opts.quick = true,
            "--help" | "-h" => {
                println!("usage: packed_bench [--csv out.csv] [--quick]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(opts)
}

fn main() -> BoxResult<()> {
    let opts = parse_args().map_err(|e| format!("packed_bench: {e}"))?;
    if cfg!(debug_assertions) {
        eprintln!("packed_bench: refusing to measure in a debug build. Run: cargo run --release --bin packed_bench");
        std::process::exit(2);
    }
    let (ns, reps): (&[usize], usize) = if opts.quick {
        (&QUICK_NS, 3)
    } else {
        (&FULL_NS, 9)
    };
    println!("uptime: {}", shell("uptime", &[]));
    println!("packed_bench: filter on FOR+bitpack Int64 column. Arms: a plain Vec<i64> scan | b decode() then scan | b2 decode per 1024-block then scan | c filter_cmp (NEON) | d filter_cmp_scalar | a2 NEON plain scan | b3 specialised decoder then scan");
    println!(
        "Machine: arch={} os={} cpu={} logical_cpus={} mem_bytes={} perflevel0_l2_bytes={} | single laptop, single thread",
        std::env::consts::ARCH,
        std::env::consts::OS,
        shell("sysctl", &["-n", "machdep.cpu.brand_string"]),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        shell("sysctl", &["-n", "hw.memsize"]),
        shell("sysctl", &["-n", "hw.perflevel0.l2cachesize"]),
    );
    println!(
        "Mode: {} | reps {reps} (+warm-up) per point, median reported | K calibrated so a region is ~1 ms on the fastest arm | N grid {ns:?}",
        if opts.quick { "quick" } else { "full" }
    );
    println!("c kernel per width: 1 word ops (no NEON), 2/4/8/16/32/64 NEON lanes; unlisted widths would use the scalar loop");
    println!("GB/s c = packed_bytes / time(c); GB/s a = 8N / time(a). ratio = 8N / packed_bytes.");

    let mut rows = Vec::new();
    let mut points = Vec::new();
    for &n in ns {
        for width in WIDTHS {
            for sel in SELS {
                let (values, base) = gen(width, n, sel);
                let col = PackedColumn::encode(&values);
                if col.block_widths().any(|w| w != width) {
                    return Err(format!("w={width} n={n}: a block has a different width").into());
                }
                for op in OPS {
                    points.push(run_point(
                        width, n, sel, op, &values, &col, base, reps, &mut rows,
                    )?);
                }
            }
        }
    }
    verdict(&points);
    if let Some(path) = &opts.csv {
        write_csv(path, &rows)?;
        println!("\nwrote {} raw rows to {path}", rows.len());
    }
    Ok(())
}
