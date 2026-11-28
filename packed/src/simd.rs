//! NEON kernel for `PackedColumn::filter_cmp`. Codes are compared in their own lane width (u8/u16/u32/u64
//! lanes, or nibbles/2-bit fields split out of u8 lanes); nothing is decoded to i64. Each run of 64 codes
//! produces one output bitmap word. The scalar reference is `PackedColumn::filter_cmp_scalar`.
//!
//! Specialised widths: 1 (plain word ops, no NEON needed), 2, 4, 8, 16, 32, 64. Every other width returns 0
//! groups done and the caller runs the scalar per-code loop.

use crate::Cmp;

/// Proof that NEON was detected at runtime on little-endian aarch64. Only `detect` constructs it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Neon(());

impl Neon {
    pub(crate) fn detect() -> Option<Neon> {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Some(Neon(()));
            }
        }
        None
    }

    /// Compares the first `groups * 64` codes of one block against `r` (already translated to code space and
    /// inside `[0, 2^width - 1]`) and writes `out[g]` for each group `g`. `codes` is the block's packed words.
    /// Returns how many codes were handled: `groups * 64`, or 0 if `width` has no specialised kernel.
    pub(crate) fn groups(
        self,
        codes: &[u64],
        width: u32,
        groups: usize,
        op: Cmp,
        r: u64,
        out: &mut [u64],
    ) -> usize {
        assert!(
            codes.len() >= groups * width as usize,
            "packed words too short"
        );
        assert!(out.len() >= groups, "output too short");
        let (base, invert) = split(op);
        let done = match width {
            1 => {
                groups_w1(&codes[..groups], base, r, &mut out[..groups]);
                true
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            // SAFETY: `self` exists only if NEON was detected on little-endian aarch64 (see `detect`), and the
            // asserts above give the length precondition of `groups_neon`.
            2 | 4 | 8 | 16 | 32 | 64 => unsafe {
                neon::groups_neon(codes, width, groups, base, r, out)
            },
            _ => false,
        };
        if !done {
            return 0;
        }
        if invert {
            // Full groups only: every bit of these words is a real row.
            for w in &mut out[..groups] {
                *w = !*w;
            }
        }
        groups * 64
    }
}

/// The three primitive comparisons; the other three are their negations.
const GT: u8 = 0;
const GE: u8 = 1;
const EQ: u8 = 2;

/// `op(code, r)` == `base(code, r) ^ invert`.
fn split(op: Cmp) -> (u8, bool) {
    match op {
        Cmp::Gt => (GT, false),
        Cmp::Ge => (GE, false),
        Cmp::Eq => (EQ, false),
        Cmp::Le => (GT, true),
        Cmp::Lt => (GE, true),
        Cmp::Ne => (EQ, true),
    }
}

/// Width 1: each packed word already holds 64 codes in row order, so the result is a function of the word.
fn groups_w1(codes: &[u64], base: u8, r: u64, out: &mut [u64]) {
    for (o, &x) in out.iter_mut().zip(codes) {
        *o = match (base, r) {
            (GT, 0) => x,
            (GT, _) => 0,
            (GE, 0) => !0,
            (GE, _) => x,
            (_, 0) => !x,
            (_, _) => x,
        };
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::{EQ, GE, GT};
    use std::arch::aarch64::{
        uint16x8_t, uint32x4_t, uint64x2_t, uint8x16_t, vandq_u8, vceqq_u16, vceqq_u32, vceqq_u64,
        vceqq_u8, vcgeq_u16, vcgeq_u32, vcgeq_u64, vcgeq_u8, vcgtq_u16, vcgtq_u32, vcgtq_u64,
        vcgtq_u8, vcombine_u16, vcombine_u32, vcombine_u8, vdupq_n_u16, vdupq_n_u32, vdupq_n_u64,
        vdupq_n_u8, vgetq_lane_u64, vld1q_u16, vld1q_u32, vld1q_u64, vld1q_u8, vmovn_u16,
        vmovn_u32, vmovn_u64, vpaddq_u8, vreinterpretq_u16_u8, vreinterpretq_u64_u8,
        vreinterpretq_u8_u16, vshrq_n_u8, vzip1q_u16, vzip1q_u8, vzip2q_u16, vzip2q_u8,
    };

    /// Dispatches on width and comparison once per block. Returns true (always, for the widths it is called
    /// with) after writing `out[..groups]`.
    ///
    /// # Safety
    /// NEON must be available, the target little-endian, `width` one of 2, 4, 8, 16, 32, 64,
    /// `codes.len() >= groups * width` and `out.len() >= groups`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn groups_neon(
        codes: &[u64],
        width: u32,
        groups: usize,
        base: u8,
        r: u64,
        out: &mut [u64],
    ) -> bool {
        macro_rules! go {
            ($f:ident) => {
                match base {
                    GT => run(codes, width, groups, out, |p| $f::<GT>(p, r)),
                    GE => run(codes, width, groups, out, |p| $f::<GE>(p, r)),
                    _ => run(codes, width, groups, out, |p| $f::<EQ>(p, r)),
                }
            };
        }
        match width {
            2 => go!(group_w2),
            4 => go!(group_w4),
            8 => go!(group_w8),
            16 => go!(group_w16),
            32 => go!(group_w32),
            64 => go!(group_w64),
            _ => return false,
        }
        true
    }

    /// Calls `f` on the start of each group's `width` words and stores the returned bitmap word.
    #[inline(always)]
    fn run(
        codes: &[u64],
        width: u32,
        groups: usize,
        out: &mut [u64],
        f: impl Fn(*const u64) -> u64,
    ) {
        // `chunks_exact(width)` yields only complete groups of `width` words (64 codes each); with
        // `codes.len() >= groups * width` (caller precondition) the first `groups` chunks all exist.
        for (o, chunk) in out[..groups]
            .iter_mut()
            .zip(codes.chunks_exact(width as usize))
        {
            *o = f(chunk.as_ptr());
        }
    }

    // SAFETY (all `group_w*` below): the caller (`run`) passes a pointer to the start of a chunk of exactly
    // `width` u64 words = `8 * width` bytes, all inside `codes`. Each function reads exactly those bytes:
    // w2 one 16-byte load, w4 two, w8 four, w16 eight, w32 sixteen, w64 thirty-two. The chunk starts on a
    // u64 boundary, so u16/u32/u64 lane loads are naturally aligned (vld1q needs only element alignment).
    // On little-endian, code i (bits i*width.. of the word stream) is lane i of the u8/u16/u32/u64 view
    // for widths 8..64, and bits (i % (8/width))*width of byte i/(8/width) for widths 2 and 4.
    // NEON availability is guaranteed by `groups_neon`'s precondition (these are inlined into it).
    //
    // SAFETY (`cmp*`, `narrow*`, `bits64`): `unsafe fn` only because NEON intrinsics are; they take and return
    // vector values and touch no memory, except `bits64`, whose single `vld1q_u8` reads the 16-byte constant
    // `WEIGHTS` (in bounds, u8 needs no alignment). NEON availability as above.

    #[inline(always)]
    unsafe fn cmp8<const B: u8>(a: uint8x16_t, r: uint8x16_t) -> uint8x16_t {
        match B {
            GT => vcgtq_u8(a, r),
            GE => vcgeq_u8(a, r),
            _ => vceqq_u8(a, r),
        }
    }

    #[inline(always)]
    unsafe fn cmp16<const B: u8>(a: uint16x8_t, r: uint16x8_t) -> uint16x8_t {
        match B {
            GT => vcgtq_u16(a, r),
            GE => vcgeq_u16(a, r),
            _ => vceqq_u16(a, r),
        }
    }

    #[inline(always)]
    unsafe fn cmp32<const B: u8>(a: uint32x4_t, r: uint32x4_t) -> uint32x4_t {
        match B {
            GT => vcgtq_u32(a, r),
            GE => vcgeq_u32(a, r),
            _ => vceqq_u32(a, r),
        }
    }

    #[inline(always)]
    unsafe fn cmp64<const B: u8>(a: uint64x2_t, r: uint64x2_t) -> uint64x2_t {
        match B {
            GT => vcgtq_u64(a, r),
            GE => vcgeq_u64(a, r),
            _ => vceqq_u64(a, r),
        }
    }

    /// 64 byte masks (0x00/0xFF, in row order) -> one bitmap word, bit i = mask i.
    #[inline(always)]
    unsafe fn bits64(m: [uint8x16_t; 4]) -> u64 {
        const WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let w = vld1q_u8(WEIGHTS.as_ptr());
        // Three pairwise-add rounds sum each run of 8 weighted bytes into one byte, in order.
        let a = vpaddq_u8(vandq_u8(m[0], w), vandq_u8(m[1], w));
        let b = vpaddq_u8(vandq_u8(m[2], w), vandq_u8(m[3], w));
        let c = vpaddq_u8(a, b);
        let d = vpaddq_u8(c, c);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(d))
    }

    #[inline(always)]
    unsafe fn narrow16(m: [uint16x8_t; 8]) -> [uint8x16_t; 4] {
        let n = |a, b| vcombine_u8(vmovn_u16(a), vmovn_u16(b));
        [n(m[0], m[1]), n(m[2], m[3]), n(m[4], m[5]), n(m[6], m[7])]
    }

    #[inline(always)]
    unsafe fn narrow32(m: [uint32x4_t; 16]) -> [uint16x8_t; 8] {
        let mut o = [vdupq_n_u16(0); 8];
        for (j, oj) in o.iter_mut().enumerate() {
            *oj = vcombine_u16(vmovn_u32(m[2 * j]), vmovn_u32(m[2 * j + 1]));
        }
        o
    }

    #[inline(always)]
    unsafe fn narrow64(m: [uint64x2_t; 32]) -> [uint32x4_t; 16] {
        let mut o = [vdupq_n_u32(0); 16];
        for (j, oj) in o.iter_mut().enumerate() {
            *oj = vcombine_u32(vmovn_u64(m[2 * j]), vmovn_u64(m[2 * j + 1]));
        }
        o
    }

    #[inline(always)]
    unsafe fn group_w8<const B: u8>(p: *const u64, r: u64) -> u64 {
        let p = p as *const u8;
        let rv = vdupq_n_u8(r as u8);
        bits64([
            cmp8::<B>(vld1q_u8(p), rv),
            cmp8::<B>(vld1q_u8(p.add(16)), rv),
            cmp8::<B>(vld1q_u8(p.add(32)), rv),
            cmp8::<B>(vld1q_u8(p.add(48)), rv),
        ])
    }

    #[inline(always)]
    unsafe fn group_w16<const B: u8>(p: *const u64, r: u64) -> u64 {
        let p = p as *const u16;
        let rv = vdupq_n_u16(r as u16);
        let mut m = [rv; 8];
        for (i, mi) in m.iter_mut().enumerate() {
            *mi = cmp16::<B>(vld1q_u16(p.add(8 * i)), rv);
        }
        bits64(narrow16(m))
    }

    #[inline(always)]
    unsafe fn group_w32<const B: u8>(p: *const u64, r: u64) -> u64 {
        let p = p as *const u32;
        let rv = vdupq_n_u32(r as u32);
        let mut m = [rv; 16];
        for (i, mi) in m.iter_mut().enumerate() {
            *mi = cmp32::<B>(vld1q_u32(p.add(4 * i)), rv);
        }
        bits64(narrow16(narrow32(m)))
    }

    #[inline(always)]
    unsafe fn group_w64<const B: u8>(p: *const u64, r: u64) -> u64 {
        let rv = vdupq_n_u64(r);
        let mut m = [rv; 32];
        for (i, mi) in m.iter_mut().enumerate() {
            *mi = cmp64::<B>(vld1q_u64(p.add(2 * i)), rv);
        }
        bits64(narrow16(narrow32(narrow64(m))))
    }

    /// Width 4: byte k holds code 2k (low nibble) and 2k+1 (high nibble). 32 bytes per group.
    #[inline(always)]
    unsafe fn group_w4<const B: u8>(p: *const u64, r: u64) -> u64 {
        let p = p as *const u8;
        let rv = vdupq_n_u8(r as u8);
        let lo_mask = vdupq_n_u8(0x0F);
        let half = |v: uint8x16_t| {
            let lo = cmp8::<B>(vandq_u8(v, lo_mask), rv);
            let hi = cmp8::<B>(vshrq_n_u8::<4>(v), rv);
            // Interleave back to row order: lo0, hi0, lo1, hi1, ...
            (vzip1q_u8(lo, hi), vzip2q_u8(lo, hi))
        };
        let (a, b) = half(vld1q_u8(p));
        let (c, d) = half(vld1q_u8(p.add(16)));
        bits64([a, b, c, d])
    }

    /// Width 2: byte k holds codes 4k..4k+3 at bit offsets 0, 2, 4, 6. 16 bytes per group.
    #[inline(always)]
    unsafe fn group_w2<const B: u8>(p: *const u64, r: u64) -> u64 {
        let v = vld1q_u8(p as *const u8);
        let rv = vdupq_n_u8(r as u8);
        let three = vdupq_n_u8(3);
        let m0 = cmp8::<B>(vandq_u8(v, three), rv);
        let m1 = cmp8::<B>(vandq_u8(vshrq_n_u8::<2>(v), three), rv);
        let m2 = cmp8::<B>(vandq_u8(vshrq_n_u8::<4>(v), three), rv);
        let m3 = cmp8::<B>(vshrq_n_u8::<6>(v), rv);
        // (m0,m1) and (m2,m3) byte pairs, then pairs of pairs, give m0_k, m1_k, m2_k, m3_k in row order.
        let quad = |a: uint8x16_t, b: uint8x16_t| {
            let (a, b) = (vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b));
            (
                vreinterpretq_u8_u16(vzip1q_u16(a, b)),
                vreinterpretq_u8_u16(vzip2q_u16(a, b)),
            )
        };
        let (e0, e1) = quad(vzip1q_u8(m0, m1), vzip1q_u8(m2, m3));
        let (e2, e3) = quad(vzip2q_u8(m0, m1), vzip2q_u8(m2, m3));
        bits64([e0, e1, e2, e3])
    }
}
