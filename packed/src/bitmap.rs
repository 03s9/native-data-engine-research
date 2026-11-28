//! Selection bitmap: bit `i` set means row `i` passed the filter. Bits at or beyond `len` are always zero.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bitmap {
    words: Vec<u64>,
    len: usize,
}

impl Bitmap {
    pub fn new(len: usize) -> Self {
        Bitmap {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn set(&mut self, i: usize) {
        assert!(i < self.len, "bit {i} out of range {}", self.len);
        self.words[i / 64] |= 1 << (i % 64);
    }

    pub fn get(&self, i: usize) -> bool {
        assert!(i < self.len, "bit {i} out of range {}", self.len);
        self.words[i / 64] >> (i % 64) & 1 == 1
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn from_bools(v: &[bool]) -> Self {
        let mut b = Bitmap::new(v.len());
        for (i, &x) in v.iter().enumerate() {
            if x {
                b.set(i);
            }
        }
        b
    }

    pub fn to_bools(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.get(i)).collect()
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Kernels write whole words. Callers must keep the bits beyond `len` zero.
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_count_over_odd_lengths() {
        for len in [0usize, 1, 63, 64, 65, 130] {
            let v: Vec<bool> = (0..len).map(|i| i % 3 == 0).collect();
            let b = Bitmap::from_bools(&v);
            assert_eq!(b.to_bools(), v);
            assert_eq!(b.count_ones(), v.iter().filter(|x| **x).count());
        }
    }

    #[test]
    #[should_panic]
    fn set_out_of_range_panics() {
        Bitmap::new(3).set(3);
    }
}
