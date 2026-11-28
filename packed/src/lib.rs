//! Query kernels that run directly on compressed columns. See docs/RESULTS-PACKED.md.
pub mod bitmap;
pub mod bitpack;
pub mod dict;
pub mod rle;
mod simd;

pub use bitmap::Bitmap;

/// Comparison operator for filters. `rhs` is always a scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Cmp {
    /// Oracle: the one definition of what each operator means.
    pub fn apply(self, lhs: i64, rhs: i64) -> bool {
        match self {
            Cmp::Eq => lhs == rhs,
            Cmp::Ne => lhs != rhs,
            Cmp::Lt => lhs < rhs,
            Cmp::Le => lhs <= rhs,
            Cmp::Gt => lhs > rhs,
            Cmp::Ge => lhs >= rhs,
        }
    }
}
