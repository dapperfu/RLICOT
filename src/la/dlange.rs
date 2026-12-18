//! DLANGE: matrix norms of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatRef;

/// Norm selector of DLANGE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// 'M': largest absolute entry.
    Max,
    /// '1' / 'O': maximum column sum.
    One,
    /// 'I': maximum row sum.
    Inf,
    /// 'F' / 'E': Frobenius norm.
    Frobenius,
}

/// DLANGE: the selected norm of `a` (0 for an empty matrix).
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    let (m, n) = a.shape();
    if m == 0 || n == 0 {
        return 0.0;
    }
    // NaN propagates as in reference DLANGE (DISNAN checks).
    let maxp = |acc: f64, x: f64| if acc < x || x.is_nan() { x } else { acc };
    match norm {
        Norm::Max => (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).fold(0.0, |s, (i, j)| maxp(s, a[(i, j)].abs())),
        Norm::One => (0..n).fold(0.0, |s, j| maxp(s, (0..m).map(|i| a[(i, j)].abs()).sum())),
        Norm::Inf => (0..m).fold(0.0, |s, i| maxp(s, (0..n).map(|j| a[(i, j)].abs()).sum())),
        Norm::Frobenius => a.norm_l2(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn norms() {
        let a = mat![[1.0, -2.0], [3.0, 4.0]];
        assert_eq!(dlange(Norm::Max, a.as_ref()), 4.0);
        assert_eq!(dlange(Norm::One, a.as_ref()), 6.0);
        assert_eq!(dlange(Norm::Inf, a.as_ref()), 7.0);
        assert!((dlange(Norm::Frobenius, a.as_ref()) - 30f64.sqrt()).abs() < 1e-14);
    }
}
