//! DLANGE: norms of a general matrix. Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatRef;

/// Matrix norm selected by the Fortran NORM character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// 'M': largest absolute entry.
    Max,
    /// 'O' or '1': maximum column sum.
    One,
    /// 'I': maximum row sum.
    Inf,
    /// 'F' or 'E': Frobenius norm.
    Frobenius,
}

/// DLANGE: the `norm` of `a` (0 for an empty matrix; NaN propagates).
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 {
        return 0.0;
    }
    // f64::max drops NaN, so propagate it explicitly as LAPACK's DISNAN does.
    let mx = |v: f64, s: f64| if v < s || s.is_nan() { s } else { v };
    match norm {
        Norm::Max => (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).fold(0.0, |v, (i, j)| mx(v, a[(i, j)].abs())),
        Norm::One => (0..n).fold(0.0, |v, j| mx(v, (0..m).map(|i| a[(i, j)].abs()).sum())),
        Norm::Inf => (0..m).fold(0.0, |v, i| mx(v, (0..n).map(|j| a[(i, j)].abs()).sum())),
        Norm::Frobenius => a.norm_l2(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn norms() {
        let a = mat![[1.0, -2.0], [-3.0, 4.0], [0.5, 0.0]];
        assert_eq!(dlange(Norm::Max, a.as_ref()), 4.0);
        assert_eq!(dlange(Norm::One, a.as_ref()), 6.0);
        assert_eq!(dlange(Norm::Inf, a.as_ref()), 7.0);
        assert!((dlange(Norm::Frobenius, a.as_ref()) - 30.25f64.sqrt()).abs() < 1e-15);
        let b = mat![[1.0, f64::NAN]];
        assert!(dlange(Norm::One, b.as_ref()).is_nan());
    }
}
