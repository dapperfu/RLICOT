//! DLANGE: norms of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatRef;

/// Norm selector of DLANGE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// Largest absolute entry ('M').
    Max,
    /// Largest column sum ('1', 'O').
    One,
    /// Largest row sum ('I').
    Inf,
    /// Frobenius norm ('F', 'E').
    Frobenius,
}

/// DLANGE: the selected norm of `a`; 0 for an empty matrix.
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 {
        return 0.0;
    }
    match norm {
        Norm::Max => {
            let mut v: f64 = 0.0;
            for j in 0..n {
                for i in 0..m {
                    let t = a[(i, j)].abs();
                    if v < t || t.is_nan() {
                        v = t;
                    }
                }
            }
            v
        }
        Norm::One => (0..n)
            .map(|j| (0..m).map(|i| a[(i, j)].abs()).sum::<f64>())
            .fold(0.0, |v, s| if v < s || s.is_nan() { s } else { v }),
        Norm::Inf => (0..m)
            .map(|i| (0..n).map(|j| a[(i, j)].abs()).sum::<f64>())
            .fold(0.0, |v, s| if v < s || s.is_nan() { s } else { v }),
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
