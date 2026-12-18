//! LAPACK DLANGE: norms of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatRef;

/// Matrix norm selector (Fortran NORM = 'M', '1'/'O', 'I', 'F'/'E').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// Largest absolute entry.
    Max,
    /// Maximum column sum.
    One,
    /// Maximum row sum.
    Inf,
    /// Frobenius norm.
    Frobenius,
}

/// DLANGE: the selected norm of `a` (0 for an empty matrix).
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    let (m, n) = (a.nrows(), a.ncols());
    let mut v = 0.0f64;
    match norm {
        Norm::Max => {
            for j in 0..n {
                for i in 0..m {
                    let x = a[(i, j)].abs();
                    if v < x || x.is_nan() {
                        v = x;
                    }
                }
            }
        }
        Norm::One => {
            for j in 0..n {
                let s: f64 = (0..m).map(|i| a[(i, j)].abs()).sum();
                if v < s || s.is_nan() {
                    v = s;
                }
            }
        }
        Norm::Inf => {
            for i in 0..m {
                let s: f64 = (0..n).map(|j| a[(i, j)].abs()).sum();
                if v < s || s.is_nan() {
                    v = s;
                }
            }
        }
        Norm::Frobenius => {
            // Scaled sum of squares as in DLASSQ, avoiding overflow.
            let amax = dlange(Norm::Max, a);
            if amax == 0.0 || !amax.is_finite() {
                return amax;
            }
            let mut s = 0.0;
            for j in 0..n {
                for i in 0..m {
                    s += (a[(i, j)] / amax).powi(2);
                }
            }
            v = amax * s.sqrt();
        }
    }
    v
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
        assert!((dlange(Norm::Frobenius, a.as_ref()) - 30f64.sqrt()).abs() < 1e-15);
        let big = mat![[3e300, 4e300]];
        assert!((dlange(Norm::Frobenius, big.as_ref()) / 5e300 - 1.0).abs() < 1e-15);
    }
}
