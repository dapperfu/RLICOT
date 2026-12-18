//! DLANGE: norms of a general matrix, and the `Norm` selector shared with DLANSY.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::MatRef;

/// Matrix norm selector (LAPACK NORM argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// 'M': largest absolute entry.
    Max,
    /// '1' or 'O': maximum column sum.
    One,
    /// 'I': maximum row sum.
    Inf,
    /// 'F' or 'E': Frobenius norm.
    Frobenius,
}

/// Norm of the m-by-n matrix with entries `f(i, j)`.
pub(crate) fn norm_of(norm: Norm, m: usize, n: usize, f: impl Fn(usize, usize) -> f64) -> f64 {
    let mut col = vec![0.0; n];
    let mut row = vec![0.0; m];
    let (mut mx, mut fro) = (0.0f64, 0.0f64);
    let mut nan = false;
    for j in 0..n {
        for i in 0..m {
            let a = f(i, j).abs();
            nan |= a.is_nan();
            mx = mx.max(a);
            col[j] += a;
            row[i] += a;
            fro = fro.hypot(a);
        }
    }
    if nan {
        return f64::NAN;
    }
    match norm {
        Norm::Max => mx,
        Norm::One => col.into_iter().fold(0.0, f64::max),
        Norm::Inf => row.into_iter().fold(0.0, f64::max),
        Norm::Frobenius => fro,
    }
}

/// DLANGE: `norm` of the general matrix `a` (0 when empty).
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    norm_of(norm, a.nrows(), a.ncols(), |i, j| a[(i, j)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn norms() {
        let a = mat![[1.0, -2.0], [3.0, 4.0]];
        assert_eq!(dlange(Norm::One, a.as_ref()), 6.0);
        assert_eq!(dlange(Norm::Inf, a.as_ref()), 7.0);
        assert_eq!(dlange(Norm::Max, a.as_ref()), 4.0);
        assert!((dlange(Norm::Frobenius, a.as_ref()) - 30f64.sqrt()).abs() < 1e-15);
    }
}
