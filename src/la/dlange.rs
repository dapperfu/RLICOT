//! DLANGE: norm of a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::simd::mat_col;
use faer::MatRef;

/// Matrix norm selector (Fortran NORM = 'M', '1'/'O', 'I', 'F'/'E').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    Max,
    One,
    Inf,
    Frobenius,
}

/// Norm of the entries selected by `inc(i, j)`, with `diag1` replacing the
/// diagonal by ones; shared by DLANGE and DLANTR.
pub(crate) fn norm_of(norm: Norm, a: MatRef<'_, f64>, inc: impl Fn(usize, usize) -> bool, diag1: bool) -> f64 {
    let (m, n) = a.shape();
    if m.min(n) == 0 {
        return 0.0;
    }
    let el = |i: usize, j: usize| {
        if diag1 && i == j {
            1.0
        } else if inc(i, j) {
            a[(i, j)].abs()
        } else {
            0.0
        }
    };
    match norm {
        Norm::Max => {
            let mut v: f64 = 0.0;
            for j in 0..n {
                for i in 0..m {
                    let e = el(i, j);
                    if v < e || e.is_nan() {
                        v = e;
                    }
                }
            }
            v
        }
        Norm::One => (0..n).map(|j| (0..m).map(|i| el(i, j)).sum::<f64>()).fold(0.0, f64::max),
        Norm::Inf => (0..m).map(|i| (0..n).map(|j| el(i, j)).sum::<f64>()).fold(0.0, f64::max),
        Norm::Frobenius => {
            let s = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| el(i, j)).fold(0.0, f64::hypot);
            s
        }
    }
}

/// DLANGE: the `norm` of the general matrix `a` (0 for an empty matrix).
pub fn dlange(norm: Norm, a: MatRef<'_, f64>) -> f64 {
    // Reference: plans/20261219_184953_simd-vectorization.md
    let (m, n) = a.shape();
    if m.min(n) == 0 || norm == Norm::Frobenius {
        return norm_of(norm, a, |_, _| true, false);
    }
    match norm {
        Norm::Max => {
            let mut v: f64 = 0.0;
            for j in 0..n {
                for x in mat_col(a, j).iter() {
                    let e = x.abs();
                    if v < e || e.is_nan() {
                        v = e;
                    }
                }
            }
            v
        }
        Norm::One => (0..n).map(|j| abs_sum(&mat_col(a, j))).fold(0.0, f64::max),
        _ => {
            // Row sums accumulated column by column keep each row's order.
            let mut r = vec![0.0; m];
            for j in 0..n {
                for (ri, x) in r.iter_mut().zip(mat_col(a, j).iter()) {
                    *ri += x.abs();
                }
            }
            r.into_iter().fold(0.0, f64::max)
        }
    }
}

/// Sum of absolute values in eight interleaved lanes.
fn abs_sum(x: &[f64]) -> f64 {
    let mut acc = [0.0; 8];
    let mut ch = x.chunks_exact(8);
    for c in &mut ch {
        for k in 0..8 {
            acc[k] += c[k].abs();
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for v in ch.remainder() {
        s += v.abs();
    }
    s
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
