//! ZGETRF: complex LU factorization with partial pivoting, `a = P * L * U`.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{c64, MatMut};

/// ZGETRF: factor the m-by-n complex `a` in place into unit lower `L` and
/// upper `U` in the unblocked ZGETF2 order. Pivots are chosen by IZAMAX
/// (largest `|re| + |im|`, first index on ties). Returns the 0-based pivot
/// rows and `Some(i)` (1-based INFO) when `U(i,i)` is exactly zero.
/// Purpose: Complex LU needed by frequency-response routines (TC05AD).
/// Rationale: Pivot order follows LAPACK so condition estimates match.
/// Reference: plans/20261218_173616_complete-slicot-port.md
/// Reference: plans/20261219_184953_simd-vectorization.md
pub fn zgetrf(mut a: MatMut<'_, c64>) -> (Vec<usize>, Option<usize>) {
    let (m, n) = (a.nrows(), a.ncols());
    let cabs1 = |z: c64| z.re.abs() + z.im.abs();
    let mut ipiv = Vec::with_capacity(m.min(n));
    let mut info = None;
    for j in 0..m.min(n) {
        let mut p = j;
        for i in j + 1..m {
            if cabs1(a[(i, j)]) > cabs1(a[(p, j)]) {
                p = i;
            }
        }
        ipiv.push(p);
        if a[(p, j)] != c64::new(0.0, 0.0) {
            if p != j {
                for c in 0..n {
                    let t = a[(p, c)];
                    a[(p, c)] = a[(j, c)];
                    a[(j, c)] = t;
                }
            }
            let r = c64::new(1.0, 0.0) / a[(j, j)];
            for i in j + 1..m {
                a[(i, j)] = a[(i, j)] * r;
            }
        } else if info.is_none() {
            info = Some(j + 1);
        }
        for c in j + 1..n {
            let t = a[(j, c)];
            rank1_col(a.as_mut(), t, j, c, j + 1);
        }
    }
    (ipiv, info)
}

/// Purpose: `a[r0.., dst] -= a[r0.., src] * t` over contiguous column slices.
/// Rationale: same complex operations in the same order, so bit-identical, but
/// without per-element bounds checks; strided views use the indexed loop.
/// Reference: plans/20261219_184953_simd-vectorization.md
fn rank1_col(a: MatMut<'_, c64>, t: c64, src: usize, dst: usize, r0: usize) {
    let len = a.nrows() - r0;
    let (x, y) = a.two_cols_mut(src, dst);
    let (x, mut y) = (x.subrows_mut(r0, len), y.subrows_mut(r0, len));
    match (x.as_ref().try_as_col_major(), y.as_mut().try_as_col_major_mut()) {
        (Some(x), Some(y)) => {
            for (yi, l) in y.as_slice_mut().iter_mut().zip(x.as_slice()) {
                *yi -= *l * t;
            }
        }
        _ => {
            for i in 0..len {
                let l = x[i];
                y[i] -= l * t;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn reconstructs() {
        let z = |r: f64, i: f64| c64::new(r, i);
        let a = Mat::from_fn(3, 3, |i, j| z((i * 3 + j) as f64 + 1.0, if i == j { 2.0 } else { -1.0 }));
        let mut lu = a.clone();
        let (ipiv, info) = zgetrf(lu.as_mut());
        assert!(info.is_none());
        let l = Mat::from_fn(3, 3, |i, j| if i == j { z(1.0, 0.0) } else if i > j { lu[(i, j)] } else { z(0.0, 0.0) });
        let u = Mat::from_fn(3, 3, |i, j| if i <= j { lu[(i, j)] } else { z(0.0, 0.0) });
        let mut pa = a.clone();
        for (k, &p) in ipiv.iter().enumerate() {
            for c in 0..3 {
                let t = pa[(p, c)];
                pa[(p, c)] = pa[(k, c)];
                pa[(k, c)] = t;
            }
        }
        let lu2 = &l * &u;
        for i in 0..3 {
            for j in 0..3 {
                assert!((lu2[(i, j)] - pa[(i, j)]).norm() < 1e-13);
            }
        }
        let mut s = Mat::<c64>::zeros(2, 2);
        assert_eq!(zgetrf(s.as_mut()).1, Some(1));
    }
}
