//! MB02SZ: LU factorization of a complex upper Hessenberg matrix (SSS-MB02SZ).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{c64, MatMut};

/// `|re| + |im|` (Fortran DCABS1), used for pivot choice.
pub(crate) fn cabs1(z: c64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// MB02SZ: complex counterpart of [`super::mb02sd`]. `h` is overwritten by
/// `U` and the subdiagonal multipliers of `L`; returns 0-based pivots.
/// INFO = j (1-based) when `U(j,j)` is exactly zero.
pub fn mb02sz(mut h: MatMut<'_, c64>) -> Result<Vec<usize>> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err(Error::IllegalArgument("H"));
    }
    let zero = c64::new(0.0, 0.0);
    let mut ipiv = vec![0; n];
    let mut info = 0;
    for j in 0..n {
        let mut jp = j;
        if j + 1 < n && cabs1(h[(j + 1, j)]) > cabs1(h[(j, j)]) {
            jp = j + 1;
        }
        ipiv[j] = jp;
        if h[(jp, j)] != zero {
            if jp != j {
                for k in j..n {
                    let t = h[(j, k)];
                    h[(j, k)] = h[(jp, k)];
                    h[(jp, k)] = t;
                }
            }
            if j + 1 < n {
                h[(j + 1, j)] = h[(j + 1, j)] / h[(j, j)];
            }
        } else if info == 0 {
            info = j + 1;
        }
        if j + 1 < n {
            let l = h[(j + 1, j)];
            for k in j + 1..n {
                let v = h[(j, k)];
                h[(j + 1, k)] -= l * v;
            }
        }
    }
    if info > 0 {
        return Err(Error::Computation { info: info as i32, reason: "U(i,i) is exactly zero" });
    }
    Ok(ipiv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn reconstructs_h() {
        let n = 3;
        let h0 = Mat::from_fn(n, n, |i, j| {
            if i > j + 1 { c64::new(0.0, 0.0) } else { c64::new((i + 2 * j) as f64 - 1.5, (i * j) as f64 + 0.5 - i as f64) }
        });
        let mut h = h0.clone();
        let ipiv = mb02sz(h.as_mut()).unwrap();
        let mut a = Mat::from_fn(n, n, |i, j| if i <= j { h[(i, j)] } else { c64::new(0.0, 0.0) });
        for j in (0..n - 1).rev() {
            let l = h[(j + 1, j)];
            for k in 0..n {
                let v = a[(j, k)];
                a[(j + 1, k)] += l * v;
            }
            if ipiv[j] != j {
                for k in 0..n {
                    let t = a[(j, k)];
                    a[(j, k)] = a[(ipiv[j], k)];
                    a[(ipiv[j], k)] = t;
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                assert!((a[(i, j)] - h0[(i, j)]).norm() < 1e-13);
            }
        }
    }
}
