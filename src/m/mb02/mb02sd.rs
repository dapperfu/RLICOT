//! MB02SD: LU factorization of a real upper Hessenberg matrix (SSS-MB02SD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// MB02SD: `H = P * L * U` with partial pivoting by adjacent row
/// interchanges. On return `h` holds `U` and, on the first subdiagonal,
/// the multipliers of `L`; entries below the subdiagonal are not referenced.
/// Returns the 0-based pivot rows (`ipiv[j]` is `j` or `j + 1`).
/// INFO = j (1-based) when `U(j,j)` is exactly zero; the factorization is
/// still completed in `h`, but the error is returned.
pub fn mb02sd(mut h: MatMut<'_, f64>) -> Result<Vec<usize>> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err(Error::IllegalArgument("H"));
    }
    let mut ipiv = vec![0; n];
    let mut info = 0;
    for j in 0..n {
        let mut jp = j;
        if j + 1 < n && h[(j + 1, j)].abs() > h[(j, j)].abs() {
            jp = j + 1;
        }
        ipiv[j] = jp;
        if h[(jp, j)] != 0.0 {
            if jp != j {
                for k in j..n {
                    let t = h[(j, k)];
                    h[(j, k)] = h[(jp, k)];
                    h[(jp, k)] = t;
                }
            }
            if j + 1 < n {
                h[(j + 1, j)] /= h[(j, j)];
            }
        } else if info == 0 {
            info = j + 1;
        }
        if j + 1 < n {
            let l = h[(j + 1, j)];
            for k in j + 1..n {
                h[(j + 1, k)] -= l * h[(j, k)];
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
    use faer::{mat, Mat};

    #[test]
    fn reconstructs_h() {
        let h0 = mat![[1.0, 2.0, 6.0], [-2.0, -1.0, -1.0], [0.0, 3.0, 1.0]];
        let mut h = h0.clone();
        let ipiv = mb02sd(h.as_mut()).unwrap();
        // Rebuild: apply L(j) then P(j) in reverse order to U.
        let n = 3;
        let mut a = Mat::from_fn(n, n, |i, j| if i <= j { h[(i, j)] } else { 0.0 });
        for j in (0..n - 1).rev() {
            let l = h[(j + 1, j)];
            for k in 0..n {
                a[(j + 1, k)] += l * a[(j, k)];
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
                assert!((a[(i, j)] - h0[(i, j)]).abs() < 1e-14);
            }
        }
        let mut z = mat![[0.0, 1.0], [0.0, 1.0]];
        assert!(matches!(mb02sd(z.as_mut()), Err(Error::Computation { info: 1, .. })));
    }
}
