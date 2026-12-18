//! MB02RZ: solve a complex Hessenberg system from its MB02SZ factorization (SSS-MB02RZ).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::{c64, MatMut, MatRef};

/// Complex transposition mode (Fortran TRANS = 'N', 'T', 'C').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransC {
    No,
    Trans,
    ConjTrans,
}

/// MB02RZ: overwrite `b` with the solution of `op(H) X = B`, where `h` and
/// `ipiv` come from [`super::mb02sz`].
pub fn mb02rz(trans: TransC, h: MatRef<'_, c64>, ipiv: &[usize], mut b: MatMut<'_, c64>) -> Result<()> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err(Error::IllegalArgument("H"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if ipiv.len() < n || ipiv.iter().take(n).any(|&p| p >= n) {
        return Err(Error::IllegalArgument("IPIV"));
    }
    let nrhs = b.ncols();
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let swap = |b: &mut MatMut<'_, c64>, r1: usize, r2: usize| {
        for k in 0..nrhs {
            let t = b[(r1, k)];
            b[(r1, k)] = b[(r2, k)];
            b[(r2, k)] = t;
        }
    };
    let conj = trans == TransC::ConjTrans;
    let get = |i: usize, j: usize| if conj { h[(i, j)].conj() } else { h[(i, j)] };
    match trans {
        TransC::No => {
            for j in 0..n - 1 {
                if ipiv[j] != j {
                    swap(&mut b, ipiv[j], j);
                }
                let l = h[(j + 1, j)];
                for k in 0..nrhs {
                    let v = b[(j, k)];
                    b[(j + 1, k)] -= l * v;
                }
            }
            for k in 0..nrhs {
                for i in (0..n).rev() {
                    let mut s = b[(i, k)];
                    for j in i + 1..n {
                        s -= h[(i, j)] * b[(j, k)];
                    }
                    b[(i, k)] = s / h[(i, i)];
                }
            }
        }
        _ => {
            for k in 0..nrhs {
                for i in 0..n {
                    let mut s = b[(i, k)];
                    for j in 0..i {
                        s -= get(j, i) * b[(j, k)];
                    }
                    b[(i, k)] = s / get(i, i);
                }
            }
            for j in (0..n - 1).rev() {
                let l = get(j + 1, j);
                for k in 0..nrhs {
                    let v = b[(j + 1, k)];
                    b[(j, k)] -= l * v;
                }
                if ipiv[j] != j {
                    swap(&mut b, ipiv[j], j);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m::mb02::mb02sz;
    use faer::Mat;

    #[test]
    fn solves_all_modes() {
        let n = 4;
        let h0 = Mat::from_fn(n, n, |i, j| {
            if i > j + 1 { c64::new(0.0, 0.0) } else { c64::new(1.0 + (i * 3 + j) as f64 % 5.0, j as f64 - i as f64 * 0.7) }
        });
        let x = Mat::from_fn(n, 2, |i, j| c64::new(i as f64 + 1.0, j as f64 - 0.5));
        let mut f = h0.clone();
        let ipiv = mb02sz(f.as_mut()).unwrap();
        for t in [TransC::No, TransC::Trans, TransC::ConjTrans] {
            let op = match t {
                TransC::No => h0.clone(),
                TransC::Trans => h0.transpose().to_owned(),
                TransC::ConjTrans => h0.adjoint().to_owned(),
            };
            let mut b: Mat<c64> = &op * &x;
            mb02rz(t, f.as_ref(), &ipiv, b.as_mut()).unwrap();
            for i in 0..n {
                for j in 0..2 {
                    assert!((b[(i, j)] - x[(i, j)]).norm() < 1e-12, "{t:?}");
                }
            }
        }
    }
}
