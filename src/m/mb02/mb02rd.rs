//! MB02RD: solve H X = B or H' X = B from the Hessenberg LU factorization of MB02SD (SSS-MB02RD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Side, Trans, Uplo};
use faer::{MatMut, MatRef};

/// Purpose: Overwrite `b` with the solution of `op(H) X = B`, where `h` holds
/// the factors of `H = P L U` from MB02SD (U upper, the multipliers of L on the
/// first subdiagonal).
/// Assumptions: `ipiv[j]` is the 0-based row interchanged with row j.
/// Reference: Req: SSS-MB02RD, plans/20261218_173616_complete-slicot-port.md
pub fn mb02rd(trans: Trans, h: MatRef<'_, f64>, ipiv: &[usize], mut b: MatMut<'_, f64>) -> Result<()> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err(Error::IllegalArgument("H"));
    }
    if ipiv.len() < n || ipiv.iter().take(n).any(|&p| p >= n) {
        return Err(Error::IllegalArgument("IPIV"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if n == 0 || b.ncols() == 0 {
        return Ok(());
    }
    let nrhs = b.ncols();
    let swap = |b: &mut MatMut<'_, f64>, j: usize| {
        let jp = ipiv[j];
        if jp != j {
            for c in 0..nrhs {
                let t = b[(jp, c)];
                b[(jp, c)] = b[(j, c)];
                b[(j, c)] = t;
            }
        }
    };
    if trans == Trans::No {
        for j in 0..n - 1 {
            swap(&mut b, j);
            let l = h[(j + 1, j)];
            for c in 0..nrhs {
                b[(j + 1, c)] -= l * b[(j, c)];
            }
        }
        dtrsm(Side::Left, Uplo::Upper, Trans::No, Diag::NonUnit, 1.0, h, b);
    } else {
        dtrsm(Side::Left, Uplo::Upper, Trans::Yes, Diag::NonUnit, 1.0, h, b.as_mut());
        for j in (0..n - 1).rev() {
            let l = h[(j + 1, j)];
            for c in 0..nrhs {
                b[(j, c)] -= l * b[(j + 1, c)];
            }
            swap(&mut b, j);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn solves_both_forms() {
        // H = [[1,2],[4,3]]; pivot row 1 first: P L U with L21 = 0.25, U = [[4,3],[0,1.25]].
        let f = mat![[4.0, 3.0], [0.25, 1.25]];
        let hm = mat![[1.0, 2.0], [4.0, 3.0]];
        let ipiv = [1, 1];
        let x = mat![[1.0, -1.0], [2.0, 3.0]];
        let mut b: Mat<f64> = &hm * &x;
        mb02rd(Trans::No, f.as_ref(), &ipiv, b.as_mut()).unwrap();
        assert!((&b - &x).norm_max() < 1e-14);
        let mut b: Mat<f64> = hm.transpose() * &x;
        mb02rd(Trans::Yes, f.as_ref(), &ipiv, b.as_mut()).unwrap();
        assert!((&b - &x).norm_max() < 1e-14);
    }
}
