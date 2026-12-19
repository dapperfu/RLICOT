//! MB04TY: triangularize the subpencils of a staircase pencil `s*E - A` (SSS-MB04TY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb04::{mb04tv, mb04tw};
use faer::MatMut;

/// MB04TY: reduce the `nblcks` diagonal subpencils `s*E(k,k+1) - A(k,k)` of a
/// pencil in column echelon form to upper triangular form with Givens rotations,
/// block by block from the last one, applying the row transformations to `q`
/// (m x m) and the column transformations to `z` (n x n) when given.
/// `inuk[k]`, `imuk[k]` are the row and column dimensions of block `k`.
/// Errors: `Computation(1)` if `imuk[k+1] > inuk[k]`, `Computation(2)` if
/// `inuk[k] > imuk[k]` (incorrect staircase structure).
/// Purpose: Final step of the generalized Schur (Kronecker) staircase reduction.
/// Reference: Req: SSS-MB04TY, plans/20261218_173616_complete-slicot-port.md
pub fn mb04ty(
    inuk: &[usize],
    imuk: &[usize],
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
) -> Result<()> {
    let (m, n) = (a.nrows(), a.ncols());
    if e.nrows() != m || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if inuk.len() != imuk.len() {
        return Err(Error::IllegalArgument("IMUK"));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let mut ismuk: usize = imuk.iter().sum();
    let mut isnuk1: usize = inuk.iter().sum();
    let mut mukp1 = 0;
    for k in (0..inuk.len()).rev() {
        let (muk, nuk) = (imuk[k], inuk[k]);
        isnuk1 -= nuk;
        let ifire = isnuk1;
        let ifice = ismuk;
        let ifica = ifice - muk;
        if mukp1 > nuk {
            return Err(Error::Computation { info: 1, reason: "IMUK(k+1) > INUK(k)" });
        }
        mb04tw(nuk, mukp1, ifire, ifice, ifica, a.as_mut(), e.as_mut(), q.as_mut().map(|x| x.as_mut()))?;
        if nuk > muk {
            return Err(Error::Computation { info: 2, reason: "INUK(k) > IMUK(k)" });
        }
        mb04tv(nuk, muk, ifire, ifica, a.as_mut(), e.as_mut(), z.as_mut().map(|x| x.as_mut()))?;
        ismuk -= muk;
        mukp1 = muk;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn triangularizes_and_preserves_pencil() {
        // Two blocks: (nu, mu) = (1, 2), (1, 1); m = 2, n = 3.
        let f = |i: usize, j: usize| ((i * 5 + j * 3) as f64 * 0.7).sin() + 1.5;
        let a0 = Mat::from_fn(2, 3, |i, j| if (i == 1 && j < 2) { 0.0 } else { f(i, j) });
        let e0 = Mat::from_fn(2, 3, |i, j| if j >= 2 && i == 0 { f(i, j + 4) } else { 0.0 });
        let (mut a, mut e) = (a0.clone(), e0.clone());
        let mut q = Mat::<f64>::identity(2, 2);
        let mut z = Mat::<f64>::identity(3, 3);
        mb04ty(&[1, 1], &[2, 1], a.as_mut(), e.as_mut(), Some(q.as_mut()), Some(z.as_mut())).unwrap();
        // A(0, 0) annihilated within block 1.
        assert!(a[(0, 0)].abs() < 1e-14);
        let ra: Mat<f64> = q.transpose() * &a0 * &z;
        let re: Mat<f64> = q.transpose() * &e0 * &z;
        assert!((&ra - &a).norm_max() < 1e-13);
        assert!((&re - &e).norm_max() < 1e-13);
    }

    #[test]
    fn structure_errors() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut e = Mat::<f64>::zeros(2, 2);
        assert!(matches!(mb04ty(&[2], &[1], a.as_mut(), e.as_mut(), None, None), Err(Error::Computation { info: 2, reason: "INUK(k) > IMUK(k)" })));
        assert!(matches!(mb04ty(&[1, 1], &[0, 2], a.as_mut(), e.as_mut(), None, None), Err(Error::Computation { info: 1, reason: "IMUK(k+1) > INUK(k)" })));
    }
}
