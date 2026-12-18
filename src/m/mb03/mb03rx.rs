//! MB03RX: move a diagonal block of a real Schur form from position KU to
//! position KL, updating the eigenvalues (SSS-MB03RX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrexc::dtrexc;
use faer::MatMut;

/// Purpose: block reordering step of MB03RD; when two blocks are too close to
/// swap, the block above is moved instead, as in the Fortran.
/// Reference: Req: SSS-MB03RX, plans/20261218_173616_complete-slicot-port.md
///
/// `kl <= ku < n` are 0-based. `x`, when given (JOBV = 'V'), is
/// post-multiplied by the transformations; `None` means it is not referenced.
/// `wr`, `wi` (length N) hold the eigenvalues of A on entry and are updated.
/// Returns the new `ku` (incremented when a moved 2-by-2 block split).
pub fn mb03rx(
    kl: usize,
    ku: usize,
    mut a: MatMut<'_, f64>,
    mut x: Option<MatMut<'_, f64>>,
    wr: &mut [f64],
    wi: &mut [f64],
) -> Result<usize> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if ku >= n || kl > ku {
        return Err(Error::IllegalArgument("KU"));
    }
    if let Some(x) = x.as_ref() {
        if x.ncols() != n {
            return Err(Error::IllegalArgument("X"));
        }
    }
    if wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("WR"));
    }
    let mut ku = ku;
    if ku > kl {
        let mut ifst = ku;
        loop {
            let r = dtrexc(a.as_mut(), x.as_mut().map(|m| m.as_mut()), ifst, kl);
            if !r.failed || r.ilst <= kl {
                break;
            }
            let ilst = r.ilst;
            ifst = ilst - 1;
            if ifst > 0 && a[(ifst, ifst - 1)] != 0.0 {
                ifst = ilst - 2;
            }
        }
        if wi[ku] != 0.0 && ku + 1 < n && a[(ku + 1, ku)] == 0.0 {
            ku += 1;
        }
        let mut l = kl;
        loop {
            if l < ku || (l == ku && l + 1 < n) {
                if a[(l + 1, l)] != 0.0 {
                    wr[l] = a[(l, l)];
                    wr[l + 1] = wr[l];
                    wi[l] = a[(l, l + 1)].abs().sqrt() * a[(l + 1, l)].abs().sqrt();
                    wi[l + 1] = -wi[l];
                    l += 2;
                } else {
                    wr[l] = a[(l, l)];
                    wi[l] = 0.0;
                    l += 1;
                }
            } else {
                if l + 1 == n {
                    wr[l] = a[(l, l)];
                    wi[l] = 0.0;
                }
                break;
            }
        }
    }
    Ok(ku)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn moves_block_up() {
        let a0 = mat![
            [4.0, 1.0, 2.0, 3.0],
            [0.0, 2.0, 1.0, 1.0],
            [0.0, -1.0, 2.0, 5.0],
            [0.0, 0.0, 0.0, -1.0],
        ];
        let mut a = a0.clone();
        let mut x = Mat::<f64>::identity(4, 4);
        let mut wr = vec![4.0, 2.0, 2.0, -1.0];
        let mut wi = vec![0.0, 1.0, -1.0, 0.0];
        let ku = mb03rx(0, 3, a.as_mut(), Some(x.as_mut()), &mut wr, &mut wi).unwrap();
        assert_eq!(ku, 3);
        assert!((wr[0] + 1.0).abs() < 1e-12 && (wr[1] - 4.0).abs() < 1e-12);
        assert!((wr[2] - 2.0).abs() < 1e-12 && (wi[2] - 1.0).abs() < 1e-12 && wi[3] == -wi[2]);
        let b: Mat<f64> = &x * &a * x.transpose();
        for i in 0..4 {
            for j in 0..4 {
                assert!((b[(i, j)] - a0[(i, j)]).abs() < 1e-12);
            }
        }
        assert!(mb03rx(2, 1, a.as_mut(), None, &mut wr, &mut wi).is_err());
    }
}
