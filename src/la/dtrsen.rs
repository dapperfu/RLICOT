//! DTRSEN (JOB = 'N'): reorder a real Schur form so selected eigenvalues lead,
//! ported from reference LAPACK. Also used for DGEES with SORT = 'S'.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrexc::dtrexc;
use faer::MatMut;

/// DTRSEN with JOB = 'N': move the blocks of the real Schur form `t` whose
/// `select[k]` is true (for a 2x2 block, either flag selects it) to the
/// leading positions, updating `q <- q Z` if given. On exit `wr`/`wi`
/// hold the eigenvalues of the reordered `t`. Returns the dimension `m`
/// of the selected invariant subspace.
///
/// Errors: `Computation { info: 1 }` if two blocks were too close to swap;
/// `t` and `q` then hold a partially reordered form.
/// Purpose: DGEES with SORT = 'S' (SB02MD) needs LAPACK's reordering of the Schur form.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrsen(
    mut t: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    select: &[bool],
    wr: &mut [f64],
    wi: &mut [f64],
) -> Result<usize> {
    let n = t.nrows();
    if t.ncols() != n || select.len() < n || wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("T"));
    }
    let mut ks = 0usize;
    let mut pair = false;
    let mut failed = false;
    for k in 0..n {
        if pair {
            pair = false;
            continue;
        }
        let mut swap = select[k];
        if k + 1 < n && t[(k + 1, k)] != 0.0 {
            pair = true;
            swap = swap || select[k + 1];
        }
        if swap {
            if k != ks {
                let r = dtrexc(t.as_mut(), q.as_mut().map(|q| q.as_mut()), k, ks);
                if r.failed {
                    failed = true;
                    break;
                }
            }
            ks += if pair { 2 } else { 1 };
        }
    }
    // Eigenvalues of the reordered form, as LAPACK DTRSEN stores them.
    let mut k = 0;
    while k < n {
        wr[k] = t[(k, k)];
        wi[k] = 0.0;
        if k + 1 < n && t[(k + 1, k)] != 0.0 {
            let w = t[(k, k + 1)].abs().sqrt() * t[(k + 1, k)].abs().sqrt();
            wr[k + 1] = t[(k + 1, k + 1)];
            wi[k] = w;
            wi[k + 1] = -w;
            k += 2;
        } else {
            k += 1;
        }
    }
    if failed {
        return Err(Error::Computation { info: 1, reason: "reordering failed: blocks too close to swap" });
    }
    Ok(ks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn moves_selected_to_front() {
        let t0 = mat![[1.0, 2.0, 3.0], [0.0, -1.0, 4.0], [0.0, 0.0, -2.0]];
        let mut t = t0.clone();
        let mut q = Mat::<f64>::identity(3, 3);
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        let m = dtrsen(t.as_mut(), Some(q.as_mut()), &[false, true, true], &mut wr, &mut wi).unwrap();
        assert_eq!(m, 2);
        assert!(wr[0] < 0.0 && wr[1] < 0.0 && wr[2] == 1.0);
        // Q' T0 Q = T.
        let r = q.transpose() * &t0 * &q - &t;
        assert!(r.norm_max() < 1e-13);
        for j in 0..3 {
            for i in j + 1..3 {
                assert!(t[(i, j)].abs() < 1e-14);
            }
        }
    }

    #[test]
    fn complex_pair() {
        let t0 = mat![[2.0, 1.0, 0.5], [0.0, -1.0, 3.0], [0.0, -2.0, -1.0]];
        let mut t = t0.clone();
        let mut q = Mat::<f64>::identity(3, 3);
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        let m = dtrsen(t.as_mut(), Some(q.as_mut()), &[false, true, true], &mut wr, &mut wi).unwrap();
        assert_eq!(m, 2);
        assert!((wr[0] + 1.0).abs() < 1e-12 && (wi[0] - 6f64.sqrt()).abs() < 1e-12);
        assert!((wr[2] - 2.0).abs() < 1e-12);
        assert!((q.transpose() * &t0 * &q - &t).norm_max() < 1e-13);
    }

    #[test]
    fn moves_selected_pair_to_front() {
        let t0 = faer::mat![[1.0, 2.0, 3.0, 1.0], [0.0, 5.0, 1.0, 2.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, -3.0, 1.0]];
        let mut t = t0.clone();
        let mut q = faer::Mat::<f64>::identity(4, 4);
        let (mut wr, mut wi) = (vec![0.0; 4], vec![0.0; 4]);
        let m = dtrsen(t.as_mut(), Some(q.as_mut()), &[false, false, true, false], &mut wr, &mut wi).unwrap();
        assert_eq!(m, 2);
        assert!((wr[0] - 1.0).abs() < 1e-12 && (wi[0] - 12f64.sqrt()).abs() < 1e-12);
        assert!((wr[2] - 1.0).abs() < 1e-12 && (wr[3] - 5.0).abs() < 1e-12);
        assert!((&q * &t * q.transpose() - &t0).norm_l2() < 1e-12);
    }
}
