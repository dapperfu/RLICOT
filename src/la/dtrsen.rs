//! DTRSEN (JOB = 'N', COMPQ = 'V'): reorder a real Schur form.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dtrexc::dtrexc;
use faer::MatMut;

/// Purpose: move the selected eigenvalues of the real Schur form `t` to the
/// leading blocks, updating `q <- q Z`, as DGEES with SORT = 'S' needs.
/// Rationale: blocks are moved with DTREXC as in LAPACK DTRSEN; a complex pair
/// is selected if either `select` entry is true. Returns `(m, wr, wi)`.
/// Constraints: `Error::Computation { info: 1 }` if a swap fails.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrsen(select: &[bool], mut t: MatMut<'_, f64>, mut q: MatMut<'_, f64>) -> Result<(usize, Vec<f64>, Vec<f64>)> {
    let n = t.nrows();
    if select.len() < n {
        return Err(Error::IllegalArgument("SELECT"));
    }
    let pair = |t: &MatMut<'_, f64>, k: usize| k + 1 < n && t[(k + 1, k)] != 0.0;
    let mut ks = 0;
    let mut k = 0;
    while k < n {
        let p = pair(&t, k);
        if select[k] || (p && select[k + 1]) {
            if k != ks {
                let r = dtrexc(t.as_mut(), Some(q.as_mut()), k, ks);
                if r.failed {
                    return Err(Error::Computation { info: 1, reason: "reordering failed: blocks too close to swap" });
                }
            }
            ks += if p { 2 } else { 1 };
        }
        k += if p { 2 } else { 1 };
    }
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    let mut k = 0;
    while k < n {
        wr[k] = t[(k, k)];
        if pair(&t, k) {
            let w = t[(k, k + 1)].abs().sqrt() * t[(k + 1, k)].abs().sqrt();
            wr[k + 1] = t[(k + 1, k + 1)];
            wi[k] = w;
            wi[k + 1] = -w;
            k += 2;
        } else {
            k += 1;
        }
    }
    Ok((ks, wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn moves_selected_to_front() {
        let t0 = mat![[1.0, 2.0, 3.0, 1.0], [0.0, 5.0, 1.0, 2.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, -3.0, 1.0]];
        let mut t = t0.clone();
        let mut q = Mat::<f64>::identity(4, 4);
        let (m, wr, wi) = dtrsen(&[false, false, true, false], t.as_mut(), q.as_mut()).unwrap();
        assert_eq!(m, 2);
        assert!((wr[0] - 1.0).abs() < 1e-12 && (wi[0] - 12f64.sqrt()).abs() < 1e-12);
        assert!((wr[2] - 1.0).abs() < 1e-12 && (wr[3] - 5.0).abs() < 1e-12);
        assert!((&q * &t * q.transpose() - &t0).norm_l2() < 1e-12);
    }
}
