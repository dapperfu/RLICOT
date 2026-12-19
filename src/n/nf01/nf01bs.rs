//! NF01BS: block QR factorization with column pivoting of a structured
//! (Wiener system) Jacobian, Z*Q'*e, column norms and gradient norm (SSS-NF01BS).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgeqp3::dgeqp3;
use crate::la::dormqr::dormqr;
use crate::m::md03::md03bx;
use crate::types::{Side, Trans};
use faer::{ColMut, Mat, MatRef};

/// Results of [`nf01bs`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nf01bsOut {
    /// Compressed R (n-by-(BSN+ST)) when BN > 1 and BSN > 0: rows k*BSN.. hold
    /// `[R_k | L_k]`, the last ST rows hold `[0 | R_{l+1}]`. Otherwise the full
    /// n-by-n upper triangular R. Entries below each triangular block are zero.
    pub r: Mat<f64>,
    /// 0-based pivots: column i of `J * P` is column `ipvt[i]` of J.
    pub ipvt: Vec<usize>,
    /// Euclidean norms of the columns of the full Jacobian J.
    pub jnorms: Vec<f64>,
    /// Max-norm of the scaled gradient `J'e / fnorm` (each entry over its column norm).
    pub gnorm: f64,
}

/// Purpose: Compute `J * P = Q * R` for the block-structured Jacobian given in
/// compressed form `j` (NR-by-NC, see SLICOT NF01BS), with
/// `ipar = [ST, BN, BSM, BSN]`, overwrite `e` (length NR) by `Z * Q' * e`,
/// and return R, the pivots, the column norms of J and the gradient norm.
/// `fnorm` is the norm of e.
/// Reference: Req: SSS-NF01BS, plans/20261218_173616_complete-slicot-port.md
pub fn nf01bs(ipar: &[i32], fnorm: f64, j: MatRef<'_, f64>, mut e: ColMut<'_, f64>) -> Result<Nf01bsOut> {
    if ipar.len() < 4 {
        return Err(Error::IllegalArgument("LIPAR"));
    }
    if !(fnorm >= 0.0) {
        return Err(Error::IllegalArgument("FNORM"));
    }
    if ipar[..4].iter().any(|&v| v < 0) {
        return Err(Error::IllegalArgument("IPAR"));
    }
    let [st, bn, bsm, bsn] = [ipar[0], ipar[1], ipar[2], ipar[3]].map(|v| v as usize);
    let nths = bn * bsn;
    let n = nths + st;
    let m = if bn > 0 { bn * bsm } else { n };
    if m < n {
        return Err(Error::IllegalArgument("IPAR"));
    }
    let nc = if bn <= 1 { n } else { bsn + st };
    if n > 0 && (j.nrows() < m || j.ncols() < nc || e.nrows() < m) {
        return Err(Error::IllegalArgument("J"));
    }
    if n == 0 {
        return Ok(Nf01bsOut { r: Mat::zeros(0, 0), ipvt: vec![], jnorms: vec![], gnorm: 0.0 });
    }
    if bn <= 1 || bsn == 0 {
        // Full Jacobian: plain pivoted QR.
        let o = md03bx(fnorm, j.subrows(0, m).subcols(0, n), e.as_mut().subrows_mut(0, m))?;
        return Ok(Nf01bsOut { r: o.r, ipvt: o.ipvt, jnorms: o.jnorms, gnorm: o.gnorm });
    }
    let mmn = bsm - bsn;
    let mut r = Mat::<f64>::zeros(n, nc);
    let mut ipvt = vec![0usize; n];
    let mut jnorms = vec![0.0; n];
    // Stacked trailing rows of the last block column and of e (block row permutation Z).
    let mut b = Mat::<f64>::zeros(mmn * bn, st);
    let mut etop = vec![0.0; nths];
    let mut ebot = Mat::<f64>::zeros(mmn * bn, 1);
    for k in 0..bn {
        let r0 = k * bsm;
        let mut a = j.subrows(r0, bsm).subcols(0, bsn).to_owned();
        let (piv, tau) = dgeqp3(a.as_mut());
        let mut l = j.subrows(r0, bsm).subcols(bsn, st).to_owned();
        if st > 0 {
            dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, l.as_mut());
        }
        let mut ek = Mat::from_fn(bsm, 1, |i, _| e[r0 + i]);
        dormqr(Side::Left, Trans::Yes, a.as_ref(), &tau, ek.as_mut());
        for i in 0..bsn {
            ipvt[k * bsn + i] = k * bsn + piv[i];
            for p in 0..=i {
                r[(k * bsn + p, i)] = a[(p, i)];
            }
            jnorms[ipvt[k * bsn + i]] = a.as_ref().col(i).subrows(0, i + 1).norm_l2();
            etop[k * bsn + i] = ek[(i, 0)];
            for s in 0..st {
                r[(k * bsn + i, bsn + s)] = l[(i, s)];
            }
        }
        for i in 0..mmn {
            ebot[(k * mmn + i, 0)] = ek[(bsn + i, 0)];
            for s in 0..st {
                b[(k * mmn + i, s)] = l[(bsn + i, s)];
            }
        }
    }
    if st > 0 {
        // st > 0 implies mmn > 0 (m >= n).
        let (piv, tau) = dgeqp3(b.as_mut());
        dormqr(Side::Left, Trans::Yes, b.as_ref(), &tau, ebot.as_mut());
        let top = r.as_ref().subrows(0, nths).subcols(bsn, st).to_owned();
        for s in 0..st {
            ipvt[nths + s] = nths + piv[s];
            for i in 0..nths {
                r[(i, bsn + s)] = top[(i, piv[s])];
            }
            for p in 0..=s {
                r[(nths + p, bsn + s)] = b[(p, s)];
            }
            jnorms[ipvt[nths + s]] = r.as_ref().col(bsn + s).subrows(0, nths + s + 1).norm_l2();
        }
    }
    for i in 0..nths {
        e[i] = etop[i];
    }
    for i in 0..mmn * bn {
        e[nths + i] = ebot[(i, 0)];
    }
    let mut gnorm = 0.0;
    if fnorm != 0.0 {
        let mut upd = |c: usize, sum: f64| {
            let l = ipvt[c];
            if jnorms[l] != 0.0 {
                gnorm = f64::max(gnorm, (sum / fnorm / jnorms[l]).abs());
            }
        };
        for k in 0..bn {
            for i in 0..bsn {
                let sum: f64 = (0..=i).map(|p| r[(k * bsn + p, i)] * e[k * bsn + p]).sum();
                upd(k * bsn + i, sum);
            }
        }
        for s in 0..st {
            let sum: f64 = (0..=nths + s).map(|p| r[(p, bsn + s)] * e[p]).sum();
            upd(nths + s, sum);
        }
    }
    Ok(Nf01bsOut { r, ipvt, jnorms, gnorm })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Col;

    /// Expand the compressed R into the full n-by-n upper triangular matrix.
    fn full_r(rc: &Mat<f64>, bn: usize, bsn: usize, st: usize) -> Mat<f64> {
        let nths = bn * bsn;
        let n = nths + st;
        Mat::from_fn(n, n, |i, c| {
            if c < nths {
                let k = c / bsn;
                if i / bsn == k && i < nths { rc[(i, c % bsn)] } else { 0.0 }
            } else {
                rc[(i, bsn + c - nths)]
            }
        })
    }

    #[test]
    fn block_qr_matches_full_jacobian() {
        let (st, bn, bsm, bsn) = (2usize, 3usize, 4usize, 2usize);
        let (m, n) = (bn * bsm, bn * bsn + st);
        let jc = Mat::from_fn(m, bsn + st, |i, c| ((i * 7 + c * 3 + 1) % 11) as f64 - 4.5 + 0.1 * c as f64);
        // Full Jacobian.
        let jf = Mat::from_fn(m, n, |i, c| {
            if c < bn * bsn {
                if i / bsm == c / bsn { jc[(i, c % bsn)] } else { 0.0 }
            } else {
                jc[(i, bsn + c - bn * bsn)]
            }
        });
        let e0 = Col::from_fn(m, |i| (i as f64 * 0.37).sin());
        let fnorm = e0.norm_l2();
        let mut e = e0.clone();
        let o = nf01bs(&[st as i32, bn as i32, bsm as i32, bsn as i32], fnorm, jc.as_ref(), e.as_mut()).unwrap();
        let rf = full_r(&o.r, bn, bsn, st);
        let jp = Mat::from_fn(m, n, |i, c| jf[(i, o.ipvt[c])]);
        let d = rf.transpose() * &rf - jp.transpose() * &jp;
        assert!(d.norm_max() < 1e-12);
        let jte = jp.transpose() * &e0;
        let rte = rf.transpose() * e.as_ref().subrows(0, n);
        assert!((jte - rte).norm_max() < 1e-12);
        assert!((e.norm_l2() - fnorm).abs() < 1e-12);
        let mut g: f64 = 0.0;
        for c in 0..n {
            let nc = jf.col(c).norm_l2();
            assert!((o.jnorms[c] - nc).abs() < 1e-12);
            let s: f64 = (0..m).map(|i| jf[(i, c)] * e0[i]).sum();
            g = g.max((s / fnorm / nc).abs());
        }
        assert!((o.gnorm - g).abs() < 1e-12);
        // Diagonal of each block nonincreasing in magnitude.
        for k in 0..bn {
            assert!(o.r[(k * bsn, 0)].abs() >= o.r[(k * bsn + 1, 1)].abs());
        }
    }

    #[test]
    fn full_case_and_errors() {
        let j = faer::mat![[1.0, 4.0], [2.0, 0.0], [2.0, 3.0]];
        let mut e = faer::col![1.0, 2.0, 2.0];
        let o = nf01bs(&[2, 1, 3, 0], 3.0, j.as_ref(), e.as_mut()).unwrap();
        assert_eq!(o.ipvt, vec![1, 0]);
        assert!((o.gnorm - 1.0).abs() < 1e-14);
        assert!(nf01bs(&[2, 1, 3], 3.0, j.as_ref(), e.as_mut()).is_err());
        assert!(nf01bs(&[2, 1, 3, 0], -1.0, j.as_ref(), e.as_mut()).is_err());
        assert!(nf01bs(&[3, 1, 2, 0], 1.0, j.as_ref(), e.as_mut()).is_err());
        assert!(nf01bs(&[0, 0, 0, 0], 1.0, j.as_ref(), e.as_mut()).unwrap().r.nrows() == 0);
    }
}
