//! NF01BB: FCN callback of MD03AD for the whole Wiener system, with J'*e
//! (SSS-NF01BB).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::n::nf01::nf01ad::nf01ad;
use crate::n::nf01::nf01bd::nf01bd;
use faer::{MatMut, MatRef};

/// What [`nf01bb`] produced for the requested IFLAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Nf01bbOut {
    /// IFLAG = 1: `e = y_hat(x) - y` written; DWORK(1) as the Fortran sets it.
    Errors { dwork1: usize },
    /// IFLAG = 2: compressed Jacobian written to `j`, `J'*e` returned.
    Jacobian { nfevl: usize, jte: Vec<f64>, dwork1: usize },
    /// IFLAG = 3: LDJ and IPAR(1:5) as set by the Fortran routine.
    Sizes { ldj: usize, ipar: [usize; 5] },
    /// IFLAG = 0: Euclidean norm of the current error (Fortran prints it).
    Norm(f64),
}

/// Shared IFLAG = 0, 1, 2 handling of NF01BB and NF01BF.
/// `ipar` is the Fortran IPAR(1:7): ST, L, -, BSN, M, N, NN.
pub(crate) enum Nf01bCommon {
    Errors(usize),
    Jac(usize, Vec<f64>, usize),
    Norm(f64),
}

/// Purpose: The FCN work of NF01BB/NF01BF for IFLAG = 0, 1, 2.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub(crate) fn nf01b_wiener(
    iflag: i32,
    nfun: usize,
    ipar: &[usize],
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    mut j: MatMut<'_, f64>,
    cjte: bool,
) -> Result<Nf01bCommon> {
    if ipar.len() < 7 {
        return Err(Error::IllegalArgument("IPAR"));
    }
    let (l, m, n, nn) = (ipar[1], ipar[4], ipar[5], ipar[6]);
    let nsmp = if l == 0 { nfun } else { nfun / l };
    if e.len() < nfun {
        return Err(Error::IllegalArgument("E"));
    }
    let work = |k: usize| {
        k * nfun + (2 * nn).max((n + l) * (n + m) + 2 * n + (n * (n + l)).max(n + m + l))
    };
    match iflag {
        1 => {
            if u.nrows() < nsmp || u.ncols() != m || y.nrows() < nsmp || y.ncols() < l {
                return Err(Error::IllegalArgument("U"));
            }
            let yh = nf01ad(l, n, nn, x, u.subrows(0, nsmp))?;
            for i in 0..l {
                for k in 0..nsmp {
                    e[i * nsmp + k] = yh[(k, i)] - y[(k, i)];
                }
            }
            Ok(Nf01bCommon::Errors(work(1)))
        }
        2 => {
            if u.nrows() < nsmp || u.ncols() != m {
                return Err(Error::IllegalArgument("U"));
            }
            let r = nf01bd(n, nn, l, x, u.subrows(0, nsmp), if cjte { Some(&e[..nfun]) } else { None })?;
            let (jr, jc) = (r.j.nrows(), r.j.ncols());
            if j.nrows() < jr || j.ncols() < jc {
                return Err(Error::IllegalArgument("J"));
            }
            j.as_mut().submatrix_mut(0, 0, jr, jc).copy_from(&r.j);
            Ok(Nf01bCommon::Jac(n * (m + l + 1) + l * m, r.jte.unwrap_or_default(), work(2)))
        }
        0 => Ok(Nf01bCommon::Norm(e[..nfun].iter().map(|v| v * v).sum::<f64>().sqrt())),
        _ => Err(Error::IllegalArgument("IFLAG")),
    }
}

/// IPAR(1:3) and LDJ of the IFLAG = 3 call, shared by NF01BB and NF01BF.
pub(crate) fn nf01b_sizes(nfun: usize, ipar: &[usize]) -> (usize, [usize; 3]) {
    let (st, l, bsn, m, n, nn) = (ipar[0], ipar[1], ipar[3], ipar[4], ipar[5], ipar[6]);
    let ldj = nfun;
    let jwork = if m > 0 { (n * (n + l)).max(n + m + l) } else { (n * (n + l)).max(l) };
    let i2 = ldj + ((n + l) * (n + m) + 2 * n + jwork).max(2 * nn);
    (ldj, [nfun * (bsn + st), i2, ldj + i2])
}

/// Purpose: FCN of MD03AD for the Wiener system identification (IB03AD,
/// Cholesky/CG path): IFLAG = 1 errors, 2 compressed Jacobian and `J'*e`,
/// 3 storage sizes, 0 error norm. `ipar` is the Fortran IPAR(1:7)
/// (ST, L, -, BSN, M, N, NN); `u` is NSMP-by-M, `y` NSMP-by-L, and
/// NSMP = NFUN/L. The IFLAG = 3 output IPAR is returned, not written back.
/// Constraints: IFLAG = 0 returns the norm instead of printing it.
/// Reference: Req: SSS-NF01BB, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01bb(
    iflag: i32,
    nfun: usize,
    ipar: &[usize],
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    j: MatMut<'_, f64>,
) -> Result<Nf01bbOut> {
    if iflag == 3 {
        if ipar.len() < 7 {
            return Err(Error::IllegalArgument("IPAR"));
        }
        let (ldj, p) = nf01b_sizes(nfun, ipar);
        return Ok(Nf01bbOut::Sizes { ldj, ipar: [p[0], p[1], p[2], 0, nfun] });
    }
    Ok(match nf01b_wiener(iflag, nfun, ipar, u, y, x, e, j, true)? {
        Nf01bCommon::Errors(d) => Nf01bbOut::Errors { dwork1: d },
        Nf01bCommon::Jac(nfevl, jte, d) => Nf01bbOut::Jacobian { nfevl, jte, dwork1: d },
        Nf01bCommon::Norm(v) => Nf01bbOut::Norm(v),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn errors_and_jacobian() {
        // n = 1, m = 1, l = 1, nn = 1: bsn = 4, lths = 1*3 + 1 = 4.
        let ipar = [1usize, 1, 0, 4, 1, 1, 1];
        let u = Mat::from_fn(4, 1, |i, _| (i as f64 * 0.7).sin());
        let y = Mat::from_fn(4, 1, |i, _| 0.1 * i as f64);
        let x = [0.3, -0.5, 0.8, 0.1, 0.4, 0.2, 0.6, -0.1];
        let mut e = vec![0.0; 4];
        let mut j = Mat::<f64>::zeros(4, 8);
        let r = nf01bb(1, 4, &ipar, u.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap();
        assert!(matches!(r, Nf01bbOut::Errors { .. }));
        let yh = nf01ad(1, 1, 1, &x, u.as_ref()).unwrap();
        for k in 0..4 {
            assert_eq!(e[k], yh[(k, 0)] - y[(k, 0)]);
        }
        match nf01bb(2, 4, &ipar, u.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap() {
            Nf01bbOut::Jacobian { nfevl, jte, .. } => {
                assert_eq!(nfevl, 4);
                assert_eq!(jte.len(), 8);
                let s: f64 = (0..4).map(|k| j[(k, 0)] * e[k]).sum();
                assert!((s - jte[0]).abs() < 1e-14);
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(
            nf01bb(3, 4, &ipar, u.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap(),
            Nf01bbOut::Sizes { ldj: 4, ipar: [20, 13, 17, 0, 4] }
        );
    }
}
