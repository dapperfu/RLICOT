//! NF01BF: FCN callback of MD03BD for the whole Wiener system, without
//! J'*e (SSS-NF01BF).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::n::nf01::nf01bb::{nf01b_sizes, nf01b_wiener, Nf01bCommon};
use faer::{MatMut, MatRef};

/// What [`nf01bf`] produced for the requested IFLAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Nf01bfOut {
    /// IFLAG = 1: `e = y_hat(x) - y` written; DWORK(1) as the Fortran sets it.
    Errors { dwork1: usize },
    /// IFLAG = 2: compressed Jacobian written to `j`.
    Jacobian { nfevl: usize, dwork1: usize },
    /// IFLAG = 3: LDJ and IPAR(1:5) as set by the Fortran routine
    /// (IPAR(4:5): QRFACT/LMPARM workspace, COND = 'E' assumed).
    Sizes { ldj: usize, ipar: [usize; 5] },
    /// IFLAG = 0: Euclidean norm of the current error (Fortran prints it).
    Norm(f64),
}

/// Purpose: FCN of MD03BD for the Wiener system identification (IB03BD):
/// IFLAG = 1 errors, 2 compressed Jacobian, 3 storage sizes, 0 error norm.
/// `ipar` is the Fortran IPAR(1:7) (ST, L, -, BSN, M, N, NN), `lx` the
/// length of X used in the IFLAG = 3 sizes; `u` is NSMP-by-M, `y`
/// NSMP-by-L, NSMP = NFUN/L. The IFLAG = 3 output IPAR is returned.
/// Constraints: IFLAG = 0 returns the norm instead of printing it.
/// Reference: Req: SSS-NF01BF, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01bf(
    iflag: i32,
    nfun: usize,
    lx: usize,
    ipar: &[usize],
    u: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    j: MatMut<'_, f64>,
) -> Result<Nf01bfOut> {
    if iflag == 3 {
        if ipar.len() < 7 {
            return Err(Error::IllegalArgument("IPAR"));
        }
        let (st, l, bsn) = (ipar[0], ipar[1], ipar[3]);
        let nsmp = if l == 0 { nfun } else { nfun / l };
        let full = l <= 1 || bsn == 0;
        let (ldj, p) = nf01b_sizes(nfun, ipar);
        let mut i4 = 1;
        if full {
            i4 = 4 * lx + 1;
        } else if bsn > 0 {
            i4 = bsn + (3 * bsn + 1).max(st);
            if nsmp > bsn {
                i4 = i4.max(4 * st + 1);
                if nsmp < 2 * bsn {
                    i4 = i4.max((nsmp - bsn) * (l - 1));
                }
            }
        }
        // Fortran ST*(LX-ST) in signed arithmetic; LX >= ST for valid inputs.
        let i5 = if full { 4 * lx } else { st * lx.saturating_sub(st) + 2 * lx + 2 * bsn.max(st) };
        return Ok(Nf01bfOut::Sizes { ldj, ipar: [p[0], p[1], p[2], i4, i5] });
    }
    Ok(match nf01b_wiener(iflag, nfun, ipar, u, y, x, e, j, false)? {
        Nf01bCommon::Errors(d) => Nf01bfOut::Errors { dwork1: d },
        Nf01bCommon::Jac(nfevl, _, d) => Nf01bfOut::Jacobian { nfevl, dwork1: d },
        Nf01bCommon::Norm(v) => Nf01bfOut::Norm(v),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n::nf01::nf01bb::{nf01bb, Nf01bbOut};
    use faer::Mat;

    #[test]
    fn agrees_with_nf01bb() {
        // n = 1, m = 1, l = 2, nn = 1: bsn = 5, lths = 1*4 + 2 = 6, lx = 16.
        let ipar = [6usize, 2, 0, 5, 1, 1, 1];
        let u = Mat::from_fn(4, 1, |i, _| (i as f64 * 0.7).sin());
        let y = Mat::from_fn(4, 2, |i, k| 0.1 * i as f64 - 0.2 * k as f64);
        let x: Vec<f64> = (0..16).map(|i| ((i * 7 % 11) as f64 - 5.0) * 0.1).collect();
        let (mut e1, mut e2) = (vec![0.0; 8], vec![0.0; 8]);
        let (mut j1, mut j2) = (Mat::<f64>::zeros(8, 11), Mat::<f64>::zeros(8, 11));
        nf01bf(1, 8, 16, &ipar, u.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap();
        nf01bb(1, 8, &ipar, u.as_ref(), y.as_ref(), &x, &mut e2, j2.as_mut()).unwrap();
        assert_eq!(e1, e2);
        let o = nf01bf(2, 8, 16, &ipar, u.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap();
        assert!(matches!(o, Nf01bfOut::Jacobian { nfevl: 6, .. }));
        assert!(matches!(
            nf01bb(2, 8, &ipar, u.as_ref(), y.as_ref(), &x, &mut e2, j2.as_mut()).unwrap(),
            Nf01bbOut::Jacobian { .. }
        ));
        assert_eq!(j1, j2);
        // nsmp = 4 < bsn = 5: IPAR(4) = 5 + max(16, 6) = 21; IPAR(5) = 6*10 + 32 + 12.
        match nf01bf(3, 8, 16, &ipar, u.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap() {
            Nf01bfOut::Sizes { ldj, ipar } => {
                assert_eq!(ldj, 8);
                assert_eq!(ipar[0], 88);
                assert_eq!(ipar[3..], [21, 104]);
            }
            o => panic!("{o:?}"),
        }
    }
}
