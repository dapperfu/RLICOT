//! NF01BA: FCN callback of MD03AD for the nonlinear (neural network) part
//! of a Wiener system, single output (SSS-NF01BA).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::n::nf01::nf01ay::nf01ay;
use crate::n::nf01::nf01by::nf01by;
use faer::{Col, ColRef, MatMut, MatRef};

/// What [`nf01ba`] produced for the requested IFLAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Nf01baOut {
    /// IFLAG = 1: `e = y_hat(x) - y` written; DWORK(1) = 2*NN.
    Errors { dwork1: usize },
    /// IFLAG = 2: Jacobian written to `j`, `J'*e` returned; NFEVL = 0.
    Jacobian { jte: Option<Col<f64>>, nfevl: usize },
    /// IFLAG = 3: LDJ and IPAR(1:4) as set by the Fortran routine.
    Sizes { ldj: usize, ipar: [usize; 4] },
    /// IFLAG = 0: Euclidean norm of the current error (Fortran prints it).
    Norm(f64),
}

/// Purpose: Evaluate the error (IFLAG = 1), Jacobian and `J'*e` (IFLAG = 2),
/// sizes (IFLAG = 3) or error norm (IFLAG = 0) of the one-output neural
/// network model with `nn` neurons, weights `x` (length `n = nn*(nz+2)+1`),
/// inputs `z` (NSMP-by-NZ) and measured outputs `y` (NSMP).
/// Arguments not used by the IFLAG are not referenced.
/// Constraints: IFLAG = 0 returns the norm instead of printing it.
/// Reference: Req: SSS-NF01BA, plans/20261218_173616_complete-slicot-port.md
pub fn nf01ba(
    iflag: i32,
    nn: usize,
    z: MatRef<'_, f64>,
    y: ColRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    j: MatMut<'_, f64>,
) -> Result<Nf01baOut> {
    nf01b_common(iflag, nn, z, y, x, e, j, true).map(|o| match o {
        Common::Errors(d) => Nf01baOut::Errors { dwork1: d },
        Common::Jac(jte) => Nf01baOut::Jacobian { jte, nfevl: 0 },
        Common::Norm(v) => Nf01baOut::Norm(v),
        Common::Sizes(n) => {
            let nsmp = z.nrows();
            Nf01baOut::Sizes { ldj: nsmp, ipar: [nsmp * n, 2 * nn, 0, nsmp] }
        }
    })
}

pub(crate) enum Common {
    Errors(usize),
    Jac(Option<Col<f64>>),
    Sizes(usize),
    Norm(f64),
}

/// Purpose: Shared body of NF01BA and NF01BE, which differ only in whether
/// `J'*e` is formed and in the IFLAG = 3 sizes.
/// Reference: Req: SSS-NF01BA, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub(crate) fn nf01b_common(
    iflag: i32,
    nn: usize,
    z: MatRef<'_, f64>,
    y: ColRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    j: MatMut<'_, f64>,
    cjte: bool,
) -> Result<Common> {
    let nsmp = z.nrows();
    let n = nn * (z.ncols() + 2) + 1;
    match iflag {
        1 => {
            if y.nrows() < nsmp || e.len() < nsmp {
                return Err(Error::IllegalArgument("E"));
            }
            let ipar = [nn as i32];
            let mut ym = faer::Mat::<f64>::zeros(nsmp, 1);
            nf01ay(&ipar, x, z, ym.as_mut())?;
            for k in 0..nsmp {
                e[k] = ym[(k, 0)] - y[k];
            }
            Ok(Common::Errors(2 * nn))
        }
        2 => {
            if x.len() < n || e.len() < nsmp {
                return Err(Error::IllegalArgument("X"));
            }
            let wb = ColRef::from_slice(&x[..n]);
            let ec = ColRef::from_slice(&e[..nsmp]);
            let jte = nf01by(nn, wb, z, if cjte { Some(ec) } else { None }, j)?;
            Ok(Common::Jac(jte))
        }
        3 => Ok(Common::Sizes(n)),
        0 => Ok(Common::Norm(e[..nsmp.min(e.len())].iter().map(|v| v * v).sum::<f64>().sqrt())),
        _ => Ok(Common::Norm(0.0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    #[test]
    fn all_flags() {
        let z = mat![[0.3, -0.7], [1.1, 0.2], [-0.4, 0.9]];
        let x = [0.5, -0.2, 0.8, 0.1, 1.5, -0.7, 0.05, -0.3, 0.2];
        let y = col![0.1, 0.2, 0.3];
        let mut e = vec![0.0; 3];
        let mut j = Mat::<f64>::zeros(3, 9);
        let r = nf01ba(1, 2, z.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap();
        assert_eq!(r, Nf01baOut::Errors { dwork1: 4 });
        for k in 0..3 {
            let mut v = x[8];
            for i in 0..2 {
                v += x[4 + i] * (x[2 * i] * z[(k, 0)] + x[2 * i + 1] * z[(k, 1)] + x[6 + i]).tanh();
            }
            assert!((e[k] - (v - y[k])).abs() < 1e-14);
        }
        let Nf01baOut::Jacobian { jte: Some(jte), nfevl: 0 } =
            nf01ba(2, 2, z.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap()
        else {
            panic!()
        };
        for p in 0..9 {
            let w: f64 = (0..3).map(|k| j[(k, p)] * e[k]).sum();
            assert!((jte[p] - w).abs() < 1e-13);
        }
        assert_eq!(
            nf01ba(3, 2, z.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap(),
            Nf01baOut::Sizes { ldj: 3, ipar: [27, 4, 0, 3] }
        );
        let nrm = e.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert_eq!(nf01ba(0, 2, z.as_ref(), y.as_ref(), &x, &mut e, j.as_mut()).unwrap(), Nf01baOut::Norm(nrm));
    }
}
