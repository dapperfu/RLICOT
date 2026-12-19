//! NF01BE: FCN callback of MD03BD for the nonlinear (neural network) part
//! of a Wiener system, single output, without J'*e (SSS-NF01BE).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::Result;
use crate::n::nf01::nf01ba::{nf01b_common, Common};
use faer::{ColRef, MatMut, MatRef};

/// What [`nf01be`] produced for the requested IFLAG.
#[derive(Debug, Clone, PartialEq)]
pub enum Nf01beOut {
    /// IFLAG = 1: `e = y_hat(x) - y` written; DWORK(1) = 2*NN.
    Errors { dwork1: usize },
    /// IFLAG = 2: Jacobian written to `j`; NFEVL = 0.
    Jacobian { nfevl: usize },
    /// IFLAG = 3: LDJ and IPAR(1:5) as set by the Fortran routine.
    Sizes { ldj: usize, ipar: [usize; 5] },
    /// IFLAG = 0: Euclidean norm of the current error (Fortran prints it).
    Norm(f64),
}

/// Purpose: As NF01BA but for MD03BD: the Jacobian is formed without
/// `J'*e`, and IFLAG = 3 reports the QRFACT/LMPARM workspace sizes.
/// Constraints: IFLAG = 0 returns the norm instead of printing it.
/// Reference: Req: SSS-NF01BE, plans/20261218_173616_complete-slicot-port.md
pub fn nf01be(
    iflag: i32,
    nn: usize,
    z: MatRef<'_, f64>,
    y: ColRef<'_, f64>,
    x: &[f64],
    e: &mut [f64],
    j: MatMut<'_, f64>,
) -> Result<Nf01beOut> {
    nf01b_common(iflag, nn, z, y, x, e, j, false).map(|o| match o {
        Common::Errors(d) => Nf01beOut::Errors { dwork1: d },
        Common::Jac(_) => Nf01beOut::Jacobian { nfevl: 0 },
        Common::Norm(v) => Nf01beOut::Norm(v),
        Common::Sizes(n) => {
            let nsmp = z.nrows();
            Nf01beOut::Sizes { ldj: nsmp, ipar: [nsmp * n, 2 * nn, 0, 4 * n + 1, 4 * n] }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::n::nf01::nf01ba::{nf01ba, Nf01baOut};
    use faer::{col, mat, Mat};

    #[test]
    fn agrees_with_nf01ba() {
        let z = mat![[0.3, -0.7], [1.1, 0.2], [-0.4, 0.9]];
        let x = [0.5, -0.2, 0.8, 0.1, 1.5, -0.7, 0.05, -0.3, 0.2];
        let y = col![0.1, 0.2, 0.3];
        let (mut e1, mut e2) = (vec![0.0; 3], vec![0.0; 3]);
        let (mut j1, mut j2) = (Mat::<f64>::zeros(3, 9), Mat::<f64>::zeros(3, 9));
        nf01be(1, 2, z.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap();
        nf01ba(1, 2, z.as_ref(), y.as_ref(), &x, &mut e2, j2.as_mut()).unwrap();
        assert_eq!(e1, e2);
        assert_eq!(
            nf01be(2, 2, z.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap(),
            Nf01beOut::Jacobian { nfevl: 0 }
        );
        assert!(matches!(
            nf01ba(2, 2, z.as_ref(), y.as_ref(), &x, &mut e2, j2.as_mut()).unwrap(),
            Nf01baOut::Jacobian { .. }
        ));
        assert_eq!(j1, j2);
        assert_eq!(
            nf01be(3, 2, z.as_ref(), y.as_ref(), &x, &mut e1, j1.as_mut()).unwrap(),
            Nf01beOut::Sizes { ldj: 3, ipar: [27, 4, 0, 37, 36] }
        );
    }
}
