//! SB10WD: H2 optimal controller matrices from F and H (SSS-SB10WD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};

/// Controller `K = [AK BK; CK DK]` returned by [`sb10wd`].
#[derive(Debug, Clone)]
pub struct H2Controller {
    pub ak: Mat<f64>,
    pub bk: Mat<f64>,
    pub ck: Mat<f64>,
    pub dk: Mat<f64>,
}

/// SB10WD: form the H2 optimal controller
/// `AK = A + H*C2 + B2*F + H*D22*F`, `BK = -H*TY`, `CK = TU*F`, `DK = 0`.
///
/// `a` is `n x n`, `b` is `n x m`, `c` and `d` are `np x n` and `np x m`;
/// only `B2 = B(:, m-ncon..)`, `C2 = C(np-nmeas.., :)` and the trailing
/// `nmeas x ncon` block `D22` of `d` are used. `f` is `ncon x n`, `h` is
/// `n x nmeas`, `tu` is `ncon x ncon` and `ty` is `nmeas x nmeas` (from SB10UD).
/// When any of `n, m, np, m1, m2, np1, np2` is zero the Fortran routine
/// returns without setting the outputs; zero matrices are returned then.
#[allow(clippy::too_many_arguments)]
pub fn sb10wd(
    ncon: usize,
    nmeas: usize,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: MatRef<'_, f64>,
    f: MatRef<'_, f64>,
    h: MatRef<'_, f64>,
    tu: MatRef<'_, f64>,
    ty: MatRef<'_, f64>,
) -> Result<H2Controller> {
    let n = a.nrows();
    let m = b.ncols();
    let np = c.nrows();
    let (m2, np2) = (ncon, nmeas);
    if ncon > m || m2 > np.saturating_sub(np2) {
        return Err(Error::IllegalArgument("NCON"));
    }
    if nmeas > np || np2 > m - m2 {
        return Err(Error::IllegalArgument("NMEAS"));
    }
    let (m1, np1) = (m - m2, np - np2);
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != np || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if f.nrows() != m2 || f.ncols() != n {
        return Err(Error::IllegalArgument("F"));
    }
    if h.nrows() != n || h.ncols() != np2 {
        return Err(Error::IllegalArgument("H"));
    }
    if tu.nrows() != m2 || tu.ncols() != m2 {
        return Err(Error::IllegalArgument("TU"));
    }
    if ty.nrows() != np2 || ty.ncols() != np2 {
        return Err(Error::IllegalArgument("TY"));
    }
    let mut k = H2Controller {
        ak: Mat::zeros(n, n),
        bk: Mat::zeros(n, np2),
        ck: Mat::zeros(m2, n),
        dk: Mat::zeros(m2, np2),
    };
    if n == 0 || m == 0 || np == 0 || m1 == 0 || m2 == 0 || np1 == 0 || np2 == 0 {
        return Ok(k);
    }
    let b2 = b.subcols(m1, m2);
    let c2 = c.subrows(np1, np2);
    let d22 = d.submatrix(np1, m1, np2, m2);

    // AK = A + H*(C2 + D22*F) + B2*F.
    let mut c2f = c2.to_owned();
    matmul(c2f.as_mut(), Accum::Add, d22, f, 1.0, Par::Seq);
    k.ak.copy_from(a);
    matmul(k.ak.as_mut(), Accum::Add, h, c2f.as_ref(), 1.0, Par::Seq);
    matmul(k.ak.as_mut(), Accum::Add, b2, f, 1.0, Par::Seq);
    matmul(k.bk.as_mut(), Accum::Replace, h, ty, -1.0, Par::Seq);
    matmul(k.ck.as_mut(), Accum::Replace, tu, f, 1.0, Par::Seq);
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(r: usize, c: usize, s: f64) -> Mat<f64> {
        Mat::from_fn(r, c, |i, j| ((i * 7 + j * 3) as f64 * s).sin())
    }

    #[test]
    fn formulas() {
        let (n, mm, np, ncon, nmeas) = (3, 4, 4, 2, 2);
        let (a, b, c, d) = (m(n, n, 0.3), m(n, mm, 0.5), m(np, n, 0.7), m(np, mm, 1.1));
        let (f, h, tu, ty) = (m(ncon, n, 1.3), m(n, nmeas, 1.7), m(ncon, ncon, 1.9), m(nmeas, nmeas, 2.3));
        let k = sb10wd(ncon, nmeas, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_ref(), h.as_ref(), tu.as_ref(), ty.as_ref()).unwrap();
        let b2 = b.subcols(2, 2);
        let c2 = c.subrows(2, 2);
        let d22 = d.submatrix(2, 2, 2, 2);
        let ak = &a + &h * c2 + b2 * &f + &h * d22 * &f;
        let bk = -(&h * &ty);
        let ck = &tu * &f;
        assert!((&k.ak - &ak).norm_max() < 1e-13);
        assert!((&k.bk - &bk).norm_max() < 1e-13);
        assert!((&k.ck - &ck).norm_max() < 1e-13);
        assert_eq!(k.dk.norm_max(), 0.0);
    }

    #[test]
    fn illegal_ncon() {
        let a = Mat::<f64>::zeros(2, 2);
        let b = Mat::<f64>::zeros(2, 2);
        let c = Mat::<f64>::zeros(2, 2);
        let z = Mat::<f64>::zeros(0, 0);
        let r = sb10wd(3, 0, a.as_ref(), b.as_ref(), c.as_ref(), c.as_ref(), z.as_ref(), z.as_ref(), z.as_ref(), z.as_ref());
        assert!(matches!(r, Err(Error::IllegalArgument("NCON"))));
    }
}
