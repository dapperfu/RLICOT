//! AB13DX: maximum singular value of a (descriptor) transfer matrix at a given frequency (SSS-AB13DX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlange::{dlange, Norm};
use crate::m::mb02::{mb02rd, mb02rz, mb02sd, mb02sz, TransC};
use crate::types::{Dico, Trans};
use faer::{c64, Mat, MatRef};

/// Descriptor matrix kind (Fortran JOBE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13dxJobe {
    /// 'G': `e` is a general upper triangular matrix.
    General,
    /// 'I': E is the identity; `e` is not referenced.
    Identity,
}

/// Feedthrough kind (Fortran JOBD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab13dxJobd {
    /// 'D': `d` is present.
    D,
    /// 'Z': D is zero; `d` is not referenced.
    Zero,
}

fn svd_fail(n: usize) -> Error {
    Error::Computation { info: n as i32 + 1, reason: "the SVD algorithm did not converge" }
}

fn sorted(mut s: Vec<f64>) -> Vec<f64> {
    s.sort_by(|x, y| y.partial_cmp(x).unwrap());
    s
}

/// Purpose: singular values of `G(lambda) = C (lambda E - A)^{-1} B + D`,
/// `lambda = j*omega` (continuous) or `exp(j*omega)` (discrete).
/// Rationale: Hessenberg LU (MB02SD/MB02SZ) as in the Fortran; faer SVD replaces DGESVD/ZGESVD.
/// Assumptions: `a` is `n x n` upper Hessenberg (below the subdiagonal not
/// referenced); `e` is `n x n` upper triangular when `jobe = General`;
/// `b` is `n x m`, `c` is `p x n`, `d` is `p x m` when `jobd = D`.
/// Inputs are not modified. Returns the min(p,m) singular values in decreasing
/// order (the first is the Fortran function value); when N = 0 or B = 0 or
/// C = 0 and `jobd = Zero`, only the single value 0 is returned.
/// INFO = i: `U(i,i)` of the LU of `lambda E - A` is exactly zero; INFO = N+1: SVD failure.
/// Reference: Req: SSS-AB13DX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab13dx(
    dico: Dico,
    jobe: Ab13dxJobe,
    jobd: Ab13dxJobd,
    omega: f64,
    a: MatRef<'_, f64>,
    e: Option<MatRef<'_, f64>>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
    d: Option<MatRef<'_, f64>>,
) -> Result<Vec<f64>> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    let fulle = jobe == Ab13dxJobe::General;
    let withd = jobd == Ab13dxJobd::D;
    let discr = dico == Dico::Discrete;
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if fulle && e.map_or(true, |e| e.nrows() != n || e.ncols() != n) {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if withd && d.map_or(true, |d| d.nrows() != p || d.ncols() != m) {
        return Err(Error::IllegalArgument("D"));
    }
    let minpm = p.min(m);
    if minpm == 0 {
        return Ok(vec![0.0]);
    }
    let bnorm = dlange(Norm::One, b);
    let cnorm = dlange(Norm::One, c);
    let nodyn = n == 0 || bnorm.min(cnorm) == 0.0;
    let specl = !nodyn && omega == 0.0 && !discr;

    if nodyn {
        if withd {
            let s = d.unwrap().singular_values().map_err(|_| svd_fail(n))?;
            return Ok(sorted(s));
        }
        return Ok(vec![0.0]);
    }

    if specl {
        // G(0) = D - C A^{-1} B.
        let mut h = a.to_owned();
        let ipiv = mb02sd(h.as_mut())?;
        let mut x = b.to_owned();
        mb02rd(Trans::No, h.as_ref(), &ipiv, x.as_mut())?;
        let mut g: Mat<f64> = if withd { d.unwrap().to_owned() } else { Mat::zeros(p, m) };
        g -= c * &x;
        let s = g.singular_values().map_err(|_| svd_fail(n))?;
        return Ok(sorted(s));
    }

    let (lr, li) = if discr { (omega.cos(), omega.sin()) } else { (0.0, omega) };
    let mut h = Mat::<c64>::from_fn(n, n, |i, j| {
        if i > j + 1 {
            return c64::new(0.0, 0.0);
        }
        let ev = if i > j {
            0.0
        } else if fulle {
            e.unwrap()[(i, j)]
        } else if i == j {
            1.0
        } else {
            0.0
        };
        c64::new(lr * ev - a[(i, j)], li * ev)
    });
    let ipiv = mb02sz(h.as_mut())?;
    let mut x = Mat::<c64>::from_fn(n, m, |i, j| c64::new(b[(i, j)], 0.0));
    mb02rz(TransC::No, h.as_ref(), &ipiv, x.as_mut())?;
    let cc = Mat::<c64>::from_fn(p, n, |i, j| c64::new(c[(i, j)], 0.0));
    let mut g = Mat::<c64>::from_fn(p, m, |i, j| c64::new(if withd { d.unwrap()[(i, j)] } else { 0.0 }, 0.0));
    g += &cc * &x;
    let s = g.singular_values().map_err(|_| svd_fail(n))?;
    Ok(sorted(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalar_continuous() {
        // G(s) = 1/(s+1) + 0.5 at s = j: |1/(1+j) + 0.5| = |0.5 - 0.5j + 0.5| = sqrt(1.25).
        let a = mat![[-1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let d = mat![[0.5]];
        let s = ab13dx(Dico::Continuous, Ab13dxJobe::Identity, Ab13dxJobd::D, 1.0, a.as_ref(), None, b.as_ref(), c.as_ref(), Some(d.as_ref())).unwrap();
        assert!((s[0] - 1.25f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn special_zero_frequency_and_descriptor() {
        // omega = 0, continuous: G = D - C A^{-1} B.
        let a = mat![[-2.0, 1.0], [1.0, -3.0]];
        let b = mat![[1.0], [0.0]];
        let c = mat![[1.0, 0.0]];
        let s = ab13dx(Dico::Continuous, Ab13dxJobe::Identity, Ab13dxJobd::Zero, 0.0, a.as_ref(), None, b.as_ref(), c.as_ref(), None).unwrap();
        // inv(A)(0,0) = -3/5, so G = 3/5.
        assert!((s[0] - 0.6).abs() < 1e-14);
        // Descriptor E = 2I, discrete, omega = 0: G = C (2I - A)^{-1} B.
        let e = mat![[2.0, 0.0], [0.0, 2.0]];
        let s = ab13dx(Dico::Discrete, Ab13dxJobe::General, Ab13dxJobd::Zero, 0.0, a.as_ref(), Some(e.as_ref()), b.as_ref(), c.as_ref(), None).unwrap();
        // 2I - A = [4 -1; -1 5], inverse (0,0) = 5/19.
        assert!((s[0] - 5.0 / 19.0).abs() < 1e-14);
    }

    #[test]
    fn singular_and_no_dynamics() {
        let a = mat![[0.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let r = ab13dx(Dico::Continuous, Ab13dxJobe::Identity, Ab13dxJobd::Zero, 0.0, a.as_ref(), None, b.as_ref(), c.as_ref(), None);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        let z = mat![[0.0]];
        let d = mat![[3.0, 4.0]];
        let b2 = mat![[0.0, 0.0]];
        let s = ab13dx(Dico::Continuous, Ab13dxJobe::Identity, Ab13dxJobd::D, 1.0, z.as_ref(), None, b2.as_ref(), c.as_ref(), Some(d.as_ref())).unwrap();
        assert!((s[0] - 5.0).abs() < 1e-14);
    }
}
