//! TB04CD: transfer matrix of a state-space system in pole-zero-gain form (SSS-TB04CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::tb04bd::siso_sweep;
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::dlange::{dlange, Norm};
use crate::t::tb01::{tb01id, BalanceJob};
use faer::{Mat, MatMut, MatRef};

/// Result of [`tb04cd`]. Element `(i, j)` is at index `j*p + i` of the count
/// vectors and at `(j*p + i)*npz ..` of the zero/pole vectors, as the Fortran.
#[derive(Debug, Clone, PartialEq)]
pub struct Tb04cd {
    /// Number of zeros of each element.
    pub nz: Vec<usize>,
    /// Number of poles of each element.
    pub np: Vec<usize>,
    pub zerosr: Vec<f64>,
    pub zerosi: Vec<f64>,
    pub polesr: Vec<f64>,
    pub polesi: Vec<f64>,
    /// `p x m` gains; null elements keep `D(i,j)` only when `n`, `p` or `m` is zero
    /// (otherwise they are zero, where the Fortran leaves GAINS unchanged).
    pub gains: Mat<f64>,
}

/// Purpose: Port of SLICOT TB04CD. Poles, zeros and gains of every element of the
/// transfer matrix of `(A, B, C, D)`.
/// Rationale: Same steps as TB04BD (shared `siso_sweep`) without forming polynomials.
/// Assumptions: `a` `n x n`, `b` `n x m`, `c` `p x n`, `d` `p x m` (`None` is JOBD = 'Z').
/// On exit `a`, `b`, `c` are as the Fortran leaves them (balanced; `b` columns transformed).
/// Constraints: `npz >= 1`; an element with more poles than `npz` is IllegalArgument("NPZ")
/// (the Fortran would write past the element).
/// Reference: Req: SSS-TB04CD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tb04cd(
    equil: Equil,
    npz: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: Option<MatRef<'_, f64>>,
    tol: f64,
) -> Result<Tb04cd> {
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if npz < 1 {
        return Err(Error::IllegalArgument("NPZ"));
    }
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if let Some(d) = d {
        if d.nrows() != p || d.ncols() != m {
            return Err(Error::IllegalArgument("D"));
        }
    }
    let len = p * m * npz;
    let mut out = Tb04cd {
        nz: vec![0; p * m],
        np: vec![0; p * m],
        zerosr: vec![0.0; len],
        zerosi: vec![0.0; len],
        polesr: vec![0.0; len],
        polesi: vec![0.0; len],
        gains: Mat::zeros(p, m),
    };
    if n.min(p).min(m) == 0 {
        if let Some(d) = d {
            out.gains.copy_from(d);
        }
        return Ok(out);
    }
    let anorm = dlange(Norm::Frobenius, a.as_ref());
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    siso_sweep(a.as_ref(), b.as_mut(), c.as_ref(), d, tol, anorm, |i, j, e| {
        let Some(e) = e else { return Ok(()) };
        if e.ip > npz {
            return Err(Error::IllegalArgument("NPZ"));
        }
        let k = (j * p + i) * npz;
        let iz = e.zr.len();
        out.polesr[k..k + e.ip].copy_from_slice(&e.pr);
        out.polesi[k..k + e.ip].copy_from_slice(&e.pi);
        out.zerosr[k..k + iz].copy_from_slice(&e.zr);
        out.zerosi[k..k + iz].copy_from_slice(&e.zi);
        out.gains[(i, j)] = e.gain;
        out.nz[j * p + i] = iz;
        out.np[j * p + i] = e.ip;
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_order_siso() {
        // G(s) = (s + 4) / ((s + 1)(s + 2)): zero -4, poles -1 and -2, gain 1.
        let mut a = faer::mat![[0.0, 1.0], [-2.0, -3.0]];
        let mut b = faer::mat![[0.0], [1.0]];
        let mut c = faer::mat![[4.0, 1.0]];
        let r = tb04cd(Equil::NoScale, 2, a.as_mut(), b.as_mut(), c.as_mut(), None, 0.0).unwrap();
        assert_eq!((r.nz[0], r.np[0]), (1, 2));
        assert!((r.zerosr[0] + 4.0).abs() < 1e-10);
        let mut pr = r.polesr.clone();
        pr.sort_by(f64::total_cmp);
        assert!((pr[0] + 2.0).abs() < 1e-10 && (pr[1] + 1.0).abs() < 1e-10);
        assert!((r.gains[(0, 0)] - 1.0).abs() < 1e-10);
    }
}
