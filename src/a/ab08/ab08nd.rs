//! AB08ND: invariant zeros and Kronecker structure of a state-space system (SSS-AB08ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab08::ab08nx;
use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::t::tb01::{tb01id, BalanceJob};
use crate::types::{Part, Side};
use faer::{Col, Mat, MatRef};

/// Results of [`ab08nd`].
#[derive(Debug, Clone)]
pub struct Ab08nd {
    /// Number of finite invariant zeros.
    pub nu: usize,
    /// Normal rank of the transfer function matrix.
    pub rank: usize,
    /// Maximal multiplicity of infinite zeros.
    pub dinfz: usize,
    /// `infz[i]` = number of infinite elementary divisors of degree `i+1` (length `n`).
    pub infz: Vec<usize>,
    /// Right Kronecker (column) indices.
    pub kronr: Vec<usize>,
    /// Left Kronecker (row) indices.
    pub kronl: Vec<usize>,
    /// `nu x nu` matrix AF of the pencil `lambda*BF - AF` whose generalized
    /// eigenvalues are the finite invariant zeros.
    pub af: Mat<f64>,
    /// `nu x nu` matrix BF of that pencil.
    pub bf: Mat<f64>,
}

/// AB08ND: compute the regular pencil `lambda*BF - AF` whose generalized
/// eigenvalues are the finite invariant zeros of `(A, B, C, D)`, plus the
/// infinite zero and Kronecker structure. `a` is `n x n`, `b` `n x m`,
/// `c` `p x n`, `d` `p x m` (inputs are not modified). `equil` scales the
/// compound matrix with TB01ID first; `tol` is the rank tolerance (values
/// below `sqrt((n+p)(n+m))*eps` are replaced by that threshold).
/// Purpose: System zero computation of SLICOT chapter AB.
/// Rationale: Faithful port; the reduced pencil depends on the exact AB08NX
/// reflector sequence.
/// Reference: Req: SSS-AB08ND, plans/20261218_173616_complete-slicot-port.md
pub fn ab08nd(equil: bool, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>, d: MatRef<'_, f64>, tol: f64) -> Result<Ab08nd> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    let mut out = Ab08nd {
        nu: 0,
        rank: 0,
        dinfz: 0,
        infz: vec![0; n],
        kronr: Vec::new(),
        kronl: Vec::new(),
        af: Mat::zeros(0, 0),
        bf: Mat::zeros(0, 0),
    };
    if n == 0 && m.min(p) == 0 {
        return Ok(out);
    }
    let (mut mm, mut nn, mut pp) = (m, n, p);
    let mut kronr = vec![0usize; n + 1];
    let mut kronl = vec![0usize; n + 1];
    let mut bf = Mat::<f64>::zeros(n + p, n + m);
    bf.as_mut().submatrix_mut(0, 0, n, m).copy_from(b);
    bf.as_mut().submatrix_mut(n, 0, p, m).copy_from(d);
    bf.as_mut().submatrix_mut(0, m, n, n).copy_from(a);
    bf.as_mut().submatrix_mut(n, m, p, n).copy_from(c);
    if equil && n > 0 && p > 0 {
        let (top, bot) = bf.as_mut().split_at_row_mut(n);
        let (tb, ta) = top.split_at_col_mut(m);
        let (_, bc) = bot.split_at_col_mut(m);
        tb01id(BalanceJob::All, 0.0, ta, tb, bc)?;
    }
    let thresh = (((n + p) * (n + m)) as f64).sqrt() * f64::EPSILON;
    let toler = if tol < thresh { thresh } else { tol };
    let svlmax = bf.norm_l2();

    let mut ro = pp;
    let mut sigma = 0;
    let mut ninfz = 0;
    let r = ab08nx(nn, mm, pp, &mut ro, &mut sigma, svlmax, bf.as_mut(), &mut ninfz, &mut out.infz, &mut kronl, toler)?;
    let (mut mu, mut nu) = (r.mu, r.nu);
    let nkrol = r.nkrol;
    let mut nkror = 0;
    let rank = mu;
    let mut af = Mat::<f64>::zeros(n + m.max(p), n + m.min(p));

    let numu = nu + mu;
    if numu != 0 {
        let mnu = mm + nu;
        // Pertranspose: AF(k, numu-1-i) = BF(i, mnu-1-k).
        for i in 0..numu {
            for k in 0..mnu {
                af[(k, numu - 1 - i)] = bf[(i, mnu - 1 - k)];
            }
        }
        if mu != mm {
            pp = mm;
            nn = nu;
            mm = mu;
            ro = pp.saturating_sub(mm);
            sigma = mm;
            let r2 = ab08nx(nn, mm, pp, &mut ro, &mut sigma, svlmax, af.as_mut(), &mut ninfz, &mut out.infz, &mut kronr, toler)?;
            mu = r2.mu;
            nu = r2.nu;
            nkror = r2.nkrol;
        }
        if nu != 0 {
            dlaset(Part::Full, 0.0, 0.0, bf.as_mut().submatrix_mut(0, 0, nu, mm));
            dlaset(Part::Full, 0.0, 1.0, bf.as_mut().submatrix_mut(0, mm, nu, nu));
            if rank != 0 {
                let mut i1 = nu + mu; // 1-based
                for i0 in (1..=mm).rev() {
                    let (r0, c0) = (i1 - 1, i0 - 1);
                    let mut alpha = af[(r0, c0 + nu)];
                    let mut x = Col::<f64>::from_fn(nu, |j| af[(r0, c0 + j)]);
                    let s = dlarfg(&mut alpha, x.as_mut());
                    af[(r0, c0 + nu)] = alpha;
                    for j in 0..nu {
                        af[(r0, c0 + j)] = x[j];
                    }
                    {
                        let blk = af.as_mut().submatrix_mut(0, c0, r0, nu + 1);
                        let (c2, c1) = blk.split_at_col_mut(nu);
                        dlatzm(Side::Right, x.as_ref(), s, c1, c2);
                    }
                    {
                        let blk = bf.as_mut().submatrix_mut(0, c0, nu, nu + 1);
                        let (c2, c1) = blk.split_at_col_mut(nu);
                        dlatzm(Side::Right, x.as_ref(), s, c1, c2);
                    }
                    i1 -= 1;
                }
            }
        }
    }
    out.kronr = expand(&kronr, nkror);
    out.kronl = expand(&kronl, nkrol);
    out.dinfz = (0..n).rev().find(|&i| out.infz[i] != 0).map_or(0, |i| i + 1);
    out.nu = nu;
    out.rank = rank;
    out.af = af.submatrix(0, 0, nu, nu).to_owned();
    out.bf = bf.submatrix(0, 0, nu, nu).to_owned();
    Ok(out)
}

/// Turn the counts `k[i]` (indices equal to `i`) into the list of indices.
fn expand(k: &[usize], nk: usize) -> Vec<usize> {
    if nk == 0 {
        return Vec::new();
    }
    k.iter().enumerate().flat_map(|(i, &c)| std::iter::repeat_n(i, c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn siso_zero() {
        // G(s) = (s+2)/((s+1)(s+3)): one finite zero at -2.
        let a = mat![[0.0, 1.0], [-3.0, -4.0]];
        let b = mat![[0.0], [1.0]];
        let c = mat![[2.0, 1.0]];
        let d = mat![[0.0]];
        let r = ab08nd(false, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.0).unwrap();
        assert_eq!((r.nu, r.rank, r.dinfz), (1, 1, 1));
        assert!((r.af[(0, 0)] / r.bf[(0, 0)] + 2.0).abs() < 1e-12);
    }

    #[test]
    fn bad_dims() {
        let a = Mat::<f64>::zeros(2, 3);
        let z = Mat::<f64>::zeros(2, 1);
        assert!(ab08nd(false, a.as_ref(), z.as_ref(), z.transpose(), Mat::<f64>::zeros(1, 1).as_ref(), 0.0).is_err());
    }
}
