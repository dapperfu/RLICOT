//! AG08BD: zeros and Kronecker structure of a descriptor system pencil (SSS-AG08BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::ag08by::ag08by;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlarfg::dlarfg;
use crate::la::dlatzm::dlatzm;
use crate::m::ma02::{ma02bd, ma02cd};
use crate::t::tb01::{tb01xd, JobD};
use crate::t::tg01::{tg01ad, tg01fd, BalanceJob, JobA22, OrthAccum};
use crate::types::Side;
use faer::{Col, Mat, MatMut, MatRef};

/// Whether AG08BD balances the system pencil first (Fortran EQUIL = 'S' / 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Equil {
    Scale,
    NoScale,
}

/// Structural invariants returned by [`ag08bd`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Ag08bd {
    /// NFZ: number of finite zeros (order of Af, Ef).
    pub nfz: usize,
    /// NRANK: normal rank of the system pencil.
    pub nrank: usize,
    /// NIZ: number of infinite zeros.
    pub niz: usize,
    /// DINFZ: maximal multiplicity of infinite Smith zeros.
    pub dinfz: usize,
    /// INFZ(1..DINFZ): number of infinite elementary divisors of degree i.
    pub infz: Vec<usize>,
    /// Right Kronecker (column) indices (length NKROR).
    pub kronr: Vec<usize>,
    /// Multiplicities of infinite eigenvalues (length NINFE).
    pub infe: Vec<usize>,
    /// Left Kronecker (row) indices (length NKROL).
    pub kronl: Vec<usize>,
}

/// Expand block counts `cnt[i]` (blocks of index i) into a list of indices.
fn expand(cnt: &[usize]) -> Vec<usize> {
    cnt.iter().enumerate().flat_map(|(i, &c)| std::iter::repeat(i).take(c)).collect()
}

/// AG08BD: for the L x N pencil `a - lambda e`, `b` (L x M), `c` (P x N),
/// `d` (P x M), compute a regular pencil `Af - lambda Ef` whose generalized
/// eigenvalues are the finite Smith zeros, returned in the leading NFZ x NFZ
/// parts of `a` and `e`, plus the infinite and Kronecker structure. `b`, `c`
/// are overwritten (balanced/transformed). `tol < 1` is the rank tolerance
/// (`<= 0` selects the defaults).
///
/// Purpose: Port of SLICOT AG08BD.
/// Rationale: Same reduction sequence (TG01AD, TG01FD, AG08BY, TB01XD, AG08BY, RQ sweep) as the Fortran.
/// Reference: Req: SSS-AG08BD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ag08bd(
    equil: Equil,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ag08bd> {
    let (l, n, m, p) = (a.nrows(), a.ncols(), b.ncols(), c.nrows());
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if m > 0 && b.nrows() != l {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let mut out = Ag08bd::default();
    if l.max(n).max(m).max(p) == 0 {
        return Ok(out);
    }
    let ld = (l + p).max(n + m);

    if equil == Equil::Scale {
        tg01ad(BalanceJob::All, 0.0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let mut svlmax = e.as_ref().norm_l2();

    let mut dq = Mat::<f64>::zeros(0, 0);
    let mut dz = Mat::<f64>::zeros(0, 0);
    let r = tg01fd(
        OrthAccum::None,
        OrthAccum::None,
        JobA22::None,
        a.as_mut(),
        e.as_mut(),
        b.as_mut(),
        c.as_mut(),
        dq.as_mut(),
        dz.as_mut(),
        tol,
    )?;
    let nn = r.ranke;
    let n2 = n - nn;
    let mut mm = m + n2;
    let mut pp = p + (l - nn);

    // S1 = [B1 A12 A11; B2 A22 A21; D C2 C1] in the ld x ld workspace.
    let mut w = Mat::<f64>::zeros(ld, ld);
    for j in 0..m {
        for i in 0..l {
            w[(i, j)] = b[(i, j)];
        }
        for i in 0..p {
            w[(l + i, j)] = d[(i, j)];
        }
    }
    for j in 0..n2 {
        for i in 0..l {
            w[(i, m + j)] = a[(i, nn + j)];
        }
        for i in 0..p {
            w[(l + i, m + j)] = c[(i, nn + j)];
        }
    }
    for j in 0..nn {
        for i in 0..l {
            w[(i, mm + j)] = a[(i, j)];
        }
        for i in 0..p {
            w[(l + i, mm + j)] = c[(i, j)];
        }
    }
    let toler = if tol <= 0.0 { ((l + p) * (m + n)) as f64 * EPS } else { tol };
    svlmax = svlmax.max(w.as_ref().submatrix(0, 0, nn + pp, nn + mm).norm_l2());

    let r1 = ag08by(
        true,
        svlmax,
        w.as_mut().submatrix_mut(0, 0, nn + pp, mm + nn),
        e.as_mut().submatrix_mut(0, 0, nn, nn),
        toler,
    )?;
    let (mut nu, mut mu) = (r1.nr, r1.pr);
    out.niz = r1.ninfz;
    out.dinfz = r1.dinfz;
    out.infz = r1.infz[..r1.dinfz].to_vec();
    let kronl_cnt = r1.kronl[..r1.nkronl].to_vec();
    let nsinfe = mu;
    out.nrank = nn + mu;

    // Pertranspose the system.
    {
        let kl = nu.saturating_sub(1);
        let (top, bot) = w.as_mut().split_at_row_mut(nu);
        let (wb, wa) = top.split_at_col_mut(mm);
        let (wd, wc) = bot.split_at_col_mut(mm);
        tb01xd(
            JobD::WithD,
            mm,
            mm,
            kl,
            kl,
            wa.submatrix_mut(0, 0, nu, nu),
            wb,
            wc.subcols_mut(0, nu),
            wd,
        )?;
    }
    ma02bd(Side::Right, w.as_mut().submatrix_mut(0, 0, nu + mm, mm));
    ma02bd(Side::Left, w.as_mut().submatrix_mut(nu, 0, mm, nu + mm));
    ma02cd(0, nu.saturating_sub(1), e.as_mut().submatrix_mut(0, 0, nu, nu))?;

    let mut koff = 0;
    let mut kronr_cnt = Vec::new();
    if mu != mm {
        let nn2 = nu;
        pp = mm;
        mm = mu;
        koff = pp - mm;
        let r2 = ag08by(
            false,
            svlmax,
            w.as_mut().submatrix_mut(0, koff, nn2 + pp, mm + nn2),
            e.as_mut().submatrix_mut(0, 0, nn2, nn2),
            toler,
        )?;
        nu = r2.nr;
        mu = r2.pr;
        kronr_cnt = r2.kronl[..r2.nkronl].to_vec();
    }

    if nu != 0 {
        let mut x = w.as_mut().subcols_mut(koff, ld - koff);
        // Reduce (Br Ar; Dr Cr) to (Af *; 0 Y) by RQ-like Householder steps.
        let mut refl: Vec<(Col<f64>, f64)> = Vec::with_capacity(mu);
        for k in 0..mu {
            let ia0 = mu - 1 - k;
            let row = nu + mu - 1 - k;
            let mut alpha = x[(row, ia0 + nu)];
            let mut v = Col::<f64>::from_fn(nu, |j| x[(row, ia0 + j)]);
            let tau = dlarfg(&mut alpha, v.as_mut());
            x[(row, ia0 + nu)] = alpha;
            for j in 0..nu {
                x[(row, ia0 + j)] = v[j];
            }
            if row > 0 {
                let (left, right) = x.as_mut().subrows_mut(0, row).split_at_col_mut(ia0 + nu);
                dlatzm(Side::Right, v.as_ref(), tau, right.subcols_mut(0, 1), left.subcols_mut(ia0, nu));
            }
            refl.push((v, tau));
        }
        a.as_mut().submatrix_mut(0, 0, nu, nu).copy_from(x.as_ref().submatrix(0, 0, nu, nu));
        // Ef: apply the same transformations to (0 Er).
        for j in 0..mu {
            for i in 0..nu {
                x[(i, j)] = 0.0;
            }
        }
        x.as_mut().submatrix_mut(0, mu, nu, nu).copy_from(e.as_ref().submatrix(0, 0, nu, nu));
        for (k, (v, tau)) in refl.iter().enumerate() {
            let ia0 = mu - 1 - k;
            let (left, right) = x.as_mut().subrows_mut(0, nu).split_at_col_mut(ia0 + nu);
            dlatzm(Side::Right, v.as_ref(), *tau, right.subcols_mut(0, 1), left.subcols_mut(ia0, nu));
        }
        e.as_mut().submatrix_mut(0, 0, nu, nu).copy_from(x.as_ref().submatrix(0, 0, nu, nu));
    }
    out.nfz = nu;
    out.kronr = expand(&kronr_cnt);
    out.kronl = expand(&kronl_cnt);
    let ninfz: usize = out.infz.iter().sum();
    let nsimple = nsinfe - ninfz;
    out.infe = vec![1; nsimple];
    for (i, &k) in out.infz.iter().enumerate() {
        out.infe.extend(std::iter::repeat(i + 2).take(k));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn empty() {
        let z = Mat::<f64>::zeros(0, 0);
        let r = ag08bd(Equil::NoScale, z.clone().as_mut(), z.clone().as_mut(), z.clone().as_mut(), z.clone().as_mut(), z.as_ref(), 0.0).unwrap();
        assert_eq!(r, Ag08bd::default());
    }

    #[test]
    fn rejects_tol() {
        let mut a = Mat::<f64>::identity(1, 1);
        let mut e = a.clone();
        let mut b = Mat::<f64>::zeros(1, 0);
        let mut c = Mat::<f64>::zeros(0, 1);
        let d = Mat::<f64>::zeros(0, 0);
        assert!(ag08bd(Equil::NoScale, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), 1.0).is_err());
    }

    #[test]
    fn siso_zero() {
        // G(s) = (s - 2)/(s + 1): A = -1, B = 1, C = -3, D = 1, E = 1; zero at 2.
        let mut a = mat![[-1.0]];
        let mut e = mat![[1.0]];
        let mut b = mat![[1.0]];
        let mut c = mat![[-3.0]];
        let d = mat![[1.0]];
        let r = ag08bd(Equil::NoScale, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), 0.0).unwrap();
        assert_eq!(r.nfz, 1);
        assert_eq!(r.nrank, 2);
        assert!((a[(0, 0)] / e[(0, 0)] - 2.0).abs() < 1e-12);
    }
}
