//! AB09FD: coprime factor Balance & Truncate model reduction (SSS-AB09FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab09::{ab09ax, Ab09axJob, OrdSel};
use crate::error::{Error, Result};
use crate::s::sb08::{sb08cd, sb08dd, sb08ed, sb08fd, sb08gd, sb08hd, Sb08ddOut};
use crate::t::tb01::{tb01id, BalanceJob};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Coprime factorization side (JOBCF) of AB09FD / AB09GD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09fdJobcf {
    /// 'L': left coprime factorization `G = R^-1 * Q`.
    Left,
    /// 'R': right coprime factorization `G = Q * R^-1`.
    Right,
}

/// Coprime factorization type (FACT) of AB09FD / AB09GD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ab09fdFact {
    /// 'S': factors with prescribed stability degree ALPHA.
    Stability,
    /// 'I': factorization with inner denominator (ALPHA unused).
    Inner,
}

/// Result of [`ab09fd`] and [`crate::a::ab09::ab09gd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab09fdResult {
    /// Order NR of the reduced model.
    pub nr: usize,
    /// Order NQ of the extended system Ge (coprime factorization).
    pub nq: usize,
    /// The NQ Hankel singular values of Ge, decreasing (empty if NQ = 0).
    pub hsv: Vec<f64>,
    /// NMINR, order of the minimal realization of Ge (AB09GD IWORK(1); 0 for AB09FD).
    pub nminr: usize,
    /// IWARN = 10*K + I: K stability-condition violations of the factorization,
    /// I = 1 when the fixed order NR was reduced.
    pub iwarn: i32,
    /// True when the final DR is nearly singular (rcond <= eps). The Fortran then
    /// returns INFO = 2 (from SB08GD/SB08HD) with the reduced model still computed.
    pub dr_ill_conditioned: bool,
}

/// Outputs of the reduction step handed back to [`ab09fd_core`].
pub(crate) struct Reduced {
    pub nr: usize,
    pub hsv: Vec<f64>,
    pub nminr: usize,
    pub iwarn: i32,
}

/// Purpose: Port of SLICOT AB09FD. Reduce the system `(A,B,C)` with the square-root
/// (`Ab09axJob::Balanced`) or balancing-free (`BalancingFree`) Balance & Truncate
/// method applied to a stable left/right coprime factorization of G, then recover
/// `Gr` from the reduced factors. On exit the leading NR parts of `a`, `b`, `c`
/// hold `(Ar, Br, Cr)`. `nr` is the desired order for `OrdSel::Fixed`.
/// Rationale: Same TB01ID / SB08xD / AB09AX / SB08GD|HD sequence as the Fortran.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n; `alpha` only used for `Stability`.
/// Constraints: Errors `Computation{info}` 1..3 from the factorization, 4 when the
/// reduction fails. As in the Fortran, a fixed NR greater than NQ makes AB09AX reject
/// its arguments, reported as INFO = 4. A singular final DR is INFO = 1 (Fortran
/// SB08GD/SB08HD INFO overwrites AB09FD INFO).
/// Reference: Req: SSS-AB09FD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09fd(
    dico: Dico,
    jobcf: Ab09fdJobcf,
    fact: Ab09fdFact,
    jobmr: Ab09axJob,
    equil: bool,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    a: MatMut<'_, f64>,
    b: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09fdResult> {
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    check_common(dico, fact, ordsel, nr, alpha, &a, &b, &c)?;
    if n.min(m).min(p) == 0 || (ordsel == OrdSel::Fixed && nr == 0) {
        return Ok(empty());
    }
    let mut d = Mat::<f64>::zeros(p, m);
    ab09fd_core(dico, jobcf, fact, equil, alpha, a, b, c, d.as_mut(), tol2, false, |a, b, c, _d, t, ti| {
        let r = ab09ax(dico, jobmr, ordsel, nr, a, b, c, t, ti, tol1)?;
        Ok(Reduced { nr: r.nr, hsv: r.hsv, nminr: 0, iwarn: r.iwarn })
    })
}

pub(crate) fn empty() -> Ab09fdResult {
    Ab09fdResult { nr: 0, nq: 0, hsv: Vec::new(), nminr: 0, iwarn: 0, dr_ill_conditioned: false }
}

/// Purpose: Argument checks shared by AB09FD and AB09GD (INFO = -7..-17).
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_common(
    dico: Dico,
    fact: Ab09fdFact,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    a: &MatMut<'_, f64>,
    b: &MatMut<'_, f64>,
    c: &MatMut<'_, f64>,
) -> Result<()> {
    let n = a.nrows();
    let discr = dico == Dico::Discrete;
    if fact == Ab09fdFact::Stability && ((!discr && alpha >= 0.0) || (discr && !(0.0..1.0).contains(&alpha))) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if ordsel == OrdSel::Fixed && nr > n {
        return Err(Error::IllegalArgument("NR"));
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
    Ok(())
}

/// Purpose: Coprime factor reduction body shared by AB09FD (B&T) and AB09GD (SPA):
/// equilibrate, factorize, reduce the extended system with `reduce`, recover Gr.
/// Rationale: The two Fortran routines are identical apart from the reducer and D.
/// Assumptions: `d` p x m holds D (zero for AB09FD); it is overwritten with Dr only
/// when `write_d`. `reduce(a, b, c, d, t, ti)` gets the NQ-order extended system.
/// Constraints: min(n, m, p) > 0 (callers handle the quick returns).
/// Reference: Req: SSS-AB09FD, SSS-AB09GD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub(crate) fn ab09fd_core<F>(
    dico: Dico,
    jobcf: Ab09fdJobcf,
    fact: Ab09fdFact,
    equil: bool,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tolf: f64,
    write_d: bool,
    mut reduce: F,
) -> Result<Ab09fdResult>
where
    F: FnMut(MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>) -> Result<Reduced>,
{
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
    if equil {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }
    let stabd = fact == Ab09fdFact::Stability;
    let fail4 = |_| Error::Computation { info: 4, reason: "the computation of Hankel singular values failed" };
    if jobcf == Ab09fdJobcf::Left {
        // Extended input matrices (BQ BR) and (DQ DR), as in DWORK(KB) / DWORK(KD).
        let mut be = Mat::<f64>::zeros(n, m + p);
        let mut de = Mat::<f64>::zeros(p, m + p);
        let mut cw = c.to_owned();
        be.as_mut().subcols_mut(0, m).copy_from(b.as_ref());
        de.as_mut().subcols_mut(0, m).copy_from(d.as_ref());
        let (mut br, mut dr) = (Mat::<f64>::zeros(n, p), Mat::<f64>::zeros(p, p));
        let out: Sb08ddOut = {
            let (bq, dq) = (be.as_mut().subcols_mut(0, m), de.as_mut().subcols_mut(0, m));
            if stabd {
                sb08ed(dico, alpha, a.as_mut(), bq, cw.as_mut(), dq, br.as_mut(), dr.as_mut(), tolf)?
            } else {
                sb08cd(dico, a.as_mut(), bq, cw.as_mut(), dq, br.as_mut(), dr.as_mut(), tolf)?
            }
        };
        let nq = out.nq;
        let mut res = empty();
        res.iwarn = 10 * out.iwarn as i32;
        if nq == 0 {
            return Ok(res);
        }
        be.as_mut().subcols_mut(m, p).copy_from(br.as_ref());
        de.as_mut().subcols_mut(m, p).copy_from(dr.as_ref());
        let (mut t, mut ti) = (Mat::<f64>::zeros(nq, nq), Mat::<f64>::zeros(nq, nq));
        let red = reduce(
            a.as_mut().submatrix_mut(0, 0, nq, nq),
            be.as_mut().subrows_mut(0, nq),
            cw.as_mut().subcols_mut(0, nq),
            de.as_mut(),
            t.as_mut(),
            ti.as_mut(),
        )
        .map_err(fail4)?;
        let nr = red.nr;
        let (bq, brr) = be.as_mut().subrows_mut(0, nr).split_at_col_mut(m);
        let (dq, drr) = de.as_mut().split_at_col_mut(m);
        let (_, warn) = sb08gd(a.as_mut().submatrix_mut(0, 0, nr, nr), bq, cw.as_mut().subcols_mut(0, nr), dq, brr.as_ref(), drr)?;
        b.as_mut().subrows_mut(0, nr).copy_from(be.as_ref().submatrix(0, 0, nr, m));
        c.as_mut().subcols_mut(0, nr).copy_from(cw.as_ref().subcols(0, nr));
        if write_d {
            d.copy_from(de.as_ref().subcols(0, m));
        }
        Ok(Ab09fdResult { nr, nq, hsv: red.hsv, nminr: red.nminr, iwarn: res.iwarn + red.iwarn, dr_ill_conditioned: warn })
    } else {
        // Extended output matrices (CQ; CR) and (DQ; DR), as in DWORK(KC) / DWORK(KD).
        let mut ce = Mat::<f64>::zeros(p + m, n);
        let mut de = Mat::<f64>::zeros(p + m, m);
        ce.as_mut().subrows_mut(0, p).copy_from(c.as_ref());
        de.as_mut().subrows_mut(0, p).copy_from(d.as_ref());
        let out: Sb08ddOut = {
            let (cq, cr) = ce.as_mut().split_at_row_mut(p);
            let (dq, dr) = de.as_mut().split_at_row_mut(p);
            if stabd {
                sb08fd(dico, alpha, a.as_mut(), b.as_mut(), cq, dq.as_ref(), cr, dr, tolf)?
            } else {
                sb08dd(dico, a.as_mut(), b.as_mut(), cq, dq, cr, dr, tolf)?
            }
        };
        let nq = out.nq;
        let mut res = empty();
        res.iwarn = 10 * out.iwarn as i32;
        if nq == 0 {
            return Ok(res);
        }
        let (mut t, mut ti) = (Mat::<f64>::zeros(nq, nq), Mat::<f64>::zeros(nq, nq));
        let red = reduce(
            a.as_mut().submatrix_mut(0, 0, nq, nq),
            b.as_mut().subrows_mut(0, nq),
            ce.as_mut().subcols_mut(0, nq),
            de.as_mut(),
            t.as_mut(),
            ti.as_mut(),
        )
        .map_err(fail4)?;
        let nr = red.nr;
        let (cq, cr) = ce.as_mut().subcols_mut(0, nr).split_at_row_mut(p);
        let (dq, dr) = de.as_mut().split_at_row_mut(p);
        let (_, warn) = sb08hd(a.as_mut().submatrix_mut(0, 0, nr, nr), b.as_mut().subrows_mut(0, nr), cq, dq, cr.as_ref(), dr)?;
        c.as_mut().subcols_mut(0, nr).copy_from(ce.as_ref().submatrix(0, 0, p, nr));
        if write_d {
            d.copy_from(de.as_ref().subrows(0, p));
        }
        Ok(Ab09fdResult { nr, nq, hsv: red.hsv, nminr: red.nminr, iwarn: res.iwarn + red.iwarn, dr_ill_conditioned: warn })
    }
}
