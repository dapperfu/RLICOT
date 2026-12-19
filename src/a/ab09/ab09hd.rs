//! AB09HD: stochastic balancing model reduction of unstable systems (SSS-AB09HD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab04::ab04md;
use crate::a::ab09::{ab09hy, ab09ix, OrdSel, ReductionJob, Stdom};
use crate::a::ag08::Equil;
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::t::tb01::{tb01id, tb01kd, BalanceJob, Tb01ldJoba};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Result of [`ab09hd`].
#[derive(Debug, Clone)]
pub struct Ab09hdResult {
    /// Order NR of the reduced model (unstable part included).
    pub nr: usize,
    /// NS, the dimension of the ALPHA-stable subsystem.
    pub ns: usize,
    /// The NS Hankel singular values of the phase system of the stable part, decreasing.
    pub hsv: Vec<f64>,
    /// NMIN, the order of the minimal realization of the stable part (Fortran IWORK(1)).
    pub nmin: usize,
    /// Reciprocal condition number of the Riccati solution (Fortran DWORK(2)).
    pub ricond: f64,
    /// IWARN: 0, 1 (NR > NSMIN), 2 (NR cut at repeated singular values), 3 (NR < NU).
    pub iwarn: i32,
}

/// AB09HD: reduced order model `(Ar,Br,Cr,Dr)` of `(A,B,C,D)` by the stochastic
/// balancing approach (B&T or SPA, square-root or balancing-free) applied to the
/// ALPHA-stable part; the ALPHA-unstable part is kept. With `beta > 0`, `[D beta*I]`
/// is used instead of `D` (so P <= M is needed only when `beta = 0`). On exit the
/// leading NR parts of `a`, `b`, `c` and all of `d` hold the reduced model, `a` in
/// block-diagonal real Schur form. `nr` is the desired order for `OrdSel::Fixed`.
///
/// Errors (`Computation { info }`): 1 ordered Schur form of A failed, 2-6 as AB09HY
/// (Hamiltonian Schur / reordering / fewer than N stable eigenvalues / U11 singular /
/// D rank deficient), 7 HSV computation failed, 8 stable/unstable separation failed,
/// 9 reduced order below the number of unstable zeros of the stable part.
///
/// Purpose: Relative-error model reduction for possibly unstable systems.
/// Rationale: Same sequence as the Fortran: TB01ID, TB01KD, optional AB04MD to
/// continuous time, AB09HY, AB09IX with FACT = 'S', AB04MD back.
/// Assumptions: AB04MD failures are ignored, as in the Fortran (the stable part
/// has no eigenvalue at -1).
/// Constraints: rows NR.. of `b` and columns NR.. of `c` hold intermediate data.
/// Reference: Req: SSS-AB09HD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ab09hd(
    dico: Dico,
    job: ReductionJob,
    equil: Equil,
    ordsel: OrdSel,
    nr: usize,
    alpha: f64,
    beta: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    tol1: f64,
    tol2: f64,
) -> Result<Ab09hdResult> {
    let n = a.nrows();
    let m = b.ncols();
    let p = c.nrows();
    let discr = dico == Dico::Discrete;
    let fixord = ordsel == OrdSel::Fixed;
    let bta = matches!(job, ReductionJob::Bta | ReductionJob::BtaFree);
    if beta == 0.0 && p > m {
        return Err(Error::IllegalArgument("P"));
    }
    if fixord && nr > n {
        return Err(Error::IllegalArgument("NR"));
    }
    if (discr && !(0.0..=1.0).contains(&alpha)) || (!discr && alpha > 0.0) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    if beta < 0.0 || beta.is_nan() {
        return Err(Error::IllegalArgument("BETA"));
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
    if d.nrows() != p || d.ncols() != m {
        return Err(Error::IllegalArgument("D"));
    }
    if tol1 >= 1.0 {
        return Err(Error::IllegalArgument("TOL1"));
    }
    if (tol2 > 0.0 && !fixord && tol2 > tol1) || tol2 >= 1.0 {
        return Err(Error::IllegalArgument("TOL2"));
    }
    let mut res = Ab09hdResult { nr: 0, ns: 0, hsv: Vec::new(), nmin: 0, ricond: 1.0, iwarn: 0 };
    if n.min(m).min(p) == 0 || (bta && fixord && nr == 0) {
        return Ok(res);
    }
    if equil == Equil::Scale {
        tb01id(BalanceJob::All, 100.0, a.as_mut(), b.as_mut(), c.as_mut())?;
    }

    // Block-diagonalise A with the ALPHA-unstable part leading.
    let mut u = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nu = tb01kd(dico, Stdom::Unstable, Tb01ldJoba::General, alpha, a.as_mut(), b.as_mut(), c.as_mut(), u.as_mut(), &mut wr, &mut wi)
        .map_err(|e| match e {
            Error::Computation { info: 3, .. } => {
                Error::Computation { info: 8, reason: "separation of the ALPHA-stable/unstable blocks failed" }
            }
            _ => Error::Computation { info: 1, reason: "ordered real Schur form of A failed" },
        })?;
    let ns = n - nu;
    res.ns = ns;
    let mut iwarnl = 0;
    let nra = if fixord {
        if nr < nu {
            iwarnl = 3;
        }
        nr.saturating_sub(nu)
    } else {
        0
    };
    if ns == 0 {
        res.nr = nu;
        return Ok(res);
    }

    // Form [B 0] and [D BETA*I].
    let mb = if beta > 0.0 { m + p } else { m };
    let mut bb = Mat::<f64>::zeros(ns, mb);
    bb.as_mut().subcols_mut(0, m).copy_from(b.as_ref().subrows(nu, ns));
    let mut dd = Mat::<f64>::zeros(p, mb);
    dd.as_mut().subcols_mut(0, m).copy_from(d.as_ref());
    if beta > 0.0 {
        for i in 0..p {
            dd[(i, m + i)] = beta;
        }
    }
    let mut a2 = a.as_mut().submatrix_mut(nu, nu, ns, ns);
    let mut c2 = c.as_mut().subcols_mut(nu, ns);
    if discr {
        let _ = ab04md(Dico::Discrete, 1.0, 1.0, a2.as_mut(), bb.as_mut(), c2.as_mut(), dd.as_mut());
    }

    // Cholesky factors S (controllability) and R (observability).
    let (mut s, mut r) = (Mat::<f64>::zeros(ns, ns), Mat::<f64>::zeros(ns, ns));
    let hy = ab09hy(a2.as_ref(), bb.as_ref(), c2.as_ref(), dd.as_ref(), s.as_mut(), r.as_mut())?;
    res.ricond = hy.rcond;

    let ix = ab09ix(
        Dico::Continuous, job, true, ordsel, nra, hy.scalec, hy.scaleo, a2.as_mut(), bb.as_mut(), c2.as_mut(),
        dd.as_mut(), s.as_mut(), r.as_mut(), tol1.max(n as f64 * EPS), tol2,
    )
    .map_err(|_| Error::Computation { info: 7, reason: "computation of Hankel singular values failed" })?;
    res.iwarn = ix.iwarn.max(iwarnl);
    let nra = ix.nr;
    res.nmin = ix.nminr;
    res.hsv = ix.hsv;
    if nra < ns && res.hsv[nra] >= 1.0 - EPS.powf(2.0 / 3.0) {
        return Err(Error::Computation { info: 9, reason: "reduced order is less than the number of unstable zeros" });
    }

    if discr {
        let _ = ab04md(
            Dico::Continuous, 1.0, 1.0, a2.as_mut().submatrix_mut(0, 0, nra, nra), bb.as_mut().subrows_mut(0, nra),
            c2.as_mut().subcols_mut(0, nra), dd.as_mut(),
        );
    }
    b.as_mut().subrows_mut(nu, nra).copy_from(bb.as_ref().submatrix(0, 0, nra, m));
    d.copy_from(dd.as_ref().subcols(0, m));
    res.nr = nra + nu;
    Ok(res)
}
