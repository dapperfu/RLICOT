//! SB08CD: left coprime factorization with inner denominator (SSS-SB08CD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb08dd::{sb08dd, set_identity, Sb08ddOut};
use crate::a::ab07::ab07md;
use crate::error::{Error, Result};
use crate::t::tb01::{tb01xd, JobD};
use crate::types::Dico;
use faer::{Mat, MatMut};

/// Purpose: Port of SLICOT SB08CD. For `G = (A,B,C,D)` compute the stable left
/// coprime factorization `G = R^-1 * Q` with inner R: on exit `a`, `b`, `c`, `d`
/// hold Q in their leading NQ parts (AQ upper real Schur), `br` (n x p) holds
/// `Z'*H` in its leading NQ rows and `dr` (p x p) the lower triangular V.
/// R is `(AQ(1:NR,1:NR), BR(1:NR,:), CQ(:,1:NR), DR)`.
/// Rationale: Same dual / SB08DD / TB01XD sequence as the Fortran so results match within rounding.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m, `br` n x p, `dr` p x p.
/// Constraints: Errors as SB08DD (`Computation{info:1..3}`).
/// Reference: Req: SSS-SB08CD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb08cd(
    dico: Dico,
    a: MatMut<'_, f64>,
    b: MatMut<'_, f64>,
    c: MatMut<'_, f64>,
    d: MatMut<'_, f64>,
    br: MatMut<'_, f64>,
    mut dr: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb08ddOut> {
    let out = sb08cd_dual(a, b, c, d, br, dr.as_mut(), |a, b, c, d, cr, dr| sb08dd(dico, a, b, c, d, cr, dr, tol))?;
    // DR <- DR' (upper triangular V of the dual becomes lower triangular).
    let p = dr.nrows();
    for i in 1..p {
        for j in 0..i {
            let t = dr[(i, j)];
            dr[(i, j)] = dr[(j, i)];
            dr[(j, i)] = t;
        }
    }
    Ok(out)
}

/// Purpose: Shared body of SB08CD and SB08ED: dualize `(A,B,C,D)`, run the right
/// coprime factorization `rcf(A', C', B', D', CR, DR)` and map the result back with
/// TB01XD, MA02AD and MA02BD.
/// Rationale: Both Fortran routines differ only in the right factorization they call.
/// Assumptions: shapes as in [`sb08cd`]; `rcf` receives n x n, n x p, m x n, m x p, p x n, p x p.
/// Constraints: DR is set to I on the quick return min(n,p) = 0; rows NQ.. of BR are not touched.
/// Reference: Req: SSS-SB08CD, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn sb08cd_dual<F>(
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut d: MatMut<'_, f64>,
    mut br: MatMut<'_, f64>,
    mut dr: MatMut<'_, f64>,
    rcf: F,
) -> Result<Sb08ddOut>
where
    F: FnOnce(MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>, MatMut<'_, f64>) -> Result<Sb08ddOut>,
{
    let (n, m, p) = (a.nrows(), b.ncols(), c.nrows());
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
    if br.nrows() != n || br.ncols() != p {
        return Err(Error::IllegalArgument("BR"));
    }
    if dr.nrows() != p || dr.ncols() != p {
        return Err(Error::IllegalArgument("DR"));
    }
    if n.min(p) == 0 {
        set_identity(dr.as_mut());
        return Ok(Sb08ddOut { nq: 0, nr: 0, iwarn: 0 });
    }
    // Dual system G' = (A', C', B', D') in buffers shaped for TB01XD.
    let mx = m.max(p);
    let dual = ab07md(a.as_mut(), b.as_ref(), c.as_ref(), Some(d.as_ref()))?;
    let mut bd = Mat::<f64>::zeros(n, mx);
    let mut cd = Mat::<f64>::zeros(mx, n);
    let mut dd = Mat::<f64>::zeros(mx, mx);
    bd.as_mut().subcols_mut(0, p).copy_from(&dual.b);
    cd.as_mut().subrows_mut(0, m).copy_from(&dual.c);
    dd.as_mut().submatrix_mut(0, 0, m, p).copy_from(dual.d.as_ref().expect("JOBD = D"));
    let mut crd = Mat::<f64>::zeros(p, n);
    let out = rcf(a.as_mut(), bd.as_mut().subcols_mut(0, p), cd.as_mut().subrows_mut(0, m), dd.as_mut().submatrix_mut(0, 0, m, p), crd.as_mut(), dr.as_mut())?;
    let nq = out.nq;
    let bw = nq.saturating_sub(1);
    tb01xd(JobD::WithD, p, m, bw, bw, a.as_mut().submatrix_mut(0, 0, nq, nq), bd.as_mut().subrows_mut(0, nq), cd.as_mut().subcols_mut(0, nq), dd.as_mut())?;
    b.copy_from(bd.as_ref().subcols(0, m));
    c.copy_from(cd.as_ref().subrows(0, p));
    d.copy_from(dd.as_ref().submatrix(0, 0, p, m));
    // BR(1:NQ,:) <- row-reversed transpose of CR(:,1:NQ) (MA02AD then MA02BD 'Left').
    for i in 0..nq {
        for j in 0..p {
            br[(i, j)] = crd[(j, nq - 1 - i)];
        }
    }
    Ok(out)
}
