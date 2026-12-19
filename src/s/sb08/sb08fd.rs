//! SB08FD: right coprime factorization with prescribed stability degree (SSS-SB08FD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::sb08dd::{sb08dd_check, sb08dd_move_block, sb08dd_standardize, set_identity, zero_below_subdiagonal, Sb08ddOut};
use crate::a::ab09::Stdom;
use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlapy2::dlapy2;
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::level3::dgemm;
use crate::s::sb01::sb01by_rot;
use crate::t::tb01::{tb01ld, Tb01ldJoba};
use crate::types::{Dico, Trans};
use faer::{Mat, MatMut, MatRef};

/// Purpose: Port of SLICOT SB08FD. For `G = (A,B,C,D)` compute the right coprime
/// factorization `G = Q * R^-1` whose poles lie in the `alpha`-stability region
/// (real part `alpha < 0`, or modulus `0 <= alpha < 1` when discrete). On exit `a`,
/// `b`, `c` hold Q in their leading NQ parts, `cr` (m x n) holds `F*Z`, `dr` = I (m x m).
/// `d` is input only (it is also DQ).
/// Rationale: Same TB01LD / SB01BY / DLAEXC sequence as the Fortran so results match within rounding.
/// Assumptions: `a` n x n, `b` n x m, `c` p x n, `d` p x m, `cr` m x n, `dr` m x m.
/// Constraints: Errors `Computation{info:1}` Schur reduction failed, `info:2` reordering failed.
/// Reference: Req: SSS-SB08FD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb08fd(
    dico: Dico,
    alpha: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    mut cr: MatMut<'_, f64>,
    mut dr: MatMut<'_, f64>,
    tol: f64,
) -> Result<Sb08ddOut> {
    let discr = dico == Dico::Discrete;
    let (n, m) = (a.nrows(), b.ncols());
    if (discr && !(0.0..1.0).contains(&alpha)) || (!discr && !(alpha < 0.0)) {
        return Err(Error::IllegalArgument("ALPHA"));
    }
    let mut d0 = d.to_owned();
    sb08dd_check(&a, &b, &c, &d0.as_mut(), &cr, &dr)?;
    let mut out = Sb08ddOut { nq: 0, nr: 0, iwarn: 0 };
    set_identity(dr.as_mut());
    if n.min(m) == 0 {
        return Ok(out);
    }
    cr.fill(0.0);
    let bnorm = dlange(Norm::One, b.as_ref());
    let toler = if tol <= 0.0 { n as f64 * bnorm * dlamch(Mach::Eps) } else { tol };
    if bnorm <= toler {
        return Ok(out);
    }
    let rmax = 10.0 * dlange(Norm::One, a.as_ref()) / bnorm;
    let mut z = Mat::<f64>::zeros(n, n);
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let nfp = tb01ld(dico, Stdom::Stable, Tb01ldJoba::General, alpha, a.as_mut(), b.as_mut(), c.as_mut(), z.as_mut(), &mut wr, &mut wi)?;

    out.nq = n;
    if nfp < n {
        // 1-based limits of the bottom diagonal block, as in the Fortran.
        let mut nlow = nfp + 1;
        let mut nsup = n;
        while nlow <= nsup {
            let mut ib = if nlow < nsup && a[(nsup - 1, nsup - 2)] != 0.0 { 2 } else { 1 };
            let l = nsup - ib + 1;
            let mut g = b.as_ref().subrows(l - 1, ib).to_owned();
            if dlange(Norm::One, g.as_ref()) <= toler {
                nsup -= ib;
                continue;
            }
            let mut a2 = Mat::<f64>::zeros(ib, ib);
            a2[(0, 0)] = a[(l - 1, l - 1)];
            let (sm, pr);
            if ib == 1 {
                sm = if discr { alpha.copysign(a2[(0, 0)]) } else { alpha };
                pr = alpha;
            } else {
                a2[(0, 1)] = a[(l - 1, nsup - 1)];
                a2[(1, 0)] = a[(nsup - 1, l - 1)];
                a2[(1, 1)] = a[(nsup - 1, nsup - 1)];
                let mut s = alpha + alpha;
                let mut p = alpha * alpha;
                if discr {
                    let x = a2[(0, 0)];
                    let y = (a2[(0, 1)] * a2[(1, 0)]).abs().sqrt();
                    s = s * x / dlapy2(x, y);
                } else {
                    p -= a2[(0, 1)] * a2[(1, 0)];
                }
                sm = s;
                pr = p;
            }
            let fi = match sb01by_rot(sm, pr, a2.as_mut(), g.as_mut(), toler)? {
                Ok(f) => f,
                Err(rot) => {
                    if ib == 1 {
                        // The Fortran would rotate with (0,0) into row L+1, past the
                        // block; a 1x1 block with |b| <= tol only happens when the
                        // 1-norm test above barely passed, so deflate it instead.
                        nsup -= 1;
                        continue;
                    }
                    // Uncontrollable 2x2 block with a double real eigenvalue seen as
                    // a complex pair: rotate one eigenvalue out and deflate it.
                    let (cs, sn) = (rot[0], -rot[1]);
                    let (i1, i0) = (l, l - 1); // 0-based L1, L
                    drot_rows(a.as_mut(), i1, i0, i0..nsup, cs, sn);
                    drot_cols(a.as_mut(), i1, i0, 0..l + 1, cs, sn);
                    drot_rows(b.as_mut(), i1, i0, 0..m, cs, sn);
                    let p = c.nrows();
                    drot_cols(c.as_mut(), i1, i0, 0..p, cs, sn);
                    drot_cols(cr.as_mut(), i1, i0, 0..m, cs, sn);
                    a[(i1, i0)] = 0.0;
                    nsup -= 1;
                    continue;
                }
            };
            if dlange(Norm::One, fi.as_ref()) > rmax {
                out.iwarn += 1;
            }
            for j in 0..ib {
                for i in 0..m {
                    cr[(i, l - 1 + j)] += fi[(i, j)];
                }
            }
            {
                let bt = b.as_ref().subrows(0, nsup).to_owned();
                dgemm(Trans::No, Trans::No, 1.0, bt.as_ref(), fi.as_ref(), 1.0, a.as_mut().submatrix_mut(0, l - 1, nsup, ib));
            }
            if ib == 2 {
                sb08dd_standardize(a.as_mut(), b.as_mut(), c.as_mut(), cr.as_mut(), l, nsup);
            }
            if nlow + ib <= nsup {
                let mut ncur1 = nsup - ib;
                let mut nmoves = 1;
                if ib == 2 && a[(nsup - 1, nsup - 2)] == 0.0 {
                    ib = 1;
                    nmoves = 2;
                }
                while nmoves > 0 {
                    sb08dd_move_block(a.as_mut(), b.as_mut(), c.as_mut(), cr.as_mut(), nlow, ncur1, nsup, ib)?;
                    nmoves -= 1;
                    ncur1 += 1;
                    nlow += ib;
                }
            } else {
                nlow += ib;
            }
        }
        out.nq = nsup;
        out.nr = nsup - nfp;
        zero_below_subdiagonal(a.as_mut(), out.nq);
    }
    // C <- C + D*F.
    let crq = cr.as_ref().subcols(0, out.nq).to_owned();
    dgemm(Trans::No, Trans::No, 1.0, d, crq.as_ref(), 1.0, c.as_mut().subcols_mut(0, out.nq));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_alpha() {
        let mut a = Mat::<f64>::zeros(1, 1);
        let mut b = Mat::<f64>::zeros(1, 1);
        let mut c = Mat::<f64>::zeros(1, 1);
        let d = Mat::<f64>::zeros(1, 1);
        let mut cr = Mat::<f64>::zeros(1, 1);
        let mut dr = Mat::<f64>::zeros(1, 1);
        let r = sb08fd(Dico::Continuous, 0.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), cr.as_mut(), dr.as_mut(), 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("ALPHA")));
    }

    #[test]
    fn unstable_scalar_moved() {
        let mut a = faer::mat![[2.0]];
        let mut b = faer::mat![[1.0]];
        let mut c = faer::mat![[1.0]];
        let d = faer::mat![[0.0]];
        let mut cr = Mat::<f64>::zeros(1, 1);
        let mut dr = Mat::<f64>::zeros(1, 1);
        let o = sb08fd(Dico::Continuous, -1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_ref(), cr.as_mut(), dr.as_mut(), 0.0).unwrap();
        assert_eq!((o.nq, o.nr), (1, 1));
        assert!((a[(0, 0)] + 1.0).abs() < 1e-12);
        assert!((cr[(0, 0)] + 3.0).abs() < 1e-12);
    }
}
