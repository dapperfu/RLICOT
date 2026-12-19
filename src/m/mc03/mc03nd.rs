//! MC03ND: minimal polynomial basis of the right nullspace of a polynomial
//! matrix (SSS-MC03ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlapy2::dlapy2;
use crate::la::level3::dgemm;
use crate::m::mb04::{mb04ud, mb04vd, JobQz, Mb04vdMode};
use crate::m::mc03::mc03nx::mc03nx;
use crate::m::mc03::mc03ny::mc03ny;
use crate::types::Trans;
use faer::{Mat, MatRef};

/// Output of [`mc03nd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mc03nd {
    /// Degree DK of the minimal basis K(s); -1 when there is no right nullspace.
    pub dk: isize,
    /// GAM(1:DK+1): ordering information of the nullspace vectors.
    pub gam: Vec<usize>,
    /// NULLSP: NP-by-SUM(i*GAM(i)) condensed nullspace vectors.
    pub nullsp: Mat<f64>,
    /// KER: the DK+1 coefficients K(0), ..., K(DK), each NP-by-SUM(GAM(i)).
    pub ker: Vec<Mat<f64>>,
}

/// MC03ND: for the `mp`-by-`np` polynomial matrix `P(s) = sum p[k] s^k` of
/// degree `dp = p.len() - 1 >= 1`, compute a minimal polynomial basis
/// `K(s)` of its right nullspace (`P(s) K(s) = 0`). `tol` is a lower bound
/// for the zero tolerance (default `10*EPS*max(||A||_F, ||E||_F)`).
///
/// Purpose: Right nullspace of a polynomial matrix via the Kronecker form of
/// its linearisation pencil.
/// Rationale: Same sequence as the Fortran: MC03NX, MB04UD, MB04VD, MC03NY,
/// then the condensed NULLSP and KER layout.
/// Constraints: An MB04VD rank failure is returned with its own INFO (1 or 2),
/// without the Fortran's `+ NBLCKS` offset, which the Rust MB04VD does not
/// report on error. MC03NY failures keep the Fortran INFO k. When the eps
/// part has no rows the Fortran uses uninitialised workspace; see below.
/// Reference: Req: SSS-MC03ND, plans/20261218_173616_complete-slicot-port.md
pub fn mc03nd(mp: usize, np: usize, p: &[MatRef<'_, f64>], tol: f64) -> Result<Mc03nd> {
    if p.len() < 2 {
        return Err(Error::IllegalArgument("DP"));
    }
    if p.iter().any(|c| c.nrows() != mp || c.ncols() != np) {
        return Err(Error::IllegalArgument("P"));
    }
    let none = Mc03nd { dk: -1, gam: vec![], nullsp: Mat::zeros(np, 0), ker: vec![] };
    if mp == 0 || np == 0 {
        return Ok(none);
    }
    let dp = p.len() - 1;
    let m = dp * mp;
    let h = m - mp;
    let n = h + np;
    let (mut a, mut e) = mc03nx(mp, np, p)?;
    let mut toler = e.as_ref().subcols(h, np).norm_l2().max(p[0].norm_l2());
    toler = 10.0 * dlamch(Mach::Eps) * dlapy2(toler, (h as f64).sqrt());
    if toler <= tol {
        toler = tol;
    }
    let mut q = Mat::<f64>::zeros(0, 0);
    let mut z = Mat::<f64>::zeros(n, n);
    let (ranke, mut istair) = mb04ud(JobQz::None, JobQz::Init, a.as_mut(), e.as_mut(), q.as_mut(), z.as_mut(), toler)?;
    let vd = mb04vd(
        Mb04vdMode::Separate,
        JobQz::None,
        JobQz::Update,
        ranke,
        a.as_mut(),
        e.as_mut(),
        q.as_mut(),
        z.as_mut(),
        &mut istair,
        toler,
    )?;
    let nblcks = vd.imuk.len();
    if nblcks < 1 || vd.mnei[1] == 0 {
        return Ok(none);
    }
    let dk = nblcks as isize - 1;
    let (nra, nca) = (vd.mnei[0], vd.mnei[1]);
    let (imuk, inuk) = (&vd.imuk, &vd.inuk);
    let v = if nra == 0 {
        /* Purpose: VEPS for an eps part with no rows (all nu(k) = 0).
         * Rationale: MC03NY returns without writing VEPS when NRA = 0, so the Fortran
         * reads uninitialised workspace; the pencil is then 0-by-NCA and its basis is the
         * unit-vector layout MC03NY builds before its update loops, used here.
         * Reference: plans/20261218_173616_complete-slicot-port.md */
        let ncv: usize = imuk.iter().enumerate().map(|(i, &m)| (i + 1) * m).sum();
        let mut v = Mat::<f64>::zeros(nca, ncv);
        let (mut wr, mut wc) = (0, 0);
        for (i, &m) in imuk.iter().enumerate() {
            for d in 0..m {
                v[(wr + d, wc + d)] = 1.0;
            }
            wr += m;
            wc += (i + 1) * m;
        }
        v
    } else {
        mc03ny(a.as_mut().submatrix_mut(0, 0, nra, nca), e.as_mut().submatrix_mut(0, 0, nra, nca), imuk, inuk)?
    };
    // gam, column offsets (Fortran IWORK(1:NBLCKS)) and partial sums of mu
    // (Fortran IWORK(TAIL:)).
    let mut gam = vec![0usize; nblcks];
    let mut off = vec![0usize; nblcks];
    let mut tail = vec![0usize; nblcks];
    let mut ncv = imuk[0] - inuk[0];
    gam[0] = ncv;
    tail[0] = imuk[0];
    for i in 1..nblcks {
        let idiff = imuk[i] - inuk[i];
        gam[i] = idiff;
        off[i] = ncv;
        ncv += (i + 1) * idiff;
        tail[i] = tail[i - 1] + imuk[i];
    }
    let mut nullsp = Mat::<f64>::zeros(np, ncv);
    let zb = z.as_ref().subrows(h, np);
    let mut vc1 = 0;
    for i in 0..nblcks {
        let mut vr2 = tail[i];
        for j in 0..=i {
            dgemm(
                Trans::No,
                Trans::No,
                1.0,
                zb.subcols(0, vr2),
                v.as_ref().submatrix(0, vc1, vr2, gam[i]),
                0.0,
                nullsp.as_mut().subcols_mut(vc1, gam[i]),
            );
            vc1 += gam[i];
            vr2 -= imuk[i - j];
        }
    }
    let nk: usize = gam.iter().sum();
    let mut ker = Vec::with_capacity(nblcks);
    let mut sgamk = 0;
    for k in 0..nblcks {
        let mut kk = Mat::<f64>::zeros(np, nk);
        let mut ifir = sgamk;
        for j in k..nblcks {
            let c = off[j] + k * gam[j];
            kk.as_mut().subcols_mut(ifir, gam[j]).copy_from(nullsp.as_ref().subcols(c, gam[j]));
            ifir += gam[j];
        }
        ker.push(kk);
        sgamk += gam[k];
    }
    Ok(Mc03nd { dk, gam, nullsp, ker })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn nullspace_annihilated() {
        // P(s) = [1 s 0; 0 1 s] (degree 1): nullspace spanned by (s^2, -s, 1).
        let p0 = mat![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let p1 = mat![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let r = mc03nd(2, 3, &[p0.as_ref(), p1.as_ref()], 0.0).unwrap();
        assert_eq!(r.dk, 2);
        assert_eq!(r.gam.iter().sum::<usize>(), 1);
        // P(s) K(s) = 0 coefficientwise.
        let d = r.ker.len();
        for c in 0..=d {
            let mut acc = Mat::<f64>::zeros(2, 1);
            for (k, pk) in [p0.as_ref(), p1.as_ref()].iter().enumerate() {
                if c >= k && c - k < d {
                    acc += *pk * &r.ker[c - k];
                }
            }
            assert!(acc.norm_max() < 1e-13);
        }
        assert!(r.ker[d - 1].norm_max() > 0.1);
        assert!(mc03nd(2, 3, &[p0.as_ref()], 0.0).is_err());
    }
}
