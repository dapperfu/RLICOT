//! MB04XD: basis of the left and/or right singular subspace belonging to the
//! smallest singular values of a general matrix (SSS-MB04XD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dgebrd::dgebrd;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlartg::dlartg;
use crate::la::dlasr::{dlasr, Direct, Pivot};
use crate::m::mb04::{mb04xy, mb04yd, JobQz, JobUv};
use crate::types::{Part, Side};
use faer::{Mat, MatMut};

/// Output of [`mb04xd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mb04xd {
    /// Number of singular values of A greater than `theta`.
    pub rank: usize,
    /// The bound (computed when a rank was given; else the input).
    pub theta: f64,
    /// 1 when the requested rank was lowered because of coinciding singular values.
    pub iwarn: i32,
}

/// Fortran ILAENV(6, 'DGESVD', ...): the QR-first crossover INT(REAL(MIN(M,N))*1.6E0).
fn crossover(m: usize, n: usize) -> usize {
    ((m.min(n) as f32) * 1.6f32) as usize
}

/// MB04XD: for the m x n `a`, compute (with `jobu`/`jobv`) bases of the left
/// (`u`, m x m for `All` when m > n, else m x min(m,n)) and right (`v`, n x n
/// for `All` when m < n, else n x min(m,n)) singular subspaces belonging to
/// the singular values `<= theta`, or to the p - `rank` smallest ones when
/// `rank = Some(r)`. The columns `i` of `u`, `v` with `inul[i]` (length
/// max(m, n)) form the bases. `q` (length >= 2 min(m,n) - 1) receives the
/// partially diagonalized bidiagonal: diagonal in `q[..p]`, superdiagonal in
/// `q[p..]`. `a` is overwritten.
///
/// Purpose: Port of SLICOT MB04XD.
/// Rationale: Faithful port: optional DGEQRF, DGEBRD, DLARTG sweep for m < n,
/// MB04YD, MB04XY back-transformation.
/// Constraints: Errors: `IllegalArgument` for a rank > min(m,n), for no rank with
/// `theta < 0`, or wrongly sized arrays; `Computation { info: 1 }` when MB04YD
/// does not converge. The initial QR factorization is only used for m >= n
/// (the Fortran's m = 1 < n path is broken). DGEQRF/DGEBRD are the unblocked LAPACK paths, which the
/// reference LAPACK also takes for min(m, n) <= 128.
/// Reference: Req: SSS-MB04XD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb04xd(
    jobu: JobUv,
    jobv: JobUv,
    rank: Option<usize>,
    theta: f64,
    mut a: MatMut<'_, f64>,
    mut u: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
    q: &mut [f64],
    inul: &mut [bool],
    tol: f64,
    reltol: f64,
) -> Result<Mb04xd> {
    let (m, n) = a.shape();
    let p = m.min(n);
    let k = m.max(n);
    let wantu = jobu != JobUv::None;
    let wantv = jobv != JobUv::None;
    let all = (jobu == JobUv::All && m > n) || (jobv == JobUv::All && m < n);
    // The Fortran also takes the QR path for m = 1 < n (ILAENV gives 1), where
    // its zeroing loop runs past row m and corrupts A; the port requires m >= n.
    let qr = m >= crossover(m, n) && m >= n;
    if rank.is_some_and(|r| r > p) {
        return Err(Error::IllegalArgument("RANK"));
    }
    if rank.is_none() && theta < 0.0 {
        return Err(Error::IllegalArgument("THETA"));
    }
    let ju = if all { m } else { p };
    let jv = if all { n } else { p };
    if wantu && (u.nrows() != m || u.ncols() < ju) {
        return Err(Error::IllegalArgument("U"));
    }
    if wantv && (v.nrows() != n || v.ncols() < jv) {
        return Err(Error::IllegalArgument("V"));
    }
    if q.len() < (2 * p).saturating_sub(1) || inul.len() < k {
        return Err(Error::IllegalArgument("Q or INUL"));
    }
    if p == 0 {
        return Ok(Mb04xd { rank: 0, theta: if rank.is_some() { 0.0 } else { theta }, iwarn: 0 });
    }
    for (i, b) in inul[..k].iter_mut().enumerate() {
        *b = all && !qr && i >= p;
    }
    // Optional QR factorization first; keep the reflectors of Q when U is wanted.
    let mut qrt: Option<(Vec<f64>, Mat<f64>)> = None;
    let ma = if qr {
        let tau = dgeqrf(a.as_mut());
        if wantu {
            qrt = Some((tau, a.as_ref().to_owned()));
        }
        for j in 0..n.saturating_sub(1) {
            for i in j + 1..n {
                a[(i, j)] = 0.0;
            }
        }
        n
    } else {
        m
    };
    let brd = dgebrd(a.as_mut().subrows_mut(0, ma));
    q[..p].copy_from_slice(&brd.d);
    q[p..2 * p - 1].copy_from_slice(&brd.e);
    if wantu {
        dlaset(Part::Full, 0.0, 1.0, u.as_mut().subcols_mut(0, ju));
    }
    if wantv {
        dlaset(Part::Full, 0.0, 1.0, v.as_mut().subcols_mut(0, jv));
    }
    // Lower bidiagonal (m < n): rotate to upper bidiagonal from the left.
    if m < n {
        let mut cs = vec![0.0; p - 1];
        let mut sn = vec![0.0; p - 1];
        for i in 0..p - 1 {
            let (c, s, r) = dlartg(q[i], q[p + i]);
            q[i] = r;
            q[p + i] = s * q[i + 1];
            q[i + 1] *= c;
            cs[i] = c;
            sn[i] = s;
        }
        if wantu {
            dlasr(Side::Right, Pivot::Variable, Direct::Forward, &cs, &sn, u.as_mut().subcols_mut(0, ju));
        }
    }
    let (qd, qe) = q.split_at_mut(p);
    let jobuy = if wantu { JobQz::Update } else { JobQz::None };
    let jobvy = if wantv { JobQz::Update } else { JobQz::None };
    let yd = mb04yd(jobuy, jobvy, m, n, rank, theta, qd, &mut qe[..p - 1], u.as_mut(), v.as_mut(), inul, tol, reltol)?;
    {
        let ux = if wantu { u.as_mut().subrows_mut(0, ma) } else { u.as_mut() };
        mb04xy(jobu, jobv, a.as_ref().subrows(0, ma), &brd.tauq, &brd.taup, ux, v.as_mut(), inul)?;
    }
    if let Some((tau, h)) = qrt {
        if all {
            for b in &mut inul[p..m] {
                *b = true;
            }
        }
        for j in 0..n.saturating_sub(1) {
            for i in j + 1..n {
                a[(i, j)] = h[(i, j)];
            }
        }
        let mut dummy = Mat::<f64>::zeros(0, 0);
        mb04xy(jobu, JobUv::None, a.as_ref(), &tau, &tau, u.as_mut(), dummy.as_mut(), inul)?;
    }
    Ok(Mb04xd { rank: yd.rank, theta: yd.theta, iwarn: yd.iwarn })
}
