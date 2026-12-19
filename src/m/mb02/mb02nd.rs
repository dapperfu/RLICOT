//! MB02ND: total least squares solution by the partial singular value
//! decomposition (TLS / PTLS, SSS-MB02ND).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlaset, PRECISION};
use crate::la::dgebrd::dgebrd;
use crate::la::dgeqrf::dgeqrf;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlantr::dlantr;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::m::mb04::{mb04yd, JobQz};
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Col, Mat, MatMut};

/// Output of [`mb02nd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mb02nd {
    /// Rank of the TLS approximation [A+DA | B+DB].
    pub rank: usize,
    /// The bound on the singular values (computed when a rank was given or the rank was lowered).
    pub theta: f64,
    /// Reciprocal condition number of the matrix F (Fortran DWORK(2)); 1 when no solution was needed.
    pub rcond: f64,
    /// 0 none; 1 the rank was lowered because of coinciding singular values; 2 the rank was lowered because F was (numerically) singular.
    pub iwarn: i32,
}

/// Fortran ILAENV(6, 'DGESVD', ...): the QR-first crossover INT(REAL(MIN(M,N))*1.6E0).
fn crossover(m: usize, n: usize) -> usize {
    ((m.min(n) as f32) * 1.6f32) as usize
}

/// MB02ND: solve the total least squares problem `(A + DA) X = B + DB` for the
/// m x n `A` and m x l `B` given as `c = [A | B]`, which must have
/// max(m, n + l) rows (rows below m are workspace) and n + l columns.
/// The rank of the approximation is `rank = Some(r)` (r <= min(m, n)) or
/// follows from the bound `theta >= 0` when `rank = None`. On exit `x` (n x l)
/// holds the solution, the first n + l rows of `c` hold the right singular
/// vectors, of which the columns `j` with `inul[j]` (length n + l) span the
/// right singular subspace, and `q` (length >= 2 min(m, n + l) - 1) holds the
/// partially diagonalized bidiagonal (diagonal, then superdiagonal).
///
/// Purpose: Port of SLICOT MB02ND.
/// Rationale: Faithful port of the Fortran path taken with the minimal
/// workspace (SUFWRK false): the right singular vectors are transformed one
/// Householder reflector at a time and F is reduced by DLARFG row by row.
/// The large-workspace path (DORMBR, DGERQF, DORMRQ) gives the same X up to rounding.
/// Constraints: Errors: `IllegalArgument` for bad sizes, a rank > min(m, n) or
/// no rank with `theta < 0` (also when the rank, lowered by l, would become
/// negative); `Computation { info: 1 }` when MB04YD does not converge;
/// `Computation { info: 2 }` when fewer than l singular values coincide with
/// the bound (the problem has no TLS solution of that form).
/// Reference: Req: SSS-MB02ND, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb02nd(
    m: usize,
    l: usize,
    rank: Option<usize>,
    theta: f64,
    mut c: MatMut<'_, f64>,
    mut x: MatMut<'_, f64>,
    q: &mut [f64],
    inul: &mut [bool],
    tol: f64,
    reltol: f64,
) -> Result<Mb02nd> {
    let nl = c.ncols();
    if l > nl {
        return Err(Error::IllegalArgument("L"));
    }
    let n = nl - l;
    let k = m.max(nl);
    let p = m.min(nl);
    if rank.is_some_and(|r| r > m.min(n)) {
        return Err(Error::IllegalArgument("RANK"));
    }
    if rank.is_none() && theta < 0.0 {
        return Err(Error::IllegalArgument("THETA"));
    }
    if c.nrows() != k {
        return Err(Error::IllegalArgument("C"));
    }
    if x.nrows() != n || x.ncols() != l {
        return Err(Error::IllegalArgument("X"));
    }
    if q.len() < (2 * p).saturating_sub(1) || inul.len() < nl {
        return Err(Error::IllegalArgument("Q or INUL"));
    }
    let theta0 = if rank.is_some() { 0.0 } else { theta };
    if p == 0 {
        if m == 0 {
            dlaset(Part::Full, 0.0, 1.0, c.as_mut());
            x.fill(0.0);
            inul[..nl].fill(true);
        }
        return Ok(Mb02nd { rank: 0, theta: theta0, rcond: 1.0, iwarn: 0 });
    }
    let eps = PRECISION;
    for (i, b) in inul[..nl].iter_mut().enumerate() {
        *b = i >= p;
    }
    let mut bwork = vec![false; nl];
    // Optional QR factorization of C first.
    let mnl = if m >= nl.max(crossover(m, nl)) {
        dgeqrf(c.as_mut());
        for j in 0..nl.saturating_sub(1) {
            for i in j + 1..nl {
                c[(i, j)] = 0.0;
            }
        }
        nl
    } else {
        m
    };
    let brd = dgebrd(c.as_mut().subrows_mut(0, mnl));
    q[..p].copy_from_slice(&brd.d);
    q[p..2 * p - 1].copy_from_slice(&brd.e);
    // Lower bidiagonal (m < n + l): rotate to upper bidiagonal from the left.
    let ioff = if m < nl {
        for i in 0..p - 1 {
            let (cs, sn, r) = dlartg(q[i], q[p + i]);
            q[i] = r;
            q[p + i] = sn * q[i + 1];
            q[i + 1] *= cs;
        }
        0
    } else {
        1
    };
    let mc = nl - ioff;
    // Keep the reflectors of P (rows of the upper part) before C becomes V.
    let h: Mat<f64> = c.as_ref().subrows(0, p).to_owned();
    let taup = brd.taup;
    dlaset(Part::Full, 0.0, 1.0, c.as_mut().subrows_mut(0, nl));
    let mut iwarm = 0;
    let mut cur_rank = rank;
    let mut cur_theta = theta;
    let mut dummy = Mat::<f64>::zeros(0, 0);
    loop {
        let (qd, qe) = q.split_at_mut(p);
        let yd = mb04yd(
            JobQz::None,
            JobQz::Update,
            p,
            nl,
            cur_rank,
            cur_theta,
            qd,
            &mut qe[..p - 1],
            dummy.as_mut(),
            c.as_mut().subrows_mut(0, nl),
            inul,
            tol,
            reltol,
        )?;
        let rk = yd.rank;
        let theta_out = yd.theta;
        let iwarn = yd.iwarn.max(iwarm);
        let iwork: Vec<usize> = (0..nl).filter(|&i| inul[i]).collect();
        let mut kk = iwork.len();
        if kk < l {
            return Err(Error::Computation { info: 2, reason: "the multiplicity of the singular value at the bound is too small" });
        }
        let kf = kk;
        // Right singular vectors of C: apply P to the new subspace columns.
        for i in 0..nl {
            if inul[i] && !bwork[i] {
                for nj in (1..=p.min(mc)).rev() {
                    let j = mc - nj + 1;
                    let r0 = nj - 1 + ioff;
                    let v = Col::from_fn(j, |t| if t == 0 { 1.0 } else { h[(nj - 1, r0 + t)] });
                    dlarf(Side::Left, v.as_ref(), taup[nj - 1], c.as_mut().submatrix_mut(r0, i, j, 1));
                }
                bwork[i] = true;
            }
        }
        if rk.min(l) == 0 {
            return Ok(Mb02nd { rank: rk, theta: theta_out, rcond: 1.0, iwarn });
        }
        // Reduce the last l rows of the subspace basis to upper triangular F.
        let mut f = Mat::<f64>::zeros(l, l);
        let mut i = nl;
        while kk >= 1 && i > n {
            let mut w = Col::from_fn(kk, |j| c[(i - 1, iwork[j])]);
            let mut alpha = w[kk - 1];
            let temp = dlarfg(&mut alpha, w.as_mut().subrows_mut(0, kk - 1));
            c[(i - 1, iwork[kk - 1])] = alpha;
            if temp != 0.0 {
                for i1 in 0..i - 1 {
                    let mut inprod = c[(i1, iwork[kk - 1])];
                    for j in 0..kk - 1 {
                        inprod += w[j] * c[(i1, iwork[j])];
                    }
                    let hh = inprod * temp;
                    c[(i1, iwork[kk - 1])] -= hh;
                    for j in 0..kk - 1 {
                        let j1 = iwork[j];
                        c[(i1, j1)] -= w[j] * hh;
                        c[(i - 1, j1)] = 0.0;
                    }
                }
            }
            for r in 0..i - n {
                f[(r, i - n - 1)] = c[(n + r, iwork[kk - 1])];
            }
            kk -= 1;
            i -= 1;
        }
        let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, f.as_ref());
        for j in 0..l {
            let col = iwork[kf - l + j];
            for r in 0..n {
                x[(r, j)] = c[(r, col)];
            }
        }
        let fnorm = dlantr(Norm::One, Uplo::Upper, Diag::NonUnit, f.as_ref());
        let lower = if rcond <= eps * fnorm {
            Some(1)
        } else if fnorm <= eps * dlange(Norm::One, x.as_ref()) {
            Some(l)
        } else {
            None
        };
        match lower {
            None => {
                dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, -1.0, f.as_ref(), x.as_mut());
                return Ok(Mb02nd { rank: rk, theta: theta_out, rcond, iwarn });
            }
            Some(d) => {
                // F singular: lower the rank and repeat with the computed bound.
                iwarm = 2;
                cur_theta = -1.0;
                cur_rank = rk.checked_sub(d);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    /// An exactly consistent system A x = b has TLS solution x.
    #[test]
    fn consistent_system() {
        let a = mat![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0], [2.0, 2.0]];
        let xs = [0.7, -1.3];
        let mut c = Mat::<f64>::zeros(4, 3);
        for i in 0..4 {
            c[(i, 0)] = a[(i, 0)];
            c[(i, 1)] = a[(i, 1)];
            c[(i, 2)] = a[(i, 0)] * xs[0] + a[(i, 1)] * xs[1];
        }
        let mut x = Mat::<f64>::zeros(2, 1);
        let mut q = vec![0.0; 5];
        let mut inul = vec![false; 3];
        let o = mb02nd(4, 1, Some(2), 0.0, c.as_mut(), x.as_mut(), &mut q, &mut inul, 0.0, 0.0).unwrap();
        assert_eq!(o.rank, 2);
        assert!((x[(0, 0)] - xs[0]).abs() < 1e-12 && (x[(1, 0)] - xs[1]).abs() < 1e-12, "{x:?}");
    }
}
