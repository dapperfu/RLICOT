//! MB02MD: Total Least Squares solution by the SVD approach (SSS-MB02MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, dlaset, PRECISION, SAFE_MIN};
use crate::la::dgerqf::dgerqf;
use crate::la::dlange::{dlange, Norm};
use crate::la::dlantr::dlantr;
use crate::la::dormrq::dormrq;
use crate::la::dtrcon::dtrcon;
use crate::la::dtrsm::dtrsm;
use crate::types::{Diag, Part, Side, Trans, Uplo};
use faer::{Mat, MatMut};

/// Which of RANK and TOL MB02MD computes (Fortran JOB = 'R', 'T', 'B', 'N').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsJob {
    /// Compute RANK only; TOL is the relative tolerance.
    Rank,
    /// Compute TOL only from sdev (passed as `tol`); RANK is given.
    Tol,
    /// Compute both; `tol` is sdev.
    Both,
    /// Compute neither.
    Neither,
}

/// Result of MB02MD.
#[derive(Debug, Clone)]
pub struct Mb02mdResult {
    /// Rank r of the TLS approximation [A+DA|B+DB] (possibly lowered).
    pub rank: usize,
    /// Singular values of C = [A|B], decreasing, length min(M, N+L).
    pub s: Vec<f64>,
    /// N-by-L TLS solution X.
    pub x: Mat<f64>,
    /// Reciprocal condition number of F (1 when F was not formed).
    pub rcond: f64,
    /// 0, or 1 (rank lowered for a multiple singular value), or 2 (F singular).
    pub iwarn: i32,
}

/// Purpose: Solve the TLS problem (A + DA) X = B + DB for C = [A|B] held in
/// the first `m` rows of `c` (max(m, n+l)-by-(n+l), l = `c.ncols() - n`).
/// Rationale: Follows the Fortran steps (SVD, rank by TOL, multiplicity test,
/// RQ reduction of V2 to [VH Y; 0 F], X F = -Y). On exit the leading
/// (n+l)-by-(n+l) part of `c` holds the right singular vectors V with V2
/// transformed as in the Fortran; singular vectors are those of faer's SVD,
/// so their signs may differ from LAPACK's while X, S and RCOND agree.
/// Assumptions: `rank` is used only for `TlsJob::Tol` and `TlsJob::Neither`.
/// Reference: Req: SSS-MB02MD, plans/20261218_173616_complete-slicot-port.md
pub fn mb02md(job: TlsJob, m: usize, n: usize, rank: usize, mut c: MatMut<'_, f64>, tol: f64) -> Result<Mb02mdResult> {
    let nl = c.ncols();
    if n > nl {
        return Err(Error::IllegalArgument("N"));
    }
    let l = nl - n;
    let k = m.max(nl);
    let p = m.min(n);
    let minmnl = m.min(nl);
    let crank = matches!(job, TlsJob::Rank | TlsJob::Both);
    let ctol = matches!(job, TlsJob::Tol | TlsJob::Both);
    if !crank && rank > p {
        return Err(Error::IllegalArgument("RANK"));
    }
    if c.nrows() != k {
        return Err(Error::IllegalArgument("C"));
    }
    if ctol && tol < 0.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let mut rank = if crank { p } else { rank };
    let mut out = Mb02mdResult { rank, s: Vec::new(), x: Mat::zeros(n, l), rcond: 1.0, iwarn: 0 };
    if minmnl == 0 {
        if m == 0 {
            dlaset(Part::Full, 0.0, 1.0, c.as_mut().subrows_mut(0, nl));
        }
        return Ok(out);
    }
    let svd = c
        .as_ref()
        .subrows(0, m)
        .svd()
        .map_err(|_| Error::Computation { info: 1, reason: "the SVD algorithm did not converge" })?;
    let sd = svd.S().column_vector();
    let s: Vec<f64> = (0..minmnl).map(|i| sd[i]).collect();
    dlacpy(Part::Full, svd.V(), c.as_mut().subrows_mut(0, nl));
    let (toltmp, smax) = if ctol {
        let t = (2.0 * k as f64).sqrt() * tol;
        (t, t)
    } else {
        let t = if tol <= 0.0 { PRECISION } else { tol };
        (t, (t * s[0]).max(SAFE_MIN))
    };
    if crank {
        while rank > 0 && s[rank - 1] <= smax {
            rank -= 1;
        }
    }
    out.s = s.clone();
    if l == 0 {
        out.rank = rank;
        return Ok(out);
    }
    loop {
        if rank < minmnl {
            while rank > 0 && 1.0 - (s[rank] / s[rank - 1]).powi(2) <= (toltmp / s[rank - 1]).powi(2) {
                rank -= 1;
                out.iwarn = 1;
            }
        }
        if rank == 0 {
            out.rank = 0;
            return Ok(out);
        }
        let q = nl - rank;
        let tau = dgerqf(c.as_mut().submatrix_mut(n, rank, l, q));
        let (top, bot) = c.as_mut().subrows_mut(0, nl).split_at_row_mut(n);
        dormrq(Side::Right, Trans::Yes, bot.as_ref().subcols(rank, q), &tau, top.subcols_mut(rank, q));
        dlaset(Part::Full, 0.0, 0.0, c.as_mut().submatrix_mut(n, rank, l, n - rank));
        if l > 1 {
            dlaset(Part::Lower, 0.0, 0.0, c.as_mut().submatrix_mut(n + 1, n, l - 1, l - 1));
        }
        let f = c.as_ref().submatrix(n, n, l, l);
        let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, f);
        let fnorm = dlantr(Norm::One, Uplo::Upper, Diag::NonUnit, f);
        if rcond <= toltmp * fnorm {
            rank -= 1;
            out.iwarn = 2;
        } else if fnorm <= toltmp * dlange(Norm::One, c.as_ref().submatrix(0, n, n, l)) {
            // The Fortran lets RANK go negative here; it then stops with X = 0.
            rank = rank.saturating_sub(l);
            out.iwarn = 2;
        } else {
            out.rcond = rcond;
            break;
        }
    }
    out.rank = rank;
    dlacpy(Part::Full, c.as_ref().submatrix(0, n, n, l), out.x.as_mut());
    dtrsm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, -1.0, c.as_ref().submatrix(n, n, l, l), out.x.as_mut());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exactly consistent system has X equal to the generating solution.
    #[test]
    fn consistent_system() {
        let a = Mat::from_fn(5, 2, |i, j| ((i + 1) * (j + 2)) as f64 + if i == j { 1.0 } else { 0.0 });
        let xt = [0.5, -1.25];
        let mut c = Mat::<f64>::zeros(5, 3);
        for i in 0..5 {
            c[(i, 0)] = a[(i, 0)];
            c[(i, 1)] = a[(i, 1)];
            c[(i, 2)] = a[(i, 0)] * xt[0] + a[(i, 1)] * xt[1];
        }
        let r = mb02md(TlsJob::Rank, 5, 2, 0, c.as_mut(), 0.0).unwrap();
        assert_eq!(r.rank, 2);
        assert_eq!(r.iwarn, 0);
        assert!((r.x[(0, 0)] - xt[0]).abs() < 1e-12 && (r.x[(1, 0)] - xt[1]).abs() < 1e-12);
        assert!(r.s[2] < 1e-12);
    }
}
