//! MB03PD: RQ factorization with row pivoting and rank estimation from the
//! trailing triangle of R (SSS-MB03PD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlaic1::{dlaic1, IcJob};
use crate::m::mb04::mb04gd;
use faer::{Col, MatMut};

/// Result of [`mb03pd`].
#[derive(Debug, Clone, PartialEq)]
pub struct RankRq {
    /// Effective rank: order of the trailing triangle R22.
    pub rank: usize,
    /// Estimates: largest and smallest singular value of R22, and the
    /// smallest singular value of the next larger trailing triangle.
    pub sval: [f64; 3],
    /// Reflector factors (length `min(M, N)`) when the factorization was
    /// performed; empty otherwise.
    pub tau: Vec<f64>,
}

/// Purpose: estimate the rank of `A` from `P * A = R * Q`, growing the
/// trailing triangle of R while its estimated condition stays below `1/rcond`.
/// `jpvt = Some(p)` (JOBRQ = 'R') factors `a` first with MB04GD (`p` as in
/// MB04GD, length M, 0-based on exit); `None` (JOBRQ = 'N') assumes `a`
/// already holds R, and only R is referenced.
/// Reference: Req: SSS-MB03PD, plans/20261218_173616_complete-slicot-port.md
pub fn mb03pd(mut a: MatMut<'_, f64>, jpvt: Option<&mut [usize]>, rcond: f64, svlmax: f64) -> Result<RankRq> {
    let (m, n) = a.shape();
    if rcond < 0.0 {
        return Err(Error::IllegalArgument("RCOND"));
    }
    if svlmax < 0.0 {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    let mn = m.min(n);
    if mn == 0 {
        return Ok(RankRq { rank: 0, sval: [0.0; 3], tau: Vec::new() });
    }
    let tau = match jpvt {
        Some(p) => mb04gd(a.as_mut(), p)?,
        None => Vec::new(),
    };
    let a = a.as_ref();
    let mut smax = a[(m - 1, n - 1)].abs();
    if smax == 0.0 || svlmax * rcond > smax {
        return Ok(RankRq { rank: 0, sval: [smax, 0.0, 0.0], tau });
    }
    // Approximate singular vectors grow at the front, as DWORK(ISMIN) does.
    let mut xmin = vec![1.0];
    let mut xmax = vec![1.0];
    let mut rank = 1;
    let mut smin = smax;
    let mut sminpr = smin;
    while rank < mn {
        let r = m - 1 - rank;
        let c = n - rank;
        let w: Col<f64> = Col::from_fn(rank, |j| a[(r, c + j)]);
        let gamma = a[(r, c - 1)];
        let (smnp, s1, c1) = dlaic1(IcJob::Smallest, faer::ColRef::from_slice(&xmin), smin, w.as_ref(), gamma);
        let (smaxpr, s2, c2) = dlaic1(IcJob::Largest, faer::ColRef::from_slice(&xmax), smax, w.as_ref(), gamma);
        sminpr = smnp;
        if svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr {
            xmin.iter_mut().for_each(|x| *x *= s1);
            xmax.iter_mut().for_each(|x| *x *= s2);
            xmin.insert(0, c1);
            xmax.insert(0, c2);
            smin = sminpr;
            smax = smaxpr;
            rank += 1;
        } else {
            break;
        }
    }
    Ok(RankRq { rank, sval: [smax, smin, sminpr], tau })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn rank_of_rank_deficient_matrix() {
        let mut a = mat![[1.0, 2.0], [2.0, 4.0], [0.0, 1.0]];
        let mut p = [0usize; 3];
        let r = mb03pd(a.as_mut(), Some(&mut p), 1e-12, 0.0).unwrap();
        assert_eq!(r.rank, 2);
        assert_eq!(r.tau.len(), 2);
        let mut b = mat![[1.0, 2.0], [2.0, 4.0]];
        let mut p = [0usize; 2];
        assert_eq!(mb03pd(b.as_mut(), Some(&mut p), 1e-12, 0.0).unwrap().rank, 1);
    }

    #[test]
    fn given_triangle_and_errors() {
        let mut r = mat![[3.0, 1.0], [0.0, 2.0]];
        let res = mb03pd(r.as_mut(), None, 1e-10, 0.0).unwrap();
        assert_eq!(res.rank, 2);
        // DLAIC1 estimates bracket the true extreme singular values 3.2566 and 1.8424.
        assert!(res.sval[0] >= 3.0 && res.sval[0] <= 3.2567);
        assert!(res.sval[1] >= 1.8423 && res.sval[1] <= 2.0);
        assert!(mb03pd(r.as_mut(), None, -1.0, 0.0).is_err());
        let mut z = faer::Mat::<f64>::zeros(0, 3);
        assert_eq!(mb03pd(z.as_mut(), None, 0.0, 0.0).unwrap().rank, 0);
    }
}
