//! AG08BY: reduce a descriptor pencil with E upper triangular to one with
//! Dr of full row rank and the same finite Smith zeros (SSS-AG08BY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dlaic1::{dlaic1, IcJob};
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::dlatzm::dlatzm;
use crate::la::dnrm2::dnrm2;
use crate::la::dorm2r::dorm2r;
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::idamax::idamax;
use crate::m::mb03::mb03oy;
use crate::types::{Side, Trans};
use faer::{Col, ColRef, Mat, MatMut};

/// Structural invariants returned by [`ag08by`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ag08byResult {
    /// Order NR of the reduced Ar and Er.
    pub nr: usize,
    /// Rank PR of the reduced Dr (rows of Cr and Dr).
    pub pr: usize,
    /// Number of infinite zeros (0 when `first` is false).
    pub ninfz: usize,
    /// Maximal multiplicity of infinite zeros (0 when `first` is false).
    pub dinfz: usize,
    /// Maximal dimension of left elementary Kronecker blocks.
    pub nkronl: usize,
    /// `infz[i-1]`: number of infinite zeros of degree i, i = 1..=dinfz.
    pub infz: Vec<usize>,
    /// `kronl[i-1]`: number of left Kronecker blocks of size i-by-(i-1), i = 1..=nkronl.
    pub kronl: Vec<usize>,
}

/// AG08BY: `abcd` is the (N+P)-by-(M+N) compound matrix `[B A; D C]` and `e`
/// the N-by-N upper triangular nonsingular E (N = `e.nrows()`). On exit the
/// leading (NR+PR)-by-(M+NR) part of `abcd` holds `[Br Ar; Dr Cr]` and the
/// leading NR-by-NR part of `e` holds Er. `first = false` means D already has
/// full column rank with its last M rows upper triangular (requires M <= P).
/// `tol <= 0` selects the default `(N+P)*(N+M)*EPS`; `tol <= 1`, `svlmax >= 0`.
///
/// Purpose: Port of SLICOT AG08BY, the reduction step of the AG08BD zero computation.
/// Rationale: Rotations, Householder steps and incremental condition estimation follow the Fortran, so ranks and reduced matrices match it.
/// Reference: Req: SSS-AG08BY, plans/20261218_173616_complete-slicot-port.md
pub fn ag08by(
    first: bool,
    svlmax: f64,
    mut abcd: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    tol: f64,
) -> Result<Ag08byResult> {
    let n = e.nrows();
    if e.ncols() != n || abcd.nrows() < n || abcd.ncols() < n {
        return Err(Error::IllegalArgument("N"));
    }
    let m = abcd.ncols() - n;
    let p = abcd.nrows() - n;
    if !first && m > p {
        return Err(Error::IllegalArgument("M"));
    }
    if svlmax < 0.0 {
        return Err(Error::IllegalArgument("SVLMAX"));
    }
    if tol > 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    let (pn, mn) = (p + n, m + n);
    let mut res = Ag08byResult { nr: n, pr: p, ninfz: 0, dinfz: 0, nkronl: 0, infz: vec![], kronl: vec![] };
    if p == 0 {
        return Ok(res);
    }
    if n == 0 && m == 0 {
        res.pr = 0;
        res.nkronl = 1;
        res.kronl = vec![p];
        return Ok(res);
    }
    let rcond = if tol <= 0.0 { (pn * mn) as f64 * EPS } else { tol };
    let cap = pn + 2;
    let mut infz = vec![0usize; cap];
    let mut kronl = vec![0usize; cap];

    // 1-based accessors keep the Fortran index arithmetic readable.
    macro_rules! ab { ($i:expr, $j:expr) => { abcd[($i - 1, $j - 1)] }; }
    macro_rules! ee { ($i:expr, $j:expr) => { e[($i - 1, $j - 1)] }; }

    let mut sigma = if first { 0 } else { m };
    let mut ro = p - sigma;
    let mp1 = m + 1;
    let mut mui = 0usize;
    let mut muim1 = 0usize;
    let mut nblcks = 0usize;
    let mut nr = n;
    let mut pr = p;
    let mut vn1 = vec![0.0; p];
    let mut vn2 = vec![0.0; p];
    let mut xmin = vec![0.0; p + 1];
    let mut xmax = vec![0.0; p + 1];

    'outer: while pr != 0 {
        let mut ro1 = ro;
        let mnr = m + nr;
        if m > 0 {
            // Compress the first SIGMA columns of D without pivoting.
            let mut irow = nr;
            for icol in 1..=sigma {
                irow += 1;
                let mut alpha = ab!(irow, icol);
                let t = dlarfg(&mut alpha, abcd.as_mut().col_mut(icol - 1).subrows_mut(irow, ro));
                ab!(irow, icol) = alpha;
                let v: Col<f64> = abcd.as_ref().col(icol - 1).subrows(irow, ro).to_owned();
                let (top, bot) = abcd.as_mut().split_at_row_mut(irow);
                let c1 = top.submatrix_mut(irow - 1, icol, 1, mnr - icol);
                let c2 = bot.submatrix_mut(0, icol, ro, mnr - icol);
                dlatzm(Side::Left, v.as_ref(), t, c1, c2);
                for i in irow + 1..=irow + pr - icol {
                    ab!(i, icol) = 0.0;
                }
            }
            if first {
                // Householder QR with column pivoting on the remaining part of D.
                let irow = (nr + sigma + 1).min(pn);
                let icol = (sigma + 1).min(m);
                let ncl = m - sigma;
                let qr = mb03oy(abcd.as_mut().submatrix_mut(irow - 1, icol - 1, ro1, ncl), rcond, svlmax)?;
                let rank = qr.rank;
                // DLAPMT (forward) on B and the upper part of D.
                let old: Mat<f64> = abcd.as_ref().submatrix(0, icol - 1, nr + sigma, ncl).to_owned();
                for (jj, &k) in qr.jpvt.iter().enumerate() {
                    for i in 0..nr + sigma {
                        abcd[(i, icol - 1 + jj)] = old[(i, k)];
                    }
                }
                if rank > 0 {
                    let qa: Mat<f64> = abcd.as_ref().submatrix(irow - 1, icol - 1, ro1, rank).to_owned();
                    dorm2r(
                        Side::Left,
                        Trans::Yes,
                        qa.as_ref(),
                        &qr.tau[..rank],
                        abcd.as_mut().submatrix_mut(irow - 1, m, ro1, nr),
                    );
                    // DLASET 'Lower' on the (RO1-1)-by-min(RO1-1,RANK) block below row IROW.
                    let r0 = (irow + 1).min(pn);
                    for j in 0..rank.min(ro1.saturating_sub(1)) {
                        for i in j..ro1 - 1 {
                            ab!(r0 + i, icol + j) = 0.0;
                        }
                    }
                    ro1 -= rank;
                }
            }
            if ro1 == 0 {
                break 'outer;
            }
        }
        sigma = pr - ro1;
        nblcks += 1;
        let taui = ro1;
        let mut rank = 0usize;
        // Zero state dimension: RANK = 0, so PR becomes SIGMA below.
        if nr != 0 {
            // RQ decomposition with row pivoting on the current C, keeping E upper triangular.
            let irc = nr + sigma;
            let mut n1 = nr;
            if taui > 1 {
                for i in 1..=taui {
                    vn1[i - 1] = dnrm2(abcd.as_ref().row(irc + i - 1).subcols(m, nr).transpose());
                    vn2[i - 1] = vn1[i - 1];
                }
            }
            let mntau = taui.min(nr);
            let ilast = nr + pr;
            let jlast = m + nr;
            let mut irow = ilast;
            let mut icol = jlast;
            let mut i = taui;
            let (mut smax, mut smin) = (0.0f64, 0.0f64);
            while rank < mntau {
                let mn1 = m + n1;
                if i != 1 {
                    let j = idamax(ColRef::from_slice(&vn1[..i])) + 1;
                    if j != i {
                        vn1[j - 1] = vn1[i - 1];
                        vn2[j - 1] = vn2[i - 1];
                        for c in mp1..mp1 + n1 {
                            let t = ab!(irow, c);
                            ab!(irow, c) = ab!(irc + j, c);
                            ab!(irc + j, c) = t;
                        }
                    }
                }
                for k in 1..n1 {
                    let j = m + k;
                    let (c, s, r) = dlartg(ab!(irow, j + 1), ab!(irow, j));
                    ab!(irow, j + 1) = r;
                    ab!(irow, j) = 0.0;
                    drot_cols(abcd.as_mut(), j, j - 1, 0..irow - 1, c, s);
                    drot_cols(e.as_mut(), k, k - 1, 0..k + 1, c, s);
                    let (c, s, r) = dlartg(ee!(k, k), ee!(k + 1, k));
                    ee!(k, k) = r;
                    ee!(k + 1, k) = 0.0;
                    drot_rows(e.as_mut(), k - 1, k, k..n1, c, s);
                    drot_rows(abcd.as_mut(), k - 1, k, 0..mn1, c, s);
                }
                let (smaxpr, sminpr, s1, c1, s2, c2);
                if rank == 0 {
                    smax = ab!(ilast, jlast).abs();
                    if smax == 0.0 {
                        break;
                    }
                    smin = smax;
                    smaxpr = smax;
                    sminpr = smin;
                    (s1, c1, s2, c2) = (0.0, 1.0, 0.0, 1.0);
                } else {
                    let w: Col<f64> = abcd.as_ref().row(ilast - rank - 1).subcols(jlast - rank, rank).transpose().to_owned();
                    let gamma = ab!(ilast - rank, jlast - rank);
                    let (a, b, c) = dlaic1(IcJob::Smallest, ColRef::from_slice(&xmin[..rank]), smin, w.as_ref(), gamma);
                    (sminpr, s1, c1) = (a, b, c);
                    let (a, b, c) = dlaic1(IcJob::Largest, ColRef::from_slice(&xmax[..rank]), smax, w.as_ref(), gamma);
                    (smaxpr, s2, c2) = (a, b, c);
                }
                if !(svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr) {
                    break;
                }
                if n1 == 0 {
                    rank += 1;
                    break;
                }
                if n1 > 1 && i > 2 {
                    for j in 1..i {
                        if vn1[j - 1] != 0.0 {
                            let t = (1.0 - (ab!(irc + j, icol).abs() / vn1[j - 1]).powi(2)).max(0.0);
                            let tt = 1.0 + 0.05 * t * (vn1[j - 1] / vn2[j - 1]).powi(2);
                            if tt != 1.0 {
                                vn1[j - 1] *= t.sqrt();
                            } else {
                                vn1[j - 1] =
                                    dnrm2(abcd.as_ref().row(irc + j - 1).subcols(m, n1 - 1).transpose());
                                vn2[j - 1] = vn1[j - 1];
                            }
                        }
                    }
                }
                for j in 0..rank {
                    xmin[j] *= s1;
                    xmax[j] *= s2;
                }
                xmin[rank] = c1;
                xmax[rank] = c2;
                smin = sminpr;
                smax = smaxpr;
                rank += 1;
                icol -= 1;
                irow -= 1;
                n1 -= 1;
                i -= 1;
            }
        }
        mui = rank;
        nr -= mui;
        pr = sigma + mui;
        kronl[nblcks - 1] = taui - mui;
        if first && nblcks > 1 {
            infz[nblcks - 2] = muim1 - taui;
        }
        muim1 = mui;
        ro = mui;
        if mui == 0 {
            break;
        }
    }

    if first {
        let mut dinfz = if mui == 0 {
            nblcks.saturating_sub(1)
        } else {
            infz[nblcks - 1] = mui;
            nblcks
        };
        while dinfz > 0 && infz[dinfz - 1] == 0 {
            dinfz -= 1;
        }
        res.ninfz = (1..=dinfz).map(|i| infz[i - 1] * i).sum();
        res.dinfz = dinfz;
        infz.truncate(dinfz);
        res.infz = infz;
    }
    let mut nkronl = nblcks;
    while nkronl > 0 && kronl[nkronl - 1] == 0 {
        nkronl -= 1;
    }
    kronl.truncate(nkronl);
    res.nkronl = nkronl;
    res.kronl = kronl;
    res.nr = nr;
    res.pr = pr;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order_lag_has_one_infinite_zero() {
        // B = 2, A = -1, D = 0, C = 3, E = 1: transfer 6/(s+1).
        let mut abcd = mat![[2.0, -1.0], [0.0, 3.0]];
        let mut e = mat![[1.0]];
        let r = ag08by(true, 4.0, abcd.as_mut(), e.as_mut(), 0.0).unwrap();
        assert_eq!((r.nr, r.pr, r.ninfz, r.dinfz, r.nkronl), (0, 1, 1, 1, 0));
        assert_eq!(r.infz, vec![1]);
    }

    #[test]
    fn invertible_d_keeps_the_state() {
        let mut abcd = mat![[1.0, 0.5, 0.0], [0.0, 0.0, -2.0], [1.0, 1.0, 1.0]];
        let mut e = mat![[1.0, 0.0], [0.0, 1.0]];
        let r = ag08by(true, 3.0, abcd.as_mut(), e.as_mut(), 0.0).unwrap();
        assert_eq!((r.nr, r.pr, r.ninfz, r.dinfz, r.nkronl), (2, 1, 0, 0, 0));
    }

    #[test]
    fn zero_d_and_c_gives_left_kronecker_block() {
        // N = 1, M = 1, P = 1, C = 0, D = 0: one 1-by-0 left Kronecker block.
        let mut abcd = mat![[1.0, -1.0], [0.0, 0.0]];
        let mut e = mat![[1.0]];
        let r = ag08by(true, 1.0, abcd.as_mut(), e.as_mut(), 0.0).unwrap();
        assert_eq!((r.nr, r.pr, r.nkronl), (1, 0, 1));
        assert_eq!(r.kronl, vec![1]);
    }

    #[test]
    fn quick_returns_and_bad_args() {
        let mut abcd = Mat::<f64>::zeros(2, 0);
        let mut e = Mat::<f64>::zeros(0, 0);
        let r = ag08by(true, 0.0, abcd.as_mut(), e.as_mut(), 0.0).unwrap();
        assert_eq!((r.pr, r.nkronl, r.kronl.clone()), (0, 1, vec![2]));
        let mut abcd = Mat::<f64>::zeros(1, 2);
        let mut e = Mat::<f64>::identity(1, 1);
        assert_eq!(ag08by(true, 0.0, abcd.as_mut(), e.as_mut(), 2.0), Err(Error::IllegalArgument("TOL")));
        assert_eq!(ag08by(true, -1.0, abcd.as_mut(), e.as_mut(), 0.0), Err(Error::IllegalArgument("SVLMAX")));
    }
}
