//! TG01HX: orthogonal reduction of a descriptor system pair (A1-lambda*E1, B1)
//! to the controllability staircase form (SSS-TG01HX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{dlacpy, dlaset, EPS};
use crate::la::dlaic1::{dlaic1, Extreme};
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::drot::drot;
use crate::la::level1::dswap;
use crate::types::{Part, Side};
use faer::{Col, Mat, MatMut};

/// How an orthogonal transformation is accumulated (Fortran COMPQ / COMPZ).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accumulate {
    /// 'N': not computed; the matrix is not referenced.
    No,
    /// 'U': the given orthogonal matrix Q1 is replaced by Q1*Q.
    Update,
    /// 'I': the matrix need not be set; it is replaced by Q.
    Init,
}

/// Result of [`tg01hx`].
#[derive(Debug, Clone, PartialEq)]
pub struct Tg01hx {
    /// NR: order of the controllable part (rows of Bc, order of Ac and Ec).
    pub nr: usize,
    /// NRBLCK: number of full row rank blocks of the staircase form.
    pub nrblck: usize,
    /// RTAU(1..NRBLCK): row dimensions of the blocks A(i,i-1).
    pub rtau: Vec<usize>,
}

/// Rotate rows `i` and `i+1` of `m` over columns `c0..m.ncols()`.
fn rot_rows(m: MatMut<'_, f64>, i: usize, c0: usize, c: f64, s: f64) {
    let nc = m.ncols() - c0;
    let (mut top, mut bot) = m.subcols_mut(c0, nc).split_at_row_mut(i + 1);
    drot(top.as_mut().row_mut(i).transpose_mut(), bot.as_mut().row_mut(0).transpose_mut(), c, s);
}

/// Rotate columns `i+1` (as x) and `i` (as y) of `m` over rows `0..nrow`.
fn rot_cols(m: MatMut<'_, f64>, i: usize, nrow: usize, c: f64, s: f64) {
    let (mut left, mut right) = m.subrows_mut(0, nrow).split_at_col_mut(i + 1);
    drot(right.as_mut().col_mut(0), left.as_mut().col_mut(i), c, s);
}

fn check_orth(acc: Accumulate, mat: &Option<MatMut<'_, f64>>, dim: usize, name: &'static str) -> Result<()> {
    match (acc, mat) {
        (Accumulate::No, _) => Ok(()),
        (_, Some(x)) if x.nrows() == dim && x.ncols() == dim => Ok(()),
        _ => Err(Error::IllegalArgument(name)),
    }
}

/// TG01HX: for the descriptor system (A-lambda*E, B, C) with L-by-N `a`, `e`,
/// L-by-M `b` and P-by-N `c`, where rows `n1..L` of A and E are zero in their
/// first `n1` columns and rows `n1..L` of B are zero, and E1 = E(0..n1,0..n1)
/// has `lbe` nonzero subdiagonals, reduce (A1-lambda*E1, B1) by orthogonal
/// Qc, Zc to the controllability staircase form, applying Qc' from the left to
/// A, E, B and Zc from the right to A, E, C. Qc and Zc are accumulated in `q`
/// (L-by-L) and `z` (N-by-N) according to `compq` and `compz`; with
/// [`Accumulate::No`] the matrix may be `None` and is not referenced.
/// `tol` is the rank-decision tolerance (`<= 0` selects `L*N*EPS`; must be `< 1`).
///
/// Purpose: Controllability staircase reduction used by the TG01 minimal-realization routines.
/// Rationale: Givens rotations keep E upper triangular while B is reduced, as in the Fortran.
/// Reference: Req: SSS-TG01HX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn tg01hx(
    compq: Accumulate,
    compz: Accumulate,
    n1: usize,
    lbe: usize,
    mut a: MatMut<'_, f64>,
    mut e: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    mut q: Option<MatMut<'_, f64>>,
    mut z: Option<MatMut<'_, f64>>,
    tol: f64,
) -> Result<Tg01hx> {
    let (l, n, m, p) = (a.nrows(), a.ncols(), b.ncols(), c.nrows());
    if n1 > l.min(n) {
        return Err(Error::IllegalArgument("N1"));
    }
    if lbe > n1.saturating_sub(1) {
        return Err(Error::IllegalArgument("LBE"));
    }
    if e.nrows() != l || e.ncols() != n {
        return Err(Error::IllegalArgument("E"));
    }
    if b.nrows() != l {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    check_orth(compq, &q, l, "Q")?;
    check_orth(compz, &z, n, "Z")?;
    if tol >= 1.0 {
        return Err(Error::IllegalArgument("TOL"));
    }
    if compq == Accumulate::No {
        q = None;
    }
    if compz == Accumulate::No {
        z = None;
    }
    if compq == Accumulate::Init {
        dlaset(Part::Full, 0.0, 1.0, q.as_mut().unwrap().as_mut());
    }
    if compz == Accumulate::Init {
        dlaset(Part::Full, 0.0, 1.0, z.as_mut().unwrap().as_mut());
    }
    let mut out = Tg01hx { nr: 0, nrblck: 0, rtau: Vec::new() };
    if m == 0 || n1 == 0 {
        return Ok(out);
    }

    let mut svlmax = b.as_ref().norm_l2().hypot(a.as_ref().norm_l2());
    let rcond = if tol > 0.0 { tol } else { (l * n) as f64 * EPS };
    if svlmax < rcond {
        svlmax = 1.0;
    }

    // Reduce E1 to upper triangular form.
    if lbe > 0 {
        for i in 0..n1 - 1 {
            let k = lbe.min(n1 - 1 - i) + 1;
            let mut alpha = e[(i, i)];
            let tau = dlarfg(&mut alpha, e.as_mut().col_mut(i).subrows_mut(i + 1, k - 1));
            let mut v = Col::<f64>::zeros(k);
            v[0] = 1.0;
            for t in 1..k {
                v[t] = e[(i + t, i)];
            }
            dlarf(Side::Left, v.as_ref(), tau, e.as_mut().submatrix_mut(i, i + 1, k, n - i - 1));
            dlarf(Side::Left, v.as_ref(), tau, a.as_mut().submatrix_mut(i, 0, k, n));
            dlarf(Side::Left, v.as_ref(), tau, b.as_mut().submatrix_mut(i, 0, k, m));
            if let Some(qm) = q.as_mut() {
                dlarf(Side::Right, v.as_ref(), tau, qm.as_mut().submatrix_mut(0, i, l, k));
            }
            e[(i, i)] = alpha;
        }
        for j in 0..n1 - 1 {
            for i in j + 1..n1 {
                e[(i, j)] = 0.0;
            }
        }
    }

    // Staircase reduction. Column norms (dw, dw2), the condition vectors
    // (xmin, xmax) and the pivot record (iwork, 1-based) follow the Fortran.
    let mut dw = vec![0.0; m];
    let mut dw2 = vec![0.0; m];
    let mut xmin = Col::<f64>::zeros(m);
    let mut xmax = Col::<f64>::zeros(m);
    let mut iwork = vec![0isize; m];
    let mut nr = 0usize;
    let mut nrblck = 0usize;
    let mut ic: isize = -(m as isize);
    let mut tauim1 = m;
    let mut nf = n1;
    let (mut smin, mut smax) = (0.0, 0.0);

    loop {
        nrblck += 1;
        let mut rank = 0usize;
        if nf > 0 {
            let icol = (ic + tauim1 as isize) as usize;
            if nr > 0 {
                let src = a.as_ref().submatrix(nr, ic as usize, nf, tauim1);
                dlacpy(Part::Full, src, b.as_mut().submatrix_mut(nr, 0, nf, tauim1));
            }
            if tauim1 > 1 {
                for j in 0..tauim1 {
                    dw[j] = b.as_ref().col(j).subrows(nr, nf).norm_l2();
                    dw2[j] = dw[j];
                    iwork[j] = j as isize + 1;
                }
            }
            let mn = nf.min(tauim1);
            while rank < mn {
                let j = rank;
                let irow = nr + rank;
                if j != tauim1 - 1 {
                    let mut k = j;
                    for t in j + 1..tauim1 {
                        if dw[t].abs() > dw[k].abs() {
                            k = t;
                        }
                    }
                    if k != j {
                        let (mut lft, mut rgt) = b.as_mut().subrows_mut(nr, nf).split_at_col_mut(k);
                        dswap(lft.as_mut().col_mut(j), rgt.as_mut().col_mut(0));
                        iwork.swap(j, k);
                        dw[k] = dw[j];
                        dw2[k] = dw2[j];
                    }
                }
                // Zero B(irow+1.., j) while keeping E upper triangular.
                for i in (irow..n1 - 1).rev() {
                    let (co, si, r) = dlartg(b[(i, j)], b[(i + 1, j)]);
                    b[(i, j)] = r;
                    b[(i + 1, j)] = 0.0;
                    rot_rows(e.as_mut(), i, i, co, si);
                    if j + 1 < tauim1 {
                        rot_rows(b.as_mut().subcols_mut(0, tauim1), i, j + 1, co, si);
                    }
                    rot_rows(a.as_mut(), i, icol, co, si);
                    if let Some(qm) = q.as_mut() {
                        let (mut lft, mut rgt) = qm.as_mut().split_at_col_mut(i + 1);
                        drot(lft.as_mut().col_mut(i), rgt.as_mut().col_mut(0), co, si);
                    }
                    let (co, si, r) = dlartg(e[(i + 1, i + 1)], e[(i + 1, i)]);
                    e[(i + 1, i + 1)] = r;
                    e[(i + 1, i)] = 0.0;
                    rot_cols(e.as_mut(), i, i + 1, co, si);
                    rot_cols(a.as_mut(), i, n1, co, si);
                    if let Some(zm) = z.as_mut() {
                        rot_cols(zm.as_mut(), i, n, co, si);
                    }
                    if p > 0 {
                        rot_cols(c.as_mut(), i, p, co, si);
                    }
                }
                let (sminpr, smaxpr, s1, s2, c1, c2);
                if rank == 0 {
                    smax = b[(nr, 0)].abs();
                    if smax == 0.0 {
                        break;
                    }
                    smin = smax;
                    (smaxpr, sminpr, s1, s2, c1, c2) = (smax, smin, 0.0, 0.0, 1.0, 1.0);
                } else {
                    let w = b.as_ref().col(j).subrows(nr, rank);
                    let gamma = b[(irow, j)];
                    (sminpr, s1, c1) = dlaic1(Extreme::Smallest, xmin.as_ref().subrows(0, rank), smin, w, gamma);
                    (smaxpr, s2, c2) = dlaic1(Extreme::Largest, xmax.as_ref().subrows(0, rank), smax, w, gamma);
                }
                if svlmax * rcond <= smaxpr && svlmax * rcond <= sminpr && smaxpr * rcond <= sminpr {
                    if irow == n1 - 1 {
                        rank += 1;
                        break;
                    }
                    for i in j + 1..tauim1 {
                        if dw[i] != 0.0 {
                            let t = (1.0 - (b[(irow, i)].abs() / dw[i]).powi(2)).max(0.0);
                            let tt = 1.0 + 0.05 * t * (dw[i] / dw2[i]).powi(2);
                            if tt != 1.0 {
                                dw[i] *= t.sqrt();
                            } else {
                                dw[i] = b.as_ref().col(i).subrows(irow + 1, nf - j - 1).norm_l2();
                                dw2[i] = dw[i];
                            }
                        }
                    }
                    for i in 0..rank {
                        xmin[i] *= s1;
                        xmax[i] *= s2;
                    }
                    xmin[rank] = c1;
                    xmax[rank] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank += 1;
                    continue;
                }
                if nr > 0 {
                    dlaset(Part::Full, 0.0, 0.0, b.as_mut().submatrix_mut(irow, j, n1 - irow, tauim1 - j));
                }
                break;
            }
        }
        if rank > 0 {
            out.rtau.push(rank);
            if tauim1 > 1 {
                for j in 0..tauim1 {
                    if iwork[j] > 0 {
                        let mut k = iwork[j];
                        iwork[j] = -k;
                        while k as usize != j + 1 {
                            let ku = k as usize - 1;
                            let (lo, hi) = (j.min(ku), j.max(ku));
                            let (mut lft, mut rgt) = b.as_mut().subrows_mut(nr, rank).split_at_col_mut(hi);
                            dswap(lft.as_mut().col_mut(lo), rgt.as_mut().col_mut(0));
                            iwork[ku] = -iwork[ku];
                            k = -iwork[ku];
                        }
                    }
                }
            }
        }
        if nr > 0 {
            let src = Mat::from_fn(nf, tauim1, |i, jj| b[(nr + i, jj)]);
            dlacpy(Part::Full, src.as_ref(), a.as_mut().submatrix_mut(nr, ic as usize, nf, tauim1));
        }
        if rank > 0 {
            nr += rank;
            nf -= rank;
            ic += tauim1 as isize;
            tauim1 = rank;
        } else {
            nrblck -= 1;
            break;
        }
    }

    let rank = if nrblck > 0 { out.rtau[0] } else { 0 };
    if rank < n1 {
        dlaset(Part::Full, 0.0, 0.0, b.as_mut().submatrix_mut(rank, 0, n1 - rank, m));
    }
    out.nr = nr;
    out.nrblck = nrblck;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn close(x: &Mat<f64>, y: &Mat<f64>) -> bool {
        (x - y).norm_l2() <= 1e-12 * (1.0 + y.norm_l2())
    }

    fn run(lbe: usize, a0: Mat<f64>, e0: Mat<f64>, b0: Mat<f64>, c0: Mat<f64>, n1: usize) -> Tg01hx {
        let (l, n) = (a0.nrows(), a0.ncols());
        let (mut a, mut e, mut b, mut c) = (a0.clone(), e0.clone(), b0.clone(), c0.clone());
        let mut q = Mat::<f64>::zeros(l, l);
        let mut z = Mat::<f64>::zeros(n, n);
        let r = tg01hx(
            Accumulate::Init,
            Accumulate::Init,
            n1,
            lbe,
            a.as_mut(),
            e.as_mut(),
            b.as_mut(),
            c.as_mut(),
            Some(q.as_mut()),
            Some(z.as_mut()),
            0.0,
        )
        .unwrap();
        assert!(close(&(q.transpose() * &a0 * &z), &a));
        assert!(close(&(q.transpose() * &e0 * &z), &e));
        assert!(close(&(q.transpose() * &b0), &b));
        assert!(close(&(&c0 * &z), &c));
        assert!(close(&(q.transpose() * &q), &Mat::identity(l, l)));
        assert!(close(&(z.transpose() * &z), &Mat::identity(n, n)));
        for j in 0..n1 {
            for i in j + 1..n1 {
                assert_eq!(e[(i, j)], 0.0);
            }
        }
        for i in r.rtau[0]..l {
            for j in 0..b.ncols() {
                assert_eq!(b[(i, j)], 0.0);
            }
        }
        // A(nr.., 0..nr) is zero: the uncontrollable part is decoupled.
        for i in r.nr..l {
            for j in 0..r.nr {
                assert!(a[(i, j)].abs() < 1e-12);
            }
        }
        assert_eq!(r.rtau.iter().sum::<usize>(), r.nr);
        r
    }

    #[test]
    fn uncontrollable_mode_removed() {
        // Mode 3 is not reachable from B; E is banded (lbe = 1).
        let a0 = mat![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        let e0 = mat![[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let b0 = mat![[1.0], [2.0], [0.0]];
        let c0 = mat![[1.0, 1.0, 1.0]];
        let r = run(1, a0, e0, b0, c0, 3);
        assert_eq!(r.nr, 2);
        assert_eq!(r.rtau, vec![1, 1]);
    }

    #[test]
    fn controllable_with_two_inputs_and_tail_rows() {
        let a0 = Mat::from_fn(5, 4, |i, j| if i < 3 || j >= 3 { ((i * 7 + j * 3) % 5) as f64 - 1.5 } else { 0.0 });
        let e0 = Mat::from_fn(5, 4, |i, j| if j >= i || (j >= 3 && i >= 3) { 1.0 + (i + j) as f64 * 0.1 } else { 0.0 });
        let b0 = Mat::from_fn(5, 2, |i, j| if i < 3 { (i + 2 * j) as f64 - 1.0 } else { 0.0 });
        let c0 = Mat::from_fn(2, 4, |i, j| (i + j) as f64);
        let r = run(0, a0, e0, b0, c0, 3);
        assert_eq!(r.nr, 3);
        assert_eq!(r.rtau, vec![2, 1]);
    }

    #[test]
    fn quick_return_and_errors() {
        let mut a = Mat::<f64>::zeros(2, 2);
        let mut e = Mat::<f64>::identity(2, 2);
        let mut b = Mat::<f64>::zeros(2, 0);
        let mut c = Mat::<f64>::zeros(0, 2);
        let mut q = Mat::<f64>::zeros(2, 2);
        let r = tg01hx(
            Accumulate::Init,
            Accumulate::No,
            2,
            0,
            a.as_mut(),
            e.as_mut(),
            b.as_mut(),
            c.as_mut(),
            Some(q.as_mut()),
            None,
            0.0,
        )
        .unwrap();
        assert_eq!((r.nr, r.nrblck), (0, 0));
        assert_eq!(q, Mat::<f64>::identity(2, 2));
        let mut bad = |cq, cz, n1, tol| {
            tg01hx(cq, cz, n1, 0, a.as_mut(), e.as_mut(), b.as_mut(), c.as_mut(), None, None, tol)
        };
        assert_eq!(bad(Accumulate::No, Accumulate::Update, 2, 0.0), Err(Error::IllegalArgument("Z")));
        assert_eq!(bad(Accumulate::No, Accumulate::No, 3, 0.0), Err(Error::IllegalArgument("N1")));
        assert_eq!(bad(Accumulate::No, Accumulate::No, 2, 1.0), Err(Error::IllegalArgument("TOL")));
    }
}
