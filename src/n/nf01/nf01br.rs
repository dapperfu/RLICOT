//! NF01BR: (least squares) solution of `R*x = b` or `R'*x = b` for the
//! block upper triangular R in the compressed form of NF01BS (SSS-NF01BR).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dtrsv::dtrsv;
use crate::la::level2::dgemv;
use crate::m::mb03::{mb03od, JobQr};
use crate::types::{Diag, Trans, Uplo};
use faer::{ColMut, ColRef, Mat, MatRef};

/// How NF01BR determines the ranks of the diagonal blocks (Fortran COND).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nf01brCond {
    /// 'E': incremental condition estimation with tolerance `tol`.
    Estimate,
    /// 'N': rank = number of leading nonzero diagonal entries.
    ZeroDiag,
    /// 'U': use the ranks given in `ranks`.
    Use,
}

/// Number of entries of RANKS used by NF01BR for the given structure.
pub fn nf01br_nranks(st: usize, bn: usize, bsn: usize) -> usize {
    if bn * bsn + st == 0 {
        0
    } else if bn <= 1 || bsn == 0 {
        1
    } else {
        bn + usize::from(st > 0)
    }
}

/// Swap `R(i0+k, c0+k)` with `sd[i0+k]`, `k < len` (DSWAP of a diagonal).
fn swap_diag(r: &mut Mat<f64>, i0: usize, c0: usize, len: usize, sd: &mut [f64]) {
    for k in 0..len {
        std::mem::swap(&mut r[(i0 + k, c0 + k)], &mut sd[i0 + k]);
    }
}

/// Swap row `i` (columns `j..j+cnt`) with column `j` (rows `i..i+cnt`).
fn swap_rc(r: &mut Mat<f64>, i: usize, j: usize, cnt: usize) {
    for k in 0..cnt {
        let t = r[(i, j + k)];
        r[(i, j + k)] = r[(i + k, j)];
        r[(i + k, j)] = t;
    }
}

/// Swap the upper and lower storage of the compressed R (loops 40-60 and
/// 180-200 of the Fortran); the operation is its own inverse.
fn swap_all(r: &mut Mat<f64>, sd: &mut [f64], s: &mut Mat<f64>, st: usize, bn: usize, bsn: usize) {
    let nths = bn * bsn;
    let nc = bsn + st;
    let mut i = 0;
    for _ in 0..bn {
        swap_diag(r, i, 0, bsn, sd);
        for j in 0..bsn {
            swap_rc(r, i, j, bsn - j);
            i += 1;
        }
    }
    if st > 0 {
        swap_diag(r, i, bsn, st, sd);
        for j in bsn..nc {
            for k in 0..nths {
                std::mem::swap(&mut r[(k, j)], &mut s[(j - bsn, k)]);
            }
            swap_rc(r, i, j, nc - j);
            i += 1;
        }
    }
}

fn zero_tail(b: &mut [f64], i1: usize, rank: usize, len: usize) {
    for v in &mut b[i1 + rank..i1 + len] {
        *v = 0.0;
    }
}

fn trsv(uplo: Uplo, trans: Trans, r: &Mat<f64>, i: usize, j: usize, rank: usize, b: &mut [f64], i1: usize) {
    dtrsv(
        uplo,
        trans,
        Diag::NonUnit,
        r.as_ref().submatrix(i, j, rank, rank),
        ColMut::from_slice_mut(&mut b[i1..i1 + rank]),
    );
}

/// `b[yo..yo+ny] -= op(a) * b[xo..xo+nx]` with disjoint ranges.
fn gemv(trans: Trans, a: MatRef<'_, f64>, b: &mut [f64], xo: usize, nx: usize, yo: usize, ny: usize) {
    let xv = b[xo..xo + nx].to_vec();
    dgemv(trans, -1.0, a, ColRef::from_slice(&xv), 1.0, ColMut::from_slice_mut(&mut b[yo..yo + ny]));
}

/// NF01BR: overwrite `b` (length N = `bn*bsn + st`) with the (least
/// squares) solution of `R*x = b` (`trans = No`) or `R'*x = b`, R being
/// block upper triangular with `bn` diagonal blocks of order `bsn` and a
/// last block column of width `st`, stored compressed in `r`
/// (N-by-(`bsn+st`) if `bn > 1` and `bsn > 0`, else N-by-N).
///
/// With `uplo = Lower`, the transposes of the strict upper triangles are in
/// the strict lower triangles of `r`, the diagonals in `sdiag` (length N),
/// and, when `bn > 1` and `bsn > 0`, `[L_1' ... L_l']` in `s`
/// (`st x bn*bsn`). `ranks` (length [`nf01br_nranks`]) receives the ranks
/// unless `cond = Use`, where it supplies them. `tol <= 0` selects
/// `N*EPS` for `cond = Estimate`.
///
/// Purpose: Triangular solve of the Levenberg-Marquardt step for Wiener systems.
/// Rationale: The Fortran swaps storage internally and restores it; this
/// port does the same swaps on local copies, so `r`, `sdiag`, `s` are inputs only.
/// Reference: Req: SSS-NF01BR, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn nf01br(
    cond: Nf01brCond,
    uplo: Uplo,
    trans: Trans,
    st: usize,
    bn: usize,
    bsn: usize,
    r: MatRef<'_, f64>,
    sdiag: Option<&[f64]>,
    s: Option<MatRef<'_, f64>>,
    b: &mut [f64],
    ranks: &mut [usize],
    tol: f64,
) -> Result<()> {
    let econd = cond == Nf01brCond::Estimate;
    let ncond = cond == Nf01brCond::ZeroDiag;
    let lower = uplo == Uplo::Lower;
    let tranr = trans == Trans::Yes;
    let nths = bn * bsn;
    let n = nths + st;
    let full = bn <= 1 || bsn == 0;
    let nc = bsn + st;
    if b.len() != n {
        return Err(Error::IllegalArgument("N"));
    }
    if r.nrows() != n || r.ncols() != if full { n } else { nc } {
        return Err(Error::IllegalArgument("R"));
    }
    let mut sd = Vec::new();
    if lower {
        match sdiag {
            Some(v) if v.len() >= n => sd = v[..n].to_vec(),
            _ => return Err(Error::IllegalArgument("SDIAG")),
        }
    }
    let mut ss = Mat::<f64>::zeros(0, 0);
    if lower && !full {
        match s {
            Some(m) if m.nrows() == st && m.ncols() == nths => ss = m.to_owned(),
            _ => return Err(Error::IllegalArgument("S")),
        }
    }
    if ranks.len() < nf01br_nranks(st, bn, bsn) {
        return Err(Error::IllegalArgument("RANKS"));
    }
    if n == 0 {
        return Ok(());
    }
    let toldef = if tol <= 0.0 { n as f64 * dlamch(Mach::Eps) } else { tol };
    let mut rr = r.to_owned();
    let est = |m: MatRef<'_, f64>| -> Result<usize> {
        let mut w = m.to_owned();
        Ok(mb03od(JobQr::Given, w.as_mut(), &[], toldef, 0.0)?.rank)
    };

    if full {
        let (uplol, transl) = if lower {
            swap_diag(&mut rr, 0, 0, n, &mut sd);
            if econd {
                for j in 0..n {
                    swap_rc(&mut rr, j, j, n - j);
                }
                (Uplo::Upper, trans)
            } else {
                (Uplo::Lower, if tranr { Trans::No } else { Trans::Yes })
            }
        } else {
            (Uplo::Upper, trans)
        };
        let rank = if econd {
            let k = est(rr.as_ref())?;
            ranks[0] = k;
            k
        } else if ncond {
            let k = (0..n).find(|&j| rr[(j, j)] == 0.0).unwrap_or(n);
            ranks[0] = k;
            k
        } else {
            ranks[0].min(n)
        };
        zero_tail(b, 0, rank, n);
        trsv(uplol, transl, &rr, 0, 0, rank, b, 0);
        return Ok(());
    }

    // General case: bn > 1 and bsn > 0.
    let mut l = bn;
    if econd {
        if lower {
            swap_all(&mut rr, &mut sd, &mut ss, st, bn, bsn);
        }
        for k in 0..bn {
            ranks[k] = est(rr.as_ref().submatrix(k * bsn, 0, bsn, bsn))?;
        }
        if st > 0 {
            l += 1;
            ranks[l - 1] = est(rr.as_ref().submatrix(nths, bsn, st, st))?;
        }
    } else if ncond {
        let diag = |i: usize, j: usize| if lower { sd[i] } else { rr[(i, j)] };
        for k in 0..bn {
            ranks[k] = (0..bsn).find(|&j| diag(k * bsn + j, j) == 0.0).unwrap_or(bsn);
        }
        if st > 0 {
            l += 1;
            ranks[l - 1] = (0..st).find(|&j| diag(nths + j, bsn + j) == 0.0).unwrap_or(st);
        }
    } else if st > 0 {
        l += 1;
    }
    let rk = |k: usize, max: usize| ranks[k].min(max);

    if lower && !econd {
        let transl = if tranr { Trans::No } else { Trans::Yes };
        if !tranr {
            let mut i1 = nths;
            if st > 0 {
                let rank = rk(l - 1, st);
                zero_tail(b, i1, rank, st);
                swap_diag(&mut rr, i1, bsn, st, &mut sd);
                trsv(Uplo::Lower, Trans::Yes, &rr, i1, bsn, rank, b, i1);
                swap_diag(&mut rr, i1, bsn, st, &mut sd);
                gemv(Trans::Yes, ss.as_ref(), b, nths, st, 0, nths);
            }
            for k in (0..bn).rev() {
                i1 -= bsn;
                let rank = rk(k, bsn);
                zero_tail(b, i1, rank, bsn);
                swap_diag(&mut rr, i1, 0, bsn, &mut sd);
                trsv(Uplo::Lower, Trans::Yes, &rr, i1, 0, rank, b, i1);
                swap_diag(&mut rr, i1, 0, bsn, &mut sd);
            }
        } else {
            let mut i1 = 0;
            for k in 0..bn {
                let rank = rk(k, bsn);
                zero_tail(b, i1, rank, bsn);
                swap_diag(&mut rr, i1, 0, bsn, &mut sd);
                trsv(Uplo::Lower, transl, &rr, i1, 0, rank, b, i1);
                swap_diag(&mut rr, i1, 0, bsn, &mut sd);
                i1 += bsn;
            }
            if st > 0 {
                let rank = rk(l - 1, st);
                zero_tail(b, i1, rank, st);
                gemv(Trans::No, ss.as_ref(), b, 0, nths, i1, st);
                swap_diag(&mut rr, i1, bsn, st, &mut sd);
                trsv(Uplo::Lower, transl, &rr, i1, bsn, rank, b, i1);
                swap_diag(&mut rr, i1, bsn, st, &mut sd);
            }
        }
    } else if !tranr {
        let mut i1 = nths;
        if st > 0 {
            let rank = rk(l - 1, st);
            zero_tail(b, i1, rank, st);
            trsv(Uplo::Upper, trans, &rr, i1, bsn, rank, b, i1);
            gemv(trans, rr.as_ref().submatrix(0, bsn, nths, st), b, nths, st, 0, nths);
        }
        for k in (0..bn).rev() {
            i1 -= bsn;
            let rank = rk(k, bsn);
            zero_tail(b, i1, rank, bsn);
            trsv(Uplo::Upper, trans, &rr, i1, 0, rank, b, i1);
        }
    } else {
        let mut i1 = 0;
        for k in 0..bn {
            let rank = rk(k, bsn);
            zero_tail(b, i1, rank, bsn);
            trsv(Uplo::Upper, trans, &rr, i1, 0, rank, b, i1);
            i1 += bsn;
        }
        if st > 0 {
            let rank = rk(l - 1, st);
            zero_tail(b, i1, rank, st);
            gemv(trans, rr.as_ref().submatrix(0, bsn, nths, st), b, 0, nths, i1, st);
            trsv(Uplo::Upper, trans, &rr, i1, bsn, rank, b, i1);
        }
    }
    Ok(())
}
