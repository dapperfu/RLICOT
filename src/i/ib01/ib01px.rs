//! IB01PX: estimate B and D of an LTI model from a Kronecker-structured
//! least squares problem (SSS-IB01PX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dgelsy::dgelsy;
use crate::la::dtrcon::{dtrcon, Norm};
use crate::m::mb01::mb01vd;
use crate::types::{Diag, Trans, Uplo};
use faer::{Col, Mat, MatMut, MatRef};

/// Mode JOB of IB01PX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ib01pxJob {
    /// 'B': compute B only.
    B,
    /// 'D': compute B and D.
    D,
}

/// Results of [`ib01px`].
#[derive(Debug, Clone)]
pub struct Ib01pxOut {
    /// `(N+L)*M*NOBR`-by-`M*(N+L)`: pivoted QR factor of `T` (see [`dgelsy`]).
    pub r: Mat<f64>,
    /// Least squares solution `X` (length `M*(N+L)`).
    pub x: Col<f64>,
    /// System input matrix B (N-by-M).
    pub b: Mat<f64>,
    /// Input-output matrix D (L-by-M) when `job == Ib01pxJob::D`.
    pub d: Option<Mat<f64>>,
    /// Reciprocal 1-norm condition number of the triangular factor of `T`
    /// (1 when M = 0).
    pub rcond: f64,
    /// 4 when `T` is rank deficient, else 0.
    pub iwarn: i32,
}

/// IB01PX: builds `T = sum_i kron(Uf(:, block i), N_i)` and `Kv = vec(K)`,
/// solves `T X = Kv` in the least squares sense and extracts B and D.
///
/// Dimensions are taken from the arguments: `n = pgal.nrows()`,
/// `l = ul.nrows() - n`, `m = uf.nrows() / nobr`. `uf` is `M*NOBR` square
/// (upper triangle read; strict lower triangle set to zero on exit), `un`
/// has at least `L*(NOBR-1)` rows and `n` columns (GaL), `ul` is
/// `(N+L)`-by-`L*NOBR` (overwritten by `[Q_11 ... Q_1s]` when M > 0), `pgal`
/// is `N`-by-`L*(NOBR-1)`, `k` is `(N+L)`-by-`M*NOBR`. `tol <= 0` selects
/// `mkron*nkron*EPS`.
///
/// Purpose: B and D estimation step of subspace identification.
/// Rationale: T is assembled with MB01VD as in the Fortran; the solve uses the crate DGELSY.
/// Constraints: R holds the crate DGELSY factor form, which differs from LAPACK only when T is rank deficient.
/// Reference: Req: SSS-IB01PX, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn ib01px(
    job: Ib01pxJob,
    nobr: usize,
    mut uf: MatMut<'_, f64>,
    un: MatRef<'_, f64>,
    mut ul: MatMut<'_, f64>,
    pgal: MatRef<'_, f64>,
    k: MatRef<'_, f64>,
    tol: f64,
) -> Result<Ib01pxOut> {
    if nobr <= 1 {
        return Err(Error::IllegalArgument("NOBR"));
    }
    let n = pgal.nrows();
    if n == 0 || n >= nobr {
        return Err(Error::IllegalArgument("N"));
    }
    if ul.nrows() <= n {
        return Err(Error::IllegalArgument("L"));
    }
    let l = ul.nrows() - n;
    let (lnobr, ldun2, npl) = (l * nobr, l * (nobr - 1), n + l);
    if uf.nrows() % nobr != 0 || uf.ncols() != uf.nrows() {
        return Err(Error::IllegalArgument("UF"));
    }
    let m = uf.nrows() / nobr;
    let mnobr = m * nobr;
    if un.nrows() < ldun2 || un.ncols() != n {
        return Err(Error::IllegalArgument("UN"));
    }
    if ul.ncols() != lnobr {
        return Err(Error::IllegalArgument("UL"));
    }
    if pgal.ncols() != ldun2 {
        return Err(Error::IllegalArgument("PGAL"));
    }
    if k.nrows() != npl || k.ncols() != mnobr {
        return Err(Error::IllegalArgument("K"));
    }
    let withd = job == Ib01pxJob::D;
    if m == 0 {
        return Ok(Ib01pxOut {
            r: Mat::zeros(0, 0),
            x: Col::zeros(0),
            b: Mat::zeros(n, 0),
            d: withd.then(|| Mat::zeros(l, 0)),
            rcond: 1.0,
            iwarn: 0,
        });
    }
    // [Q_11 Q_12 ... Q_1s] in UL.
    for j in 0..l {
        for i in 0..npl {
            ul[(i, j)] = -ul[(i, j)];
        }
        ul[(n + j, j)] += 1.0;
    }
    for j in l..lnobr {
        for i in 0..n {
            ul[(i, j)] = pgal[(i, j - l)] - ul[(i, j)];
        }
        for i in n..npl {
            ul[(i, j)] = -ul[(i, j)];
        }
    }
    let (mkron, nkron) = (mnobr * npl, m * npl);
    let mut r = Mat::<f64>::zeros(mkron, nkron);
    for j in 0..mnobr {
        for i in j + 1..mnobr {
            uf[(i, j)] = 0.0;
        }
    }
    let mut xv = Mat::<f64>::zeros(mkron, 1);
    let mut w = Mat::<f64>::zeros(npl, npl);
    for i in 0..nobr {
        w.as_mut().submatrix_mut(0, 0, npl, l).copy_from(ul.as_ref().submatrix(0, i * l, npl, l));
        let mut rest = w.as_mut().submatrix_mut(0, l, npl, n);
        if i + 1 < nobr {
            let rows = l * (nobr - 1 - i);
            let prod: Mat<f64> = ul.as_ref().submatrix(0, (i + 1) * l, npl, rows) * un.submatrix(0, 0, rows, n);
            rest.copy_from(&prod);
        } else {
            rest.fill(0.0);
        }
        mb01vd(Trans::No, Trans::No, 1.0, 1.0, uf.as_ref().submatrix(0, i * m, mnobr, m), w.as_ref(), r.as_mut())?;
        for jj in 0..m {
            for ii in 0..npl {
                xv[(i * nkron + jj * npl + ii, 0)] = k[(ii, i * m + jj)];
            }
        }
    }
    let toll = if tol > 0.0 { tol } else { (mkron * nkron) as f64 * f64::EPSILON };
    let (rank, _) = dgelsy(r.as_mut(), xv.as_mut(), toll)?;
    let rcond = dtrcon(Norm::One, Uplo::Upper, Diag::NonUnit, r.as_ref().submatrix(0, 0, nkron, nkron));
    let iwarn = if rank < nkron { 4 } else { 0 };
    let x = Col::from_fn(nkron, |i| xv[(i, 0)]);
    let d = withd.then(|| Mat::from_fn(l, m, |i, j| x[j * npl + i]));
    let b = Mat::from_fn(n, m, |i, j| x[j * npl + l + i]);
    Ok(Ib01pxOut { r, x, b, d, rcond, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(r: usize, c: usize, seed: u64) -> Mat<f64> {
        let mut s = seed;
        Mat::from_fn(r, c, |_, _| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
    }

    #[test]
    fn recovers_b_and_d_from_consistent_data() {
        let (nobr, n, m, l) = (3, 2, 2, 1);
        let npl = n + l;
        let uf = rnd(m * nobr, m * nobr, 1) + Mat::<f64>::identity(m * nobr, m * nobr) * 3.0;
        let un = rnd(l * (nobr - 1), n, 2);
        let ul0 = rnd(npl, l * nobr, 3);
        let pgal = rnd(n, l * (nobr - 1), 4);
        // Build T independently from the definition and K = unvec(T vec(X)).
        let mut q = ul0.clone();
        for j in 0..l * nobr {
            for i in 0..npl {
                q[(i, j)] = if j >= l && i < n { pgal[(i, j - l)] - ul0[(i, j)] } else { -ul0[(i, j)] };
            }
            if j < l {
                q[(n + j, j)] += 1.0;
            }
        }
        let xt = rnd(npl, m, 5);
        let mut kmat = Mat::<f64>::zeros(npl, m * nobr);
        for i in 0..nobr {
            let mut ni = Mat::<f64>::zeros(npl, npl);
            ni.as_mut().submatrix_mut(0, 0, npl, l).copy_from(q.as_ref().submatrix(0, i * l, npl, l));
            if i + 1 < nobr {
                let rows = l * (nobr - 1 - i);
                let p: Mat<f64> = q.as_ref().submatrix(0, (i + 1) * l, npl, rows) * un.as_ref().submatrix(0, 0, rows, n);
                ni.as_mut().submatrix_mut(0, l, npl, n).copy_from(&p);
            }
            // Row block i of kron(Uf(:, block i), N_i) * vec(X) summed over blocks:
            // T vec(X) row block r = sum_i N_i X Uf(r, block i)^T.
            let ufi = Mat::from_fn(m * nobr, m, |a, b| if a <= i * m + b { uf[(a, i * m + b)] } else { 0.0 });
            let nx: Mat<f64> = &ni * &xt;
            for rb in 0..nobr {
                let blk: Mat<f64> = &nx * ufi.as_ref().subrows(rb * m, m).transpose();
                let mut dst = kmat.as_mut().submatrix_mut(0, rb * m, npl, m);
                for a in 0..npl {
                    for b in 0..m {
                        dst[(a, b)] += blk[(a, b)];
                    }
                }
            }
        }
        let mut ufc = uf.clone();
        let mut ul = ul0.clone();
        let out = ib01px(Ib01pxJob::D, nobr, ufc.as_mut(), un.as_ref(), ul.as_mut(), pgal.as_ref(), kmat.as_ref(), 0.0).unwrap();
        assert_eq!(out.iwarn, 0);
        assert!(out.rcond > 0.0);
        let d = out.d.unwrap();
        for j in 0..m {
            for i in 0..l {
                assert!((d[(i, j)] - xt[(i, j)]).abs() < 1e-10);
            }
            for i in 0..n {
                assert!((out.b[(i, j)] - xt[(l + i, j)]).abs() < 1e-10);
            }
        }
        assert!((ul - q).norm_max() < 1e-15);
        assert_eq!(ufc[(1, 0)], 0.0);
    }

    #[test]
    fn illegal_arguments() {
        let z = Mat::<f64>::zeros(2, 2);
        let mut uf = Mat::<f64>::zeros(2, 2);
        let mut ul = Mat::<f64>::zeros(2, 2);
        let e = ib01px(Ib01pxJob::B, 1, uf.as_mut(), z.as_ref(), ul.as_mut(), z.as_ref(), z.as_ref(), 0.0);
        assert_eq!(e.unwrap_err(), Error::IllegalArgument("NOBR"));
    }
}
