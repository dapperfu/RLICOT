//! SB01DD: eigenstructure assignment for a multi-input system in
//! orthogonal canonical form (SSS-SB01DD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::{dlange, Norm};
use crate::la::dlapy2::dlapy2;
use crate::la::dlarf::dlarf;
use crate::la::dlarfg::dlarfg;
use crate::la::dlartg::dlartg;
use crate::la::drot::{drot_cols, drot_rows};
use crate::la::level3::dgemm;
use crate::m::mb02::{mb02qd, Mb02qdJob};
use crate::types::{Side, Trans};
use faer::{ColMut, ColRef, Mat, MatMut, MatRef};

/// Result of [`sb01dd`].
#[derive(Debug, Clone)]
pub struct Sb01dd {
    /// `m x n` feedback matrix G assigning the eigenstructure of `A - B*G`.
    pub g: Mat<f64>,
    /// Number of elements of `y` used as free parameters (Fortran COUNT).
    pub count: usize,
}

fn fail() -> Error {
    Error::Computation { info: 1, reason: "the pair (A,B) is not controllable or the free parameters are not set appropriately" }
}

/// `nr x nc` column-major view of `y[at..]`.
fn ymat(y: &[f64], at: usize, nr: usize, nc: usize) -> Result<MatRef<'_, f64>> {
    y.get(at..at + nr * nc)
        .map(|s| MatRef::from_column_major_slice(s, nr, nc))
        .ok_or(Error::IllegalArgument("Y"))
}

/// MB02QD with JOB = 'F', INIPER = 'N'; `Err(fail)` when rank < `need`.
fn solve(rcond: f64, svlmax: f64, a: MatMut<'_, f64>, b: MatMut<'_, f64>, y: MatRef<'_, f64>, need: usize) -> Result<()> {
    match mb02qd(Mb02qdJob::FreeGiven, None, rcond, svlmax, a, b, Some(y)) {
        Ok(r) if r.rank >= need => Ok(()),
        // A smaller rank makes MB02QD read Y with another layout; the Fortran
        // then exits with INFO = 1 as well.
        Ok(_) | Err(Error::IllegalArgument("Y")) => Err(fail()),
        Err(e) => Err(e),
    }
}

/// SB01DD: compute `G` (`m x n`) so that `A - B*G` has the eigenvalues
/// `wr + i*wi` (complex pairs consecutive) and the eigenvectors set by the
/// free parameters `y` (length `m*n`), for `(A, B)` in the orthogonal
/// canonical form of AB01ND with controllability index `indcon` and block
/// orders `nblk`. On exit `a` holds the real Schur form of `A - B*G`
/// (zero below the subdiagonal), `b` the transformed B, and `z` (on entry
/// the AB01ND transformation) the transformation to that form.
/// `tol <= 0` selects `n*n*EPS`. Errors: INFO = 1 when (A,B) is not
/// controllable or `y` is not set appropriately.
///
/// Purpose: Port of SLICOT SB01DD.
/// Rationale: Same rotation and reflection order as the Fortran, so the
/// result agrees to rounding.
/// Constraints: zero block orders in `nblk(1:indcon)`, `nblk(1) > m`, and an
/// unpaired complex last pole make the Fortran index out of range; they are
/// rejected here as illegal arguments.
/// Reference: Req: SSS-SB01DD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb01dd(
    indcon: usize,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    nblk: &[usize],
    wr: &[f64],
    wi: &[f64],
    mut z: MatMut<'_, f64>,
    y: &[f64],
    tol: f64,
) -> Result<Sb01dd> {
    let n = a.nrows();
    let m = b.ncols();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if indcon > n {
        return Err(Error::IllegalArgument("INDCON"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if nblk.len() < indcon
        || nblk[..indcon].iter().sum::<usize>() != n
        || nblk[..indcon].windows(2).any(|w| w[0] < w[1])
        || nblk[..indcon].contains(&0)
        || (indcon > 0 && m > 0 && nblk[0] > m)
    {
        return Err(Error::IllegalArgument("NBLK"));
    }
    if wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("WR"));
    }
    if z.nrows() != n || z.ncols() != n {
        return Err(Error::IllegalArgument("Z"));
    }
    let mut g = Mat::<f64>::zeros(m, n);
    if m == 0 || n == 0 || indcon == 0 {
        return Ok(Sb01dd { g, count: 0 });
    }
    let mut wi = wi[..n].to_vec();
    let toldef = if tol <= 0.0 { (n * n) as f64 * dlamch(Mach::Eps) } else { tol };
    // 1-based work vector DWORK(1:2N).
    let mut w = vec![0.0; 2 * n + 2];
    let m1 = nblk[0];
    let mut count = 0usize;
    let mut indcrt = indcon;
    let mut nblkcr = nblk[indcrt - 1];

    // Frobenius norm of [B A], using the structure.
    let mut nr = m1;
    let mut nc = 1;
    let mut svlmax = dlange(Norm::Frobenius, b.as_ref().submatrix(0, 0, m1, m));
    for i in 1..indcrt {
        nr += nblk[i];
        svlmax = dlapy2(svlmax, dlange(Norm::Frobenius, a.as_ref().submatrix(0, nc - 1, nr, nblk[i - 1])));
        nc += nblk[i - 1];
    }
    svlmax = dlapy2(svlmax, dlange(Norm::Frobenius, a.as_ref().submatrix(0, nc - 1, n, nblkcr)));

    let mut l = 1usize;
    let mut mr = nblkcr;
    let mut nr = n - mr + 1;
    while indcrt > 1 {
        // Assign the next eigenvalue / eigenvector.
        let mut lp1 = l + m1;
        let indcn1 = indcrt - 1;
        let mut mr1 = nblk[indcn1 - 1];
        let mut nr1 = nr - mr1;
        let complx = wi[l - 1] != 0.0;
        if complx && l >= n {
            return Err(Error::IllegalArgument("WI"));
        }
        w[nr..nr + mr].copy_from_slice(y.get(count..count + mr).ok_or(Error::IllegalArgument("Y"))?);
        count += mr;
        let mut ncc = 1;
        if complx {
            w[n + nr..n + nr + mr].copy_from_slice(y.get(count..count + mr).ok_or(Error::IllegalArgument("Y"))?);
            count += mr;
            wi[l] *= wi[l - 1];
            ncc = 2;
        }
        for ip in 1..=indcrt {
            let nj;
            if ip != indcrt {
                let mut rmx = a.as_ref().submatrix(nr - 1, nr1 - 1, mr, mr1).to_owned();
                let mp1 = if ip == 1 { mr } else { mr + 1 };
                let np1 = nr + mp1;
                if ip != 1 {
                    let mut s: f64 = w[nr..nr + mp1].iter().map(|v| v.abs()).sum();
                    if complx {
                        s += w[n + nr..n + nr + mp1].iter().map(|v| v.abs()).sum::<f64>();
                    }
                    if s != 0.0 {
                        let f = 1.0 / s;
                        w[nr..nr + mp1].iter_mut().for_each(|v| *v *= f);
                        if complx {
                            w[n + nr..n + nr + mp1].iter_mut().for_each(|v| *v *= f);
                            if np1 <= n {
                                w[n + np1] /= s;
                            }
                        }
                    }
                }
                // Right-hand side of the eigenvector equations.
                let anr = a.as_ref().submatrix(nr - 1, nr - 1, mr, mp1);
                for i in 0..mr {
                    w[nr1 + i] = w[nr + i] * wr[l - 1];
                }
                gemv_sub(anr, &mut w, nr, mp1, nr1, mr);
                if complx {
                    for i in 0..mr {
                        w[nr1 + i] += wi[l] * w[n + nr + i];
                    }
                    for i in 0..mr {
                        w[n + nr1 + i] = w[nr + i];
                    }
                    for i in 0..mr {
                        w[n + nr1 + i] += wr[l] * w[n + nr + i];
                    }
                    gemv_sub(anr, &mut w, n + nr, mp1, n + nr1, mr);
                    if np1 <= n {
                        let t = -w[n + np1];
                        for i in 0..mr {
                            w[n + nr1 + i] += t * a[(nr - 1 + i, np1 - 1)];
                        }
                    }
                }
                // Solve for the eigenvector elements.
                let mut rhs = Mat::<f64>::zeros(mr1, ncc);
                for i in 0..mr {
                    rhs[(i, 0)] = w[nr1 + i];
                    if complx {
                        rhs[(i, 1)] = w[n + nr1 + i];
                    }
                }
                solve(toldef, svlmax, rmx.as_mut(), rhs.as_mut(), ymat(y, count, mr1 - mr, ncc)?, mr)?;
                for i in 0..mr1 {
                    w[nr1 + i] = rhs[(i, 0)];
                    if complx {
                        w[n + nr1 + i] = rhs[(i, 1)];
                    }
                }
                count += (mr1 - mr) * ncc;
                nj = nr1;
            } else {
                nj = nr;
            }
            let mut ni = nr + mr - 1;
            let kmr;
            if ip == 1 {
                kmr = mr - 1;
            } else {
                kmr = mr;
                if ip == 2 {
                    ni += nblkcr;
                } else {
                    ni += nblk[indcrt - ip + 1] + 1;
                    if complx {
                        ni = (ni + 1).min(n);
                    }
                }
            }
            let ni = ni.min(n);
            for kk in 1..=kmr {
                let mut k = if ip == 1 { n - kk } else { nr + mr - kk };
                let (p, q, r) = dlartg(w[k], w[k + 1]);
                w[k] = r;
                w[k + 1] = 0.0;
                drot_rows(a.as_mut(), k - 1, k, nj - 1..n, p, q);
                drot_cols(a.as_mut(), k - 1, k, 0..ni, p, q);
                if k < lp1 {
                    drot_rows(b.as_mut(), k - 1, k, 0..m, p, q);
                }
                drot_cols(z.as_mut(), k - 1, k, 0..n, p, q);
                if complx {
                    let (x0, x1) = (w[n + k], w[n + k + 1]);
                    w[n + k] = p * x0 + q * x1;
                    w[n + k + 1] = p * x1 - q * x0;
                    k += 1;
                    if k < n {
                        let (p, q, r) = dlartg(w[n + k], w[n + k + 1]);
                        w[n + k] = r;
                        w[n + k + 1] = 0.0;
                        drot_rows(a.as_mut(), k - 1, k, nj - 1..n, p, q);
                        drot_cols(a.as_mut(), k - 1, k, 0..ni, p, q);
                        if k <= lp1 {
                            drot_rows(b.as_mut(), k - 1, k, 0..m, p, q);
                        }
                        drot_cols(z.as_mut(), k - 1, k, 0..n, p, q);
                    }
                }
            }
            if ip != indcrt {
                mr = mr1;
                nr = nr1;
                if ip != indcn1 {
                    let indcn2 = indcrt - ip - 1;
                    mr1 = nblk[indcn2 - 1];
                    nr1 -= mr1;
                }
            }
        }

        let mut rmx;
        if !complx {
            // One column of G.
            rmx = b.as_ref().submatrix(l, 0, m1, m).to_owned();
            for i in 0..m1 {
                g[(i, l - 1)] = a[(l + i, l - 1)];
            }
        } else {
            // Two columns of G.
            let k = if lp1 < n {
                lp1 += 1;
                l + 2
            } else {
                l + 1
            };
            rmx = b.as_ref().submatrix(k - 1, 0, m1, m).to_owned();
            for j in 0..2 {
                for i in 0..m1 {
                    g[(i, l - 1 + j)] = a[(k - 1 + i, l - 1 + j)];
                }
            }
            if k == l + 1 {
                g[(0, l - 1)] -= (w[n + l + 1] / w[l]) * wi[l];
                g[(0, l)] = g[(0, l)] - wr[l] + (w[n + l] / w[l]) * wi[l];
            }
        }
        solve(toldef, svlmax, rmx.as_mut(), g.as_mut().submatrix_mut(0, l - 1, m, ncc), ymat(y, count, m - m1, ncc)?, m1)?;
        count += (m - m1) * ncc;
        let gl = g.as_ref().submatrix(0, l - 1, m, ncc).to_owned();
        dgemm(
            Trans::No,
            Trans::No,
            -1.0,
            b.as_ref().submatrix(0, 0, lp1, m),
            gl.as_ref(),
            1.0,
            a.as_mut().submatrix_mut(0, l - 1, lp1, ncc),
        );
        l += 1;
        nblkcr -= 1;
        if nblkcr == 0 {
            indcrt -= 1;
            nblkcr = nblk[indcrt - 1];
        }
        if complx {
            wi[l - 1] = -wi[l - 2];
            l += 1;
            nblkcr -= 1;
            if nblkcr == 0 {
                indcrt -= 1;
                if indcrt > 0 {
                    nblkcr = nblk[indcrt - 1];
                }
            }
        }
        mr = nblkcr;
        nr = n + 1 - mr;
    }

    if l <= n {
        // Remaining columns of G: QR decomposition of the free eigenvectors.
        for i in 1..mr {
            let ia = l + i - 1;
            let mi = mr - i + 1;
            let mut v = ymat(y, count, mi, 1)?.col(0).to_owned();
            count += mi;
            let mut alpha = v[0];
            let tau = dlarfg(&mut alpha, v.as_mut().subrows_mut(1, mi - 1));
            v[0] = 1.0;
            let v = v.as_ref();
            dlarf(Side::Left, v, tau, a.as_mut().submatrix_mut(ia - 1, l - 1, mi, mr));
            dlarf(Side::Right, v, tau, a.as_mut().submatrix_mut(0, ia - 1, n, mi));
            dlarf(Side::Left, v, tau, b.as_mut().submatrix_mut(ia - 1, 0, mi, m));
            dlarf(Side::Right, v, tau, z.as_mut().submatrix_mut(0, ia - 1, n, mi));
        }
        let mut i = 0;
        loop {
            i += 1;
            let ia = l + i - 1;
            if wi[ia - 1] == 0.0 {
                for j in 0..mr {
                    g[(i - 1, l - 1 + j)] = a[(ia - 1, l - 1 + j)];
                }
                let yv = ymat(y, count, mr - i, 1)?;
                for j in 0..mr - i {
                    g[(i - 1, l + i - 1 + j)] -= yv[(j, 0)];
                }
                count += mr - i;
                g[(i - 1, ia - 1)] -= wr[ia - 1];
            } else {
                if ia >= n || i >= m {
                    return Err(Error::IllegalArgument("WI"));
                }
                for j in 0..mr {
                    g[(i - 1, l - 1 + j)] = a[(ia - 1, l - 1 + j)];
                    g[(i, l - 1 + j)] = a[(ia, l - 1 + j)];
                }
                let len = mr.saturating_sub(i + 1);
                let yv = ymat(y, count, 2 * len, 1)?;
                for j in 0..len {
                    g[(i - 1, l + i + j)] -= yv[(2 * j, 0)];
                }
                for j in 0..len {
                    g[(i, l + i + j)] -= yv[(2 * j + 1, 0)];
                }
                count += 2 * len;
                g[(i - 1, ia - 1)] -= wr[ia - 1];
                g[(i - 1, ia)] -= wi[ia - 1];
                g[(i, ia - 1)] -= wi[ia];
                g[(i, ia)] -= wr[ia];
                i += 1;
            }
            if i >= mr {
                break;
            }
        }
        let mut rmx = b.as_ref().submatrix(l - 1, 0, mr, m).to_owned();
        solve(toldef, svlmax, rmx.as_mut(), g.as_mut().submatrix_mut(0, l - 1, m, mr), ymat(y, count, m - mr, mr)?, mr)?;
        count += (m - mr) * mr;
        let gl = g.as_ref().submatrix(0, l - 1, m, mr).to_owned();
        dgemm(Trans::No, Trans::No, -1.0, b.as_ref(), gl.as_ref(), 1.0, a.as_mut().submatrix_mut(0, l - 1, n, mr));
    }

    // G := G * Z'.
    let mut gz = Mat::<f64>::zeros(m, n);
    dgemm(Trans::No, Trans::Yes, 1.0, g.as_ref(), z.as_ref(), 0.0, gz.as_mut());
    for j in 0..n {
        for i in j + 2..n {
            a[(i, j)] = 0.0;
        }
    }
    Ok(Sb01dd { g: gz, count })
}

/// `w[yo..yo+ny] -= a * w[xo..xo+nx]` (DGEMV, alpha = -1, beta = 1), the
/// ranges being disjoint.
fn gemv_sub(a: MatRef<'_, f64>, w: &mut [f64], xo: usize, nx: usize, yo: usize, ny: usize) {
    let x = ColRef::from_slice(&w[xo..xo + nx]).to_owned();
    let mut y = ColMut::from_slice_mut(&mut w[yo..yo + ny]);
    for j in 0..nx {
        let t = -x[j];
        for i in 0..ny {
            y[i] += t * a[(i, j)];
        }
    }
}
