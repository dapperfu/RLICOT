//! DTREVC (SIDE = 'R', HOWMNY = 'A'): right eigenvectors of a real upper
//! quasi-triangular matrix in Schur canonical form (reference LAPACK).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dladiv::dladiv;
use crate::la::dlaln2::dlaln2;
use crate::la::simd::{axpy, mat_col, with_mat_col};
use faer::{MatMut, MatRef};

const IPIVOT: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
const RSWAP: [bool; 4] = [false, true, false, true];
const ZSWAP: [bool; 4] = [false, false, true, true];

/// DLALN2 with LTRANS = false, CA = D1 = D2 = 1 and complex shift `wr + i wi`
/// (NW = 2). `b` is `[[b11, b12], [b21, b22]]` (row = equation, column = re/im).
/// Returns `(x, scale, xnorm)` in the same layout.
fn dlaln2_complex(smin: f64, a: MatRef<'_, f64>, b: [[f64; 2]; 2], wr: f64, wi: f64) -> ([[f64; 2]; 2], f64, f64) {
    let smlnum = 2.0 * SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let smini = smin.max(smlnum);
    let mut scale = 1.0;
    let mut x = [[0.0; 2]; 2];
    if a.nrows() == 1 {
        let (mut cr, mut ci) = (a[(0, 0)] - wr, -wi);
        let mut cnorm = cr.abs() + ci.abs();
        if cnorm < smini {
            cr = smini;
            ci = 0.0;
            cnorm = smini;
        }
        let bnorm = b[0][0].abs() + b[0][1].abs();
        if cnorm < 1.0 && bnorm > 1.0 && bnorm > bignum * cnorm {
            scale = 1.0 / bnorm;
        }
        let (xr, xi) = dladiv(scale * b[0][0], scale * b[0][1], cr, ci);
        x[0] = [xr, xi];
        return (x, scale, xr.abs() + xi.abs());
    }
    // Column-major CRV / CIV of C = A - w I.
    let crv = [a[(0, 0)] - wr, a[(1, 0)], a[(0, 1)], a[(1, 1)] - wr];
    let civ = [-wi, 0.0, 0.0, -wi];
    let mut cmax = 0.0;
    let mut icmax = usize::MAX;
    for j in 0..4 {
        if crv[j].abs() + civ[j].abs() > cmax {
            cmax = crv[j].abs() + civ[j].abs();
            icmax = j;
        }
    }
    if cmax < smini {
        let bnorm = (b[0][0].abs() + b[0][1].abs()).max(b[1][0].abs() + b[1][1].abs());
        if smini < 1.0 && bnorm > 1.0 && bnorm > bignum * smini {
            scale = 1.0 / bnorm;
        }
        let temp = scale / smini;
        for i in 0..2 {
            for j in 0..2 {
                x[i][j] = temp * b[i][j];
            }
        }
        return (x, scale, temp * bnorm);
    }
    let p = IPIVOT[icmax];
    let (ur11, ui11) = (crv[icmax], civ[icmax]);
    let (cr21, ci21) = (crv[p[1]], civ[p[1]]);
    let (ur12, ui12) = (crv[p[2]], civ[p[2]]);
    let (cr22, ci22) = (crv[p[3]], civ[p[3]]);
    let (ur11r, ui11r, lr21, li21, ur12s, ui12s, mut ur22, mut ui22);
    if icmax == 0 || icmax == 3 {
        if ur11.abs() > ui11.abs() {
            let temp = ui11 / ur11;
            ur11r = 1.0 / (ur11 * (1.0 + temp * temp));
            ui11r = -temp * ur11r;
        } else {
            let temp = ur11 / ui11;
            ui11r = -1.0 / (ui11 * (1.0 + temp * temp));
            ur11r = -temp * ui11r;
        }
        lr21 = cr21 * ur11r;
        li21 = cr21 * ui11r;
        ur12s = ur12 * ur11r;
        ui12s = ur12 * ui11r;
        ur22 = cr22 - ur12 * lr21;
        ui22 = ci22 - ur12 * li21;
    } else {
        ur11r = 1.0 / ur11;
        ui11r = 0.0;
        lr21 = cr21 * ur11r;
        li21 = ci21 * ur11r;
        ur12s = ur12 * ur11r;
        ui12s = ui12 * ur11r;
        ur22 = cr22 - ur12 * lr21 + ui12 * li21;
        ui22 = -ur12 * li21 - ui12 * lr21;
    }
    let u22abs = ur22.abs() + ui22.abs();
    if u22abs < smini {
        ur22 = smini;
        ui22 = 0.0;
    }
    let (mut br1, mut br2, mut bi1, mut bi2) = if RSWAP[icmax] {
        (b[1][0], b[0][0], b[1][1], b[0][1])
    } else {
        (b[0][0], b[1][0], b[0][1], b[1][1])
    };
    br2 = br2 - lr21 * br1 + li21 * bi1;
    bi2 = bi2 - li21 * br1 - lr21 * bi1;
    let bbnd = ((br1.abs() + bi1.abs()) * (u22abs * (ur11r.abs() + ui11r.abs()))).max(br2.abs() + bi2.abs());
    if bbnd > 1.0 && u22abs < 1.0 && bbnd >= bignum * u22abs {
        scale = 1.0 / bbnd;
        br1 *= scale;
        bi1 *= scale;
        br2 *= scale;
        bi2 *= scale;
    }
    let (xr2, xi2) = dladiv(br2, bi2, ur22, ui22);
    let xr1 = ur11r * br1 - ui11r * bi1 - ur12s * xr2 + ui12s * xi2;
    let xi1 = ui11r * br1 + ur11r * bi1 - ui12s * xr2 - ur12s * xi2;
    x = if ZSWAP[icmax] { [[xr2, xi2], [xr1, xi1]] } else { [[xr1, xi1], [xr2, xi2]] };
    let mut xnorm = (xr1.abs() + xi1.abs()).max(xr2.abs() + xi2.abs());
    if xnorm > 1.0 && cmax > 1.0 && xnorm > bignum / cmax {
        let temp = cmax / bignum;
        for r in x.iter_mut() {
            for v in r.iter_mut() {
                *v *= temp;
            }
        }
        xnorm *= temp;
        scale *= temp;
    }
    (x, scale, xnorm)
}

/// `y[0..len] -= alpha * T[0..len, col]`.
fn axpy_col(t: MatRef<'_, f64>, len: usize, col: usize, alpha: f64, y: &mut [f64]) {
    // Reference: plans/20261219_184953_simd-vectorization.md
    axpy(-alpha, &mat_col(t, col)[..len], &mut y[..len]);
}

/// `d[..w.len()] = w * s`, remainder of `d` zeroed.
fn fill_scaled(d: &mut [f64], w: &[f64], s: f64) {
    let (head, tail) = d.split_at_mut(w.len());
    for (x, v) in head.iter_mut().zip(w) {
        *x = v * s;
    }
    tail.fill(0.0);
}

/// DTREVC with SIDE = 'R', HOWMNY = 'A': the n right eigenvectors of the
/// n x n Schur form `t` (standardized 2x2 blocks) into `vr` (n x n). A complex
/// pair `lambda = wr +- i wi` (2x2 block in rows/columns j, j+1) gets the
/// real part in column j and the imaginary part in column j+1. Each vector is
/// scaled so that its largest component has `|re| + |im| = 1`.
///
/// Purpose: Eigenvector step of MB05MY.
/// Rationale: Faithful port of the reference back-substitution, so vectors
/// match LAPACK in scaling and sign.
/// Constraints: Only SIDE = 'R', HOWMNY = 'A' (no back-transformation).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtrevc_right(t: MatRef<'_, f64>, mut vr: MatMut<'_, f64>) {
    let n = t.nrows();
    assert!(t.ncols() == n && vr.nrows() == n && vr.ncols() == n);
    if n == 0 {
        return;
    }
    let unfl = SAFE_MIN;
    let ulp = PRECISION;
    let smlnum = unfl * (n as f64 / ulp);
    let bignum = (1.0 - ulp) / smlnum;
    // 1-norms of the strictly upper triangular columns.
    let cn: Vec<f64> = (0..n).map(|j| (0..j).map(|i| t[(i, j)].abs()).sum()).collect();
    let mut w1 = vec![0.0; n];
    let mut w2 = vec![0.0; n];
    // 1-based ki, is as in the Fortran.
    let mut ip: i32 = 0;
    let mut is = n;
    for ki in (1..=n).rev() {
        if ip == 1 {
            ip = 0;
            continue;
        }
        if ki > 1 && t[(ki - 1, ki - 2)] != 0.0 {
            ip = -1;
        }
        let wr = t[(ki - 1, ki - 1)];
        let wi = if ip != 0 { t[(ki - 1, ki - 2)].abs().sqrt() * t[(ki - 2, ki - 1)].abs().sqrt() } else { 0.0 };
        let smin = (ulp * (wr.abs() + wi.abs())).max(smlnum);
        if ip == 0 {
            w1[ki - 1] = 1.0;
            for k in 1..ki {
                w1[k - 1] = -t[(k - 1, ki - 1)];
            }
            let mut jnxt = ki as isize - 1;
            let mut j = ki as isize - 1;
            while j >= 1 {
                if j > jnxt {
                    j -= 1;
                    continue;
                }
                let ju = j as usize;
                let mut j1 = ju;
                jnxt = j - 1;
                if ju > 1 && t[(ju - 1, ju - 2)] != 0.0 {
                    j1 = ju - 1;
                    jnxt = j - 2;
                }
                if j1 == ju {
                    let r = dlaln2(false, smin, 1.0, t.submatrix(ju - 1, ju - 1, 1, 1), 1.0, 1.0, &w1[ju - 1..ju], wr);
                    let (mut x, mut scale) = (r.x[0], r.scale);
                    if r.xnorm > 1.0 && cn[ju - 1] > bignum / r.xnorm {
                        x /= r.xnorm;
                        scale /= r.xnorm;
                    }
                    if scale != 1.0 {
                        w1[..ki].iter_mut().for_each(|v| *v *= scale);
                    }
                    w1[ju - 1] = x;
                    axpy_col(t, ju - 1, ju - 1, x, &mut w1);
                } else {
                    let r = dlaln2(false, smin, 1.0, t.submatrix(ju - 2, ju - 2, 2, 2), 1.0, 1.0, &w1[ju - 2..ju], wr);
                    let (mut x, mut scale) = (r.x, r.scale);
                    if r.xnorm > 1.0 {
                        let beta = cn[ju - 2].max(cn[ju - 1]);
                        if beta > bignum / r.xnorm {
                            x[0] /= r.xnorm;
                            x[1] /= r.xnorm;
                            scale /= r.xnorm;
                        }
                    }
                    if scale != 1.0 {
                        w1[..ki].iter_mut().for_each(|v| *v *= scale);
                    }
                    w1[ju - 2] = x[0];
                    w1[ju - 1] = x[1];
                    axpy_col(t, ju - 2, ju - 2, x[0], &mut w1);
                    axpy_col(t, ju - 2, ju - 1, x[1], &mut w1);
                }
                j -= 1;
            }
            let mut ii = 0;
            for k in 0..ki {
                if w1[k].abs() > w1[ii].abs() {
                    ii = k;
                }
            }
            let remax = 1.0 / w1[ii].abs();
            with_mat_col(vr.as_mut(), is - 1, |d| fill_scaled(d, &w1[..ki], remax));
        } else {
            if t[(ki - 2, ki - 1)].abs() >= t[(ki - 1, ki - 2)].abs() {
                w1[ki - 2] = 1.0;
                w2[ki - 1] = wi / t[(ki - 2, ki - 1)];
            } else {
                w1[ki - 2] = -wi / t[(ki - 1, ki - 2)];
                w2[ki - 1] = 1.0;
            }
            w1[ki - 1] = 0.0;
            w2[ki - 2] = 0.0;
            for k in 1..ki - 1 {
                w1[k - 1] = -w1[ki - 2] * t[(k - 1, ki - 2)];
                w2[k - 1] = -w2[ki - 1] * t[(k - 1, ki - 1)];
            }
            let mut jnxt = ki as isize - 2;
            let mut j = ki as isize - 2;
            while j >= 1 {
                if j > jnxt {
                    j -= 1;
                    continue;
                }
                let ju = j as usize;
                let mut j1 = ju;
                jnxt = j - 1;
                if ju > 1 && t[(ju - 1, ju - 2)] != 0.0 {
                    j1 = ju - 1;
                    jnxt = j - 2;
                }
                if j1 == ju {
                    let b = [[w1[ju - 1], w2[ju - 1]], [0.0, 0.0]];
                    let (mut x, mut scale, xnorm) = dlaln2_complex(smin, t.submatrix(ju - 1, ju - 1, 1, 1), b, wr, wi);
                    if xnorm > 1.0 && cn[ju - 1] > bignum / xnorm {
                        x[0][0] /= xnorm;
                        x[0][1] /= xnorm;
                        scale /= xnorm;
                    }
                    if scale != 1.0 {
                        w1[..ki].iter_mut().for_each(|v| *v *= scale);
                        w2[..ki].iter_mut().for_each(|v| *v *= scale);
                    }
                    w1[ju - 1] = x[0][0];
                    w2[ju - 1] = x[0][1];
                    axpy_col(t, ju - 1, ju - 1, x[0][0], &mut w1);
                    axpy_col(t, ju - 1, ju - 1, x[0][1], &mut w2);
                } else {
                    let b = [[w1[ju - 2], w2[ju - 2]], [w1[ju - 1], w2[ju - 1]]];
                    let (mut x, mut scale, xnorm) = dlaln2_complex(smin, t.submatrix(ju - 2, ju - 2, 2, 2), b, wr, wi);
                    if xnorm > 1.0 {
                        let beta = cn[ju - 2].max(cn[ju - 1]);
                        if beta > bignum / xnorm {
                            let rec = 1.0 / xnorm;
                            for r in x.iter_mut() {
                                for v in r.iter_mut() {
                                    *v *= rec;
                                }
                            }
                            scale *= rec;
                        }
                    }
                    if scale != 1.0 {
                        w1[..ki].iter_mut().for_each(|v| *v *= scale);
                        w2[..ki].iter_mut().for_each(|v| *v *= scale);
                    }
                    w1[ju - 2] = x[0][0];
                    w1[ju - 1] = x[1][0];
                    w2[ju - 2] = x[0][1];
                    w2[ju - 1] = x[1][1];
                    axpy_col(t, ju - 2, ju - 2, x[0][0], &mut w1);
                    axpy_col(t, ju - 2, ju - 1, x[1][0], &mut w1);
                    axpy_col(t, ju - 2, ju - 2, x[0][1], &mut w2);
                    axpy_col(t, ju - 2, ju - 1, x[1][1], &mut w2);
                }
                j -= 1;
            }
            let mut emax = 0.0f64;
            for k in 0..ki {
                emax = emax.max(w1[k].abs() + w2[k].abs());
            }
            let remax = 1.0 / emax;
            with_mat_col(vr.as_mut(), is - 2, |d| fill_scaled(d, &w1[..ki], remax));
            with_mat_col(vr.as_mut(), is - 1, |d| fill_scaled(d, &w2[..ki], remax));
        }
        is -= 1;
        if ip != 0 {
            is -= 1;
        }
        if ip == -1 {
            ip = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    #[test]
    fn eigenvectors_satisfy_definition() {
        // Real eigenvalues 1 and 4, complex pair 2 +- 3i (standardized block).
        let t = mat![
            [1.0, 0.5, -0.3, 0.7],
            [0.0, 2.0, 1.5, 0.2],
            [0.0, -6.0, 2.0, -0.4],
            [0.0, 0.0, 0.0, 4.0]
        ];
        let mut v = Mat::<f64>::zeros(4, 4);
        dtrevc_right(t.as_ref(), v.as_mut());
        let tv: Mat<f64> = &t * &v;
        for (j, lam) in [(0usize, 1.0), (3, 4.0)] {
            for i in 0..4 {
                assert!((tv[(i, j)] - lam * v[(i, j)]).abs() < 1e-13);
            }
        }
        // T (x + i y) = (2 + 3i)(x + i y) with x, y in columns 1, 2.
        for i in 0..4 {
            assert!((tv[(i, 1)] - (2.0 * v[(i, 1)] - 3.0 * v[(i, 2)])).abs() < 1e-13);
            assert!((tv[(i, 2)] - (3.0 * v[(i, 1)] + 2.0 * v[(i, 2)])).abs() < 1e-13);
        }
    }
}
