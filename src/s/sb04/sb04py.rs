//! SB04PY: solve the discrete-time Sylvester equation
//! `op(A)*X*op(B) + ISGN*X = scale*C` with A, B in real Schur form (SSS-SB04PY).
//! Reference: Req: SSS-SB04PY, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlaln2::dlaln2;
use crate::s::sb04::sb04px::sb04px;
use crate::types::Trans;
use faer::{Mat, MatMut, MatRef};

/// Outputs of [`sb04py`] besides the solution written into `C`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb04pyResult {
    /// Scale factor `<= 1` chosen to avoid overflow in `X`.
    pub scale: f64,
    /// Fortran INFO = 1: A and `-ISGN*B` have almost reciprocal eigenvalues,
    /// so perturbed values were used (a warning, not an error).
    pub perturbed: bool,
}

/// Sum of `f(t)` for `t = 0..n`, in order (DDOT semantics).
fn dot(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    (0..n).map(f).sum()
}

/// Multiply all of C and the given 1-based DWORK ranges `(start, len)` by `s`.
fn rescale(c: &mut MatMut<'_, f64>, s: f64, dw: &mut [f64], ranges: &[(usize, usize)]) {
    for j in 0..c.ncols() {
        for i in 0..c.nrows() {
            c[(i, j)] *= s;
        }
    }
    for &(st, len) in ranges {
        for v in &mut dw[st - 1..st - 1 + len] {
            *v *= s;
        }
    }
}

/// Purpose: SB04PY solves `op(A)*X*op(B) + isgn*X = scale*C` for X, overwriting `c`.
/// Rationale: The block back-substitution of the Fortran is ported faithfully,
/// using DLALN2 for 2x1/1x2 blocks and SB04PX for 2x2 blocks.
/// Assumptions: `a` (M x M) and `b` (N x N) are upper quasi-triangular in Schur canonical form.
/// Reference: Req: SSS-SB04PY, plans/20261218_173616_complete-slicot-port.md
pub fn sb04py(
    trana: Trans,
    tranb: Trans,
    isgn: i32,
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mut c: MatMut<'_, f64>,
) -> Result<Sb04pyResult> {
    let m = a.nrows();
    let n = b.nrows();
    if isgn != 1 && isgn != -1 {
        return Err(Error::IllegalArgument("ISGN"));
    }
    if a.ncols() != m {
        return Err(Error::IllegalArgument("A"));
    }
    if b.ncols() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut res = Sb04pyResult { scale: 1.0, perturbed: false };
    if m == 0 || n == 0 {
        return Ok(res);
    }
    let notrna = trana == Trans::No;
    let notrnb = tranb == Trans::No;
    let eps = PRECISION;
    let smlnum = SAFE_MIN * (m * n) as f64 / eps;
    let bignum = 1.0 / smlnum;
    let maxabs = |x: MatRef<'_, f64>| {
        let mut v: f64 = 0.0;
        for j in 0..x.ncols() {
            for i in 0..x.nrows() {
                v = v.max(x[(i, j)].abs());
            }
        }
        v
    };
    let smin = smlnum.max(eps * maxabs(a)).max(eps * maxabs(b));
    let sgn = isgn as f64;
    let aa = |i: usize, j: usize| a[(i - 1, j - 1)];
    let bb = |i: usize, j: usize| b[(i - 1, j - 1)];
    let mut dw = vec![0.0; 2 * m];

    // 1x1 block solve shared by all four cases.
    let solve11 = |vec: f64, akk: f64, bll: f64, res: &mut Sb04pyResult| -> (f64, f64) {
        let mut scaloc = 1.0;
        let mut a11 = akk * bll + sgn;
        let mut da11 = a11.abs();
        if da11 <= smin {
            a11 = smin;
            da11 = smin;
            res.perturbed = true;
        }
        let db = vec.abs();
        if da11 < 1.0 && db > 1.0 && db > bignum * da11 {
            scaloc = 1.0 / db;
        }
        ((vec * scaloc) / a11, scaloc)
    };
    let a2 = |k1: usize| a.submatrix(k1 - 1, k1 - 1, 2, 2);
    let b2 = |l1: usize| b.submatrix(l1 - 1, l1 - 1, 2, 2);
    let px = |tl: bool, tr: bool, k1: usize, l1: usize, v: [[f64; 2]; 2], res: &mut Sb04pyResult| -> ([[f64; 2]; 2], f64) {
        let vm = Mat::from_fn(2, 2, |i, j| v[i][j]);
        let mut x = Mat::<f64>::zeros(2, 2);
        let r = sb04px(tl, tr, isgn, a2(k1), b2(l1), vm.as_ref(), x.as_mut()).expect("valid 2x2 blocks");
        if r.perturbed {
            res.perturbed = true;
        }
        ([[x[(0, 0)], x[(0, 1)]], [x[(1, 0)], x[(1, 1)]]], r.scale)
    };

    macro_rules! cc {
        ($i:expr, $j:expr) => {
            c[($i - 1, $j - 1)]
        };
    }

    if notrna && notrnb {
        let mut lnext = 1;
        for l in 1..=n {
            if l < lnext {
                continue;
            }
            let l1 = l;
            let mut l2 = l;
            if l != n {
                if bb(l + 1, l) != 0.0 {
                    l2 = l + 1;
                }
                lnext = l2 + 1;
            }
            let mut knext = m;
            for k in (1..=m).rev() {
                if k > knext {
                    continue;
                }
                let k2 = k;
                let mut k1 = k;
                if k != 1 {
                    if aa(k, k - 1) != 0.0 {
                        k1 = k - 1;
                    }
                    knext = k1 - 1;
                }
                let mnk1 = (k1 + 1).min(m);
                let mnk2 = (k2 + 1).min(m);
                let p11 = dot(m - k2, |t| aa(k1, mnk2 + t) * cc!(mnk2 + t, l1));
                dw[k1 - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l1));
                if l1 == l2 && k1 == k2 {
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let (x, s) = solve11(v, aa(k1, k1), bb(l1, l1), &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(k1, m - k1 + 1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x;
                } else if l1 == l2 && k1 != k2 {
                    let p21 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l1));
                    dw[k2 - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l1));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + t - 1]);
                    let v2 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1));
                    let r = dlaln2(false, smin, bb(l1, l1), a2(k1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(k1, m - k1 + 1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k2, l1) = r.x[1];
                } else if l1 != l2 && k1 == k2 {
                    let p12 = dot(m - k1, |t| aa(k1, mnk1 + t) * cc!(mnk1 + t, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l2, l1));
                    dw[k1 + m - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + m + t - 1]);
                    let v2 = cc!(k1, l2) - (sumr + p11 * bb(l1, l2) + p12 * bb(l2, l2));
                    let r = dlaln2(true, smin, aa(k1, k1), b2(l1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(k1, m - k1 + 1), (k1 + m, m - k1 + 1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k1, l2) = r.x[1];
                } else {
                    let p21 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l1));
                    let p12 = dot(m - k2, |t| aa(k1, mnk2 + t) * cc!(mnk2 + t, l2));
                    let p22 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l2));
                    dw[k2 - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l1));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v11 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l2, l1));
                    dw[k1 + m - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l2));
                    dw[k2 + m - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + m + t - 1]);
                    let v12 = cc!(k1, l2) - (sumr + p11 * bb(l1, l2) + p12 * bb(l2, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + t - 1]);
                    let v21 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1) + p22 * bb(l2, l1));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + m + t - 1]);
                    let v22 = cc!(k2, l2) - (sumr + p21 * bb(l1, l2) + p22 * bb(l2, l2));
                    let (x, s) = px(false, false, k1, l1, [[v11, v12], [v21, v22]], &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(k1, m - k1 + 1), (k1 + m, m - k1 + 1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x[0][0];
                    cc!(k1, l2) = x[0][1];
                    cc!(k2, l1) = x[1][0];
                    cc!(k2, l2) = x[1][1];
                }
            }
        }
    } else if !notrna && notrnb {
        let mut lnext = 1;
        for l in 1..=n {
            if l < lnext {
                continue;
            }
            let l1 = l;
            let mut l2 = l;
            if l != n {
                if bb(l + 1, l) != 0.0 {
                    l2 = l + 1;
                }
                lnext = l2 + 1;
            }
            let mut knext = 1;
            for k in 1..=m {
                if k < knext {
                    continue;
                }
                let k1 = k;
                let mut k2 = k;
                if k != m {
                    if aa(k + 1, k) != 0.0 {
                        k2 = k + 1;
                    }
                    knext = k2 + 1;
                }
                let p11 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l1));
                dw[k1 - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l1));
                if l1 == l2 && k1 == k2 {
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[t]);
                    let v = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let (x, s) = solve11(v, aa(k1, k1), bb(l1, l1), &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(1, k1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x;
                } else if l1 == l2 && k1 != k2 {
                    let p21 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l1));
                    dw[k2 - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l1));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[t]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[t]);
                    let v2 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1));
                    let r = dlaln2(true, smin, bb(l1, l1), a2(k1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(1, k2)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k2, l1) = r.x[1];
                } else if l1 != l2 && k1 == k2 {
                    let p12 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l2));
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[t]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l2, l1));
                    dw[k1 + m - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l2));
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[m + t]);
                    let v2 = cc!(k1, l2) - (sumr + p11 * bb(l1, l2) + p12 * bb(l2, l2));
                    let r = dlaln2(true, smin, aa(k1, k1), b2(l1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(1, k1), (m + 1, k1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k1, l2) = r.x[1];
                } else {
                    let p21 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l1));
                    let p12 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l2));
                    let p22 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l2));
                    dw[k2 - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l1));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[t]);
                    let v11 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l2, l1));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[t]);
                    let v21 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1) + p22 * bb(l2, l1));
                    dw[k1 + m - 1] = dot(l1 - 1, |t| cc!(k1, 1 + t) * bb(1 + t, l2));
                    dw[k2 + m - 1] = dot(l1 - 1, |t| cc!(k2, 1 + t) * bb(1 + t, l2));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[m + t]);
                    let v12 = cc!(k1, l2) - (sumr + p11 * bb(l1, l2) + p12 * bb(l2, l2));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[m + t]);
                    let v22 = cc!(k2, l2) - (sumr + p21 * bb(l1, l2) + p22 * bb(l2, l2));
                    let (x, s) = px(true, false, k1, l1, [[v11, v12], [v21, v22]], &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(1, k2), (m + 1, k2)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x[0][0];
                    cc!(k1, l2) = x[0][1];
                    cc!(k2, l1) = x[1][0];
                    cc!(k2, l2) = x[1][1];
                }
            }
        }
    } else if !notrna && !notrnb {
        let mut lnext = n;
        for l in (1..=n).rev() {
            if l > lnext {
                continue;
            }
            let l2 = l;
            let mut l1 = l;
            if l != 1 {
                if bb(l, l - 1) != 0.0 {
                    l1 = l - 1;
                }
                lnext = l1 - 1;
            }
            let mut knext = 1;
            for k in 1..=m {
                if k < knext {
                    continue;
                }
                let k1 = k;
                let mut k2 = k;
                if k != m {
                    if aa(k + 1, k) != 0.0 {
                        k2 = k + 1;
                    }
                    knext = k2 + 1;
                }
                let mnl1 = (l1 + 1).min(n);
                let mnl2 = (l2 + 1).min(n);
                let p11 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l1));
                dw[k1 - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l1, mnl2 + t));
                if l1 == l2 && k1 == k2 {
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[t]);
                    let v = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let (x, s) = solve11(v, aa(k1, k1), bb(l1, l1), &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(1, k1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x;
                } else if l1 == l2 && k1 != k2 {
                    let p21 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l1));
                    dw[k2 - 1] = dot(n - l1, |t| cc!(k2, mnl1 + t) * bb(l1, mnl1 + t));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[t]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[t]);
                    let v2 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1));
                    let r = dlaln2(true, smin, bb(l1, l1), a2(k1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(1, k2)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k2, l1) = r.x[1];
                } else if l1 != l2 && k1 == k2 {
                    let p12 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l2));
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[t]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l1, l2));
                    dw[k1 + m - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l2, mnl2 + t));
                    let sumr = dot(k1, |t| aa(1 + t, k1) * dw[m + t]);
                    let v2 = cc!(k1, l2) - (sumr + p11 * bb(l2, l1) + p12 * bb(l2, l2));
                    let r = dlaln2(false, smin, aa(k1, k1), b2(l1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(1, k1), (m + 1, k1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k1, l2) = r.x[1];
                } else {
                    let p21 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l1));
                    let p12 = dot(k1 - 1, |t| aa(1 + t, k1) * cc!(1 + t, l2));
                    let p22 = dot(k1 - 1, |t| aa(1 + t, k2) * cc!(1 + t, l2));
                    dw[k2 - 1] = dot(n - l2, |t| cc!(k2, mnl2 + t) * bb(l1, mnl2 + t));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[t]);
                    let v11 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l1, l2));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[t]);
                    let v21 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1) + p22 * bb(l1, l2));
                    dw[k1 + m - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l2, mnl2 + t));
                    dw[k2 + m - 1] = dot(n - l2, |t| cc!(k2, mnl2 + t) * bb(l2, mnl2 + t));
                    let sumr = dot(k2, |t| aa(1 + t, k1) * dw[m + t]);
                    let v12 = cc!(k1, l2) - (sumr + p11 * bb(l2, l1) + p12 * bb(l2, l2));
                    let sumr = dot(k2, |t| aa(1 + t, k2) * dw[m + t]);
                    let v22 = cc!(k2, l2) - (sumr + p21 * bb(l2, l1) + p22 * bb(l2, l2));
                    let (x, s) = px(true, true, k1, l1, [[v11, v12], [v21, v22]], &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(1, k2), (m + 1, k2)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x[0][0];
                    cc!(k1, l2) = x[0][1];
                    cc!(k2, l1) = x[1][0];
                    cc!(k2, l2) = x[1][1];
                }
            }
        }
    } else {
        let mut lnext = n;
        for l in (1..=n).rev() {
            if l > lnext {
                continue;
            }
            let l2 = l;
            let mut l1 = l;
            if l != 1 {
                if bb(l, l - 1) != 0.0 {
                    l1 = l - 1;
                }
                lnext = l1 - 1;
            }
            let mut knext = m;
            for k in (1..=m).rev() {
                if k > knext {
                    continue;
                }
                let k2 = k;
                let mut k1 = k;
                if k != 1 {
                    if aa(k, k - 1) != 0.0 {
                        k1 = k - 1;
                    }
                    knext = k1 - 1;
                }
                let mnk1 = (k1 + 1).min(m);
                let mnk2 = (k2 + 1).min(m);
                let mnl1 = (l1 + 1).min(n);
                let mnl2 = (l2 + 1).min(n);
                let p11 = dot(m - k2, |t| aa(k1, mnk2 + t) * cc!(mnk2 + t, l1));
                dw[k1 - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l1, mnl2 + t));
                if l1 == l2 && k1 == k2 {
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let (x, s) = solve11(v, aa(k1, k1), bb(l1, l1), &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(k1, m - k1 + 1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x;
                } else if l1 == l2 && k1 != k2 {
                    let p21 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l1));
                    dw[k2 - 1] = dot(n - l1, |t| cc!(k2, mnl1 + t) * bb(l1, mnl1 + t));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + t - 1]);
                    let v2 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1));
                    let r = dlaln2(false, smin, bb(l1, l1), a2(k1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(k1, m - k1 + 1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k2, l1) = r.x[1];
                } else if l1 != l2 && k1 == k2 {
                    let p12 = dot(m - k1, |t| aa(k1, mnk1 + t) * cc!(mnk1 + t, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v1 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l1, l2));
                    dw[k1 + m - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l2, mnl2 + t));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + m + t - 1]);
                    let v2 = cc!(k1, l2) - (sumr + p11 * bb(l2, l1) + p12 * bb(l2, l2));
                    let r = dlaln2(false, smin, aa(k1, k1), b2(l1), 1.0, 1.0, &[v1, v2], -sgn);
                    res.perturbed |= r.perturbed;
                    if r.scale != 1.0 {
                        rescale(&mut c, r.scale, &mut dw, &[(k1, m - k1 + 1), (k1 + m, m - k1 + 1)]);
                        res.scale *= r.scale;
                    }
                    cc!(k1, l1) = r.x[0];
                    cc!(k1, l2) = r.x[1];
                } else {
                    let p21 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l1));
                    let p12 = dot(m - k2, |t| aa(k1, mnk2 + t) * cc!(mnk2 + t, l2));
                    let p22 = dot(m - k2, |t| aa(k2, mnk2 + t) * cc!(mnk2 + t, l2));
                    dw[k2 - 1] = dot(n - l2, |t| cc!(k2, mnl2 + t) * bb(l1, mnl2 + t));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + t - 1]);
                    let v11 = cc!(k1, l1) - (sumr + p11 * bb(l1, l1) + p12 * bb(l1, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + t - 1]);
                    let v21 = cc!(k2, l1) - (sumr + p21 * bb(l1, l1) + p22 * bb(l1, l2));
                    dw[k1 + m - 1] = dot(n - l2, |t| cc!(k1, mnl2 + t) * bb(l2, mnl2 + t));
                    dw[k2 + m - 1] = dot(n - l2, |t| cc!(k2, mnl2 + t) * bb(l2, mnl2 + t));
                    let sumr = dot(m - k1 + 1, |t| aa(k1, k1 + t) * dw[k1 + m + t - 1]);
                    let v12 = cc!(k1, l2) - (sumr + p11 * bb(l2, l1) + p12 * bb(l2, l2));
                    let sumr = dot(m - k1 + 1, |t| aa(k2, k1 + t) * dw[k1 + m + t - 1]);
                    let v22 = cc!(k2, l2) - (sumr + p21 * bb(l2, l1) + p22 * bb(l2, l2));
                    let (x, s) = px(false, true, k1, l1, [[v11, v12], [v21, v22]], &mut res);
                    if s != 1.0 {
                        rescale(&mut c, s, &mut dw, &[(k1, m - k1 + 1), (k1 + m, m - k1 + 1)]);
                        res.scale *= s;
                    }
                    cc!(k1, l1) = x[0][0];
                    cc!(k1, l2) = x[0][1];
                    cc!(k2, l1) = x[1][0];
                    cc!(k2, l2) = x[1][1];
                }
            }
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::matmul::matmul;
    use faer::{Accum, Par};

    fn op(t: Trans, x: MatRef<'_, f64>) -> Mat<f64> {
        if t == Trans::No { x.to_owned() } else { x.transpose().to_owned() }
    }

    fn check(a: &Mat<f64>, b: &Mat<f64>) {
        let m = a.nrows();
        let n = b.nrows();
        let c0 = Mat::from_fn(m, n, |i, j| 1.0 + i as f64 - 0.5 * j as f64 + 0.1 * (i * j) as f64);
        for ta in [Trans::No, Trans::Yes] {
            for tb in [Trans::No, Trans::Yes] {
                for isgn in [1, -1] {
                    let mut x = c0.clone();
                    let r = sb04py(ta, tb, isgn, a.as_ref(), b.as_ref(), x.as_mut()).unwrap();
                    assert!(!r.perturbed);
                    let mut ax = Mat::<f64>::zeros(m, n);
                    matmul(ax.as_mut(), Accum::Replace, op(ta, a.as_ref()).as_ref(), x.as_ref(), 1.0, Par::Seq);
                    let mut lhs = Mat::<f64>::zeros(m, n);
                    matmul(lhs.as_mut(), Accum::Replace, ax.as_ref(), op(tb, b.as_ref()).as_ref(), 1.0, Par::Seq);
                    for j in 0..n {
                        for i in 0..m {
                            let res = lhs[(i, j)] + isgn as f64 * x[(i, j)] - r.scale * c0[(i, j)];
                            assert!(res.abs() < 1e-12, "{ta:?} {tb:?} {isgn} residual {res}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_blocks() {
        // A: 2x2 block then 1x1 then 2x2 block; B: 1x1 then 2x2 block.
        let a = faer::mat![
            [0.5, 1.2, 0.3, -0.4, 0.2],
            [-0.7, 0.5, 0.1, 0.6, -0.3],
            [0.0, 0.0, 2.0, 0.5, 0.1],
            [0.0, 0.0, 0.0, -1.5, 0.8],
            [0.0, 0.0, 0.0, -0.3, -1.5]
        ];
        let b = faer::mat![[0.3, 0.4, -0.2], [0.0, 1.1, 0.9], [0.0, -0.6, 1.1]];
        check(&a, &b);
        let b2 = faer::mat![[1.1, 0.9, 0.2], [-0.6, 1.1, 0.4], [0.0, 0.0, 0.3]];
        check(&a, &b2);
    }

    #[test]
    fn empty_and_bad_isgn() {
        let a = Mat::<f64>::zeros(0, 0);
        let b = Mat::<f64>::identity(2, 2);
        let mut c = Mat::<f64>::zeros(0, 2);
        assert_eq!(sb04py(Trans::No, Trans::No, 1, a.as_ref(), b.as_ref(), c.as_mut()).unwrap().scale, 1.0);
        assert!(sb04py(Trans::No, Trans::No, 0, a.as_ref(), b.as_ref(), c.as_mut()).is_err());
    }
}
