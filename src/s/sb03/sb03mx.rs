//! SB03MX: real discrete Lyapunov equation `op(A)'*X*op(A) - X = scale*C`
//! with `A` in real Schur form (SSS-SB03MX).

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::dlaln2::dlaln2;
use crate::s::sb03::sb03mv;
use crate::s::sb04::sb04px;
use crate::types::{Trans, Uplo};
use faer::{Mat, MatMut, MatRef};

/// Outputs of [`sb03mx`] besides `X` (written over `C`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sb03mxResult {
    /// Scale factor `<= 1` chosen to prevent overflow of `X`.
    pub scale: f64,
    /// Fortran INFO = 1: `A` has almost reciprocal eigenvalues; perturbed
    /// values were used (`A` is unchanged).
    pub perturbed: bool,
}

/// SB03MX: solve `op(A)'*X*op(A) - X = scale*C` for symmetric `X`, where
/// `A` is upper quasi-triangular in Schur canonical form and `C` symmetric.
/// `op(A) = A` for `Trans::No`, `A'` for `Trans::Yes`. The solution
/// overwrites `c`. Entries of `A` below the first subdiagonal are not referenced.
///
/// Purpose: discrete-time Bartels-Stewart kernel for the Lyapunov solvers.
/// Rationale: Ported faithfully block by block, since the order of the
/// small solves and the scaling determine the result.
/// Reference: Req: SSS-SB03MX, plans/20261218_173616_complete-slicot-port.md
pub fn sb03mx(trana: Trans, a: MatRef<'_, f64>, mut c: MatMut<'_, f64>) -> Result<Sb03mxResult> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if c.nrows() != n || c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    let mut res = Sb03mxResult { scale: 1.0, perturbed: false };
    if n == 0 {
        return Ok(res);
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN * (n * n) as f64 / eps;
    let bignum = 1.0 / smlnum;
    let mut anrm = 0.0f64;
    for j in 0..n {
        for i in 0..n.min(j + 2) {
            anrm = anrm.max(a[(i, j)].abs());
        }
    }
    let smin = smlnum.max(eps * anrm);
    let mut dw = vec![0.0f64; 2 * n];

    // 1-based accessors, mirroring the Fortran.
    macro_rules! aa {
        ($i:expr, $j:expr) => {
            a[($i - 1, $j - 1)]
        };
    }
    macro_rules! cc {
        ($i:expr, $j:expr) => {
            c[($i - 1, $j - 1)]
        };
    }
    macro_rules! w {
        ($i:expr) => {
            dw[$i - 1]
        };
    }
    fn sum(r: std::ops::RangeInclusive<usize>, f: impl Fn(usize) -> f64) -> f64 {
        r.fold(0.0, |s, i| s + f(i))
    }
    let blk = |r: usize, cidx: usize| a.submatrix(r - 1, cidx - 1, 2, 2);

    // Apply a scale factor to all of C and the first `m` workspace entries.
    macro_rules! rescale {
        ($s:expr, $m:expr) => {
            if $s != 1.0 {
                for j in 0..n {
                    for i in 0..n {
                        c[(i, j)] *= $s;
                    }
                }
                for v in dw[..$m].iter_mut() {
                    *v *= $s;
                }
                res.scale *= $s;
            }
        };
    }
    // Scalar case shared by both directions.
    let scalar = |akk: f64, all: f64, v: f64, pert: &mut bool| -> (f64, f64) {
        let mut scaloc = 1.0;
        let mut a11 = akk * all - 1.0;
        let mut da11 = a11.abs();
        if da11 <= smin {
            a11 = smin;
            da11 = smin;
            *pert = true;
        }
        let db = v.abs();
        if da11 < 1.0 && db > 1.0 && db > bignum * da11 {
            scaloc = 1.0 / db;
        }
        ((v * scaloc) / a11, scaloc)
    };
    // 2x2 block solve shared by both directions.
    let block22 = |k1: usize, l1: usize, ltr: bool, vec: &Mat<f64>, x: &mut Mat<f64>| -> Result<(f64, bool)> {
        if k1 == l1 {
            let t = if ltr { Trans::Yes } else { Trans::No };
            let s = sb03mv(t, Uplo::Upper, blk(k1, k1), vec.as_ref())?;
            x.copy_from(&s.x);
            x[(1, 0)] = x[(0, 1)];
            Ok((s.scale, s.perturbed))
        } else {
            let s = sb04px(!ltr, ltr, -1, blk(k1, k1), blk(l1, l1), vec.as_ref(), x.as_mut())?;
            Ok((s.scale, s.perturbed))
        }
    };

    let mut vec = Mat::<f64>::zeros(2, 2);
    let mut x = Mat::<f64>::zeros(2, 2);

    if trana == Trans::No {
        let mut lnext = 1;
        for l in 1..=n {
            if l < lnext {
                continue;
            }
            let l1 = l;
            let mut l2 = l;
            if l < n {
                if aa!(l + 1, l) != 0.0 {
                    l2 += 1;
                }
                lnext = l2 + 1;
            }
            w!(l1) = 0.0;
            w!(n + l1) = 0.0;
            // DSYMV('Lower') with C(1:l1-1, 1:l1-1).
            for i in 1..l1 {
                let sym = |j: usize| if i >= j { cc!(i, j) } else { cc!(j, i) };
                w!(i) = sum(1..=l1 - 1, |j| sym(j) * aa!(j, l1));
                w!(n + i) = sum(1..=l1 - 1, |j| sym(j) * aa!(j, l2));
            }
            let mut knext = l;
            for k in l..=n {
                if k < knext {
                    continue;
                }
                let k1 = k;
                let mut k2 = k;
                if k < n {
                    if aa!(k + 1, k) != 0.0 {
                        k2 += 1;
                    }
                    knext = k2 + 1;
                }
                if l1 == l2 && k1 == k2 {
                    w!(k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l1));
                    let v = cc!(k1, l1)
                        - (sum(1..=k1, |i| aa!(i, k1) * w!(i))
                            + aa!(l1, l1) * sum(1..=k1 - 1, |i| aa!(i, k1) * cc!(i, l1)));
                    let (x11, s) = scalar(aa!(k1, k1), aa!(l1, l1), v, &mut res.perturbed);
                    rescale!(s, n);
                    cc!(k1, l1) = x11;
                    cc!(l1, k1) = x11;
                } else if l1 == l2 {
                    w!(k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l1));
                    w!(k2) = sum(1..=l1 - 1, |j| cc!(k2, j) * aa!(j, l1));
                    let all = aa!(l1, l1);
                    let b = [
                        cc!(k1, l1) - (sum(1..=k2, |i| aa!(i, k1) * w!(i)) + all * sum(1..=k1 - 1, |i| aa!(i, k1) * cc!(i, l1))),
                        cc!(k2, l1) - (sum(1..=k2, |i| aa!(i, k2) * w!(i)) + all * sum(1..=k1 - 1, |i| aa!(i, k2) * cc!(i, l1))),
                    ];
                    let s = dlaln2(true, smin, all, blk(k1, k1), 1.0, 1.0, &b, 1.0);
                    res.perturbed |= s.perturbed;
                    rescale!(s.scale, n);
                    cc!(k1, l1) = s.x[0];
                    cc!(k2, l1) = s.x[1];
                    cc!(l1, k1) = s.x[0];
                    cc!(l1, k2) = s.x[1];
                } else if k1 == k2 {
                    w!(k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l1));
                    w!(n + k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l2));
                    let p11 = sum(1..=k1 - 1, |i| aa!(i, k1) * cc!(i, l1));
                    let p12 = sum(1..=k1 - 1, |i| aa!(i, k1) * cc!(i, l2));
                    let b = [
                        cc!(k1, l1) - (sum(1..=k1, |i| aa!(i, k1) * w!(i)) + p11 * aa!(l1, l1) + p12 * aa!(l2, l1)),
                        cc!(k1, l2) - (sum(1..=k1, |i| aa!(i, k1) * w!(n + i)) + p11 * aa!(l1, l2) + p12 * aa!(l2, l2)),
                    ];
                    let s = dlaln2(true, smin, aa!(k1, k1), blk(l1, l1), 1.0, 1.0, &b, 1.0);
                    res.perturbed |= s.perturbed;
                    rescale!(s.scale, 2 * n);
                    cc!(k1, l1) = s.x[0];
                    cc!(k1, l2) = s.x[1];
                    cc!(l1, k1) = s.x[0];
                    cc!(l2, k1) = s.x[1];
                } else {
                    w!(k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l1));
                    w!(k2) = sum(1..=l1 - 1, |j| cc!(k2, j) * aa!(j, l1));
                    w!(n + k1) = sum(1..=l1 - 1, |j| cc!(k1, j) * aa!(j, l2));
                    w!(n + k2) = sum(1..=l1 - 1, |j| cc!(k2, j) * aa!(j, l2));
                    let p = |kk: usize, ll: usize| sum(1..=k1 - 1, |i| aa!(i, kk) * cc!(i, ll));
                    let (p11, p12, p21, p22) = (p(k1, l1), p(k1, l2), p(k2, l1), p(k2, l2));
                    vec[(0, 0)] = cc!(k1, l1) - (sum(1..=k2, |i| aa!(i, k1) * w!(i)) + p11 * aa!(l1, l1) + p12 * aa!(l2, l1));
                    vec[(0, 1)] = cc!(k1, l2) - (sum(1..=k2, |i| aa!(i, k1) * w!(n + i)) + p11 * aa!(l1, l2) + p12 * aa!(l2, l2));
                    vec[(1, 0)] = cc!(k2, l1) - (sum(1..=k2, |i| aa!(i, k2) * w!(i)) + p21 * aa!(l1, l1) + p22 * aa!(l2, l1));
                    vec[(1, 1)] = cc!(k2, l2) - (sum(1..=k2, |i| aa!(i, k2) * w!(n + i)) + p21 * aa!(l1, l2) + p22 * aa!(l2, l2));
                    let (s, pert) = block22(k1, l1, false, &vec, &mut x)?;
                    res.perturbed |= pert;
                    rescale!(s, 2 * n);
                    cc!(k1, l1) = x[(0, 0)];
                    cc!(k1, l2) = x[(0, 1)];
                    cc!(k2, l1) = x[(1, 0)];
                    cc!(k2, l2) = x[(1, 1)];
                    if k1 != l1 {
                        cc!(l1, k1) = x[(0, 0)];
                        cc!(l2, k1) = x[(0, 1)];
                        cc!(l1, k2) = x[(1, 0)];
                        cc!(l2, k2) = x[(1, 1)];
                    }
                }
            }
        }
    } else {
        let mut lnext = n;
        for l in (1..=n).rev() {
            if l > lnext {
                continue;
            }
            let mut l1 = l;
            let l2 = l;
            if l > 1 {
                if aa!(l, l - 1) != 0.0 {
                    l1 -= 1;
                    w!(l1) = 0.0;
                    w!(n + l1) = 0.0;
                }
                lnext = l1 - 1;
            }
            // DSYMV('Upper') with C(l2+1:n, l2+1:n).
            for i in l2 + 1..=n {
                let sym = |j: usize| if i <= j { cc!(i, j) } else { cc!(j, i) };
                w!(i) = sum(l2 + 1..=n, |j| sym(j) * aa!(l1, j));
                w!(n + i) = sum(l2 + 1..=n, |j| sym(j) * aa!(l2, j));
            }
            let mut knext = l;
            for k in (1..=l).rev() {
                if k > knext {
                    continue;
                }
                let mut k1 = k;
                let k2 = k;
                if k > 1 {
                    if aa!(k, k - 1) != 0.0 {
                        k1 -= 1;
                    }
                    knext = k1 - 1;
                }
                if l1 == l2 && k1 == k2 {
                    w!(k1) = sum(l1 + 1..=n, |j| cc!(k1, j) * aa!(l1, j));
                    let v = cc!(k1, l1)
                        - (sum(k1..=n, |j| aa!(k1, j) * w!(j))
                            + sum(k1 + 1..=n, |j| aa!(k1, j) * cc!(j, l1)) * aa!(l1, l1));
                    let (x11, s) = scalar(aa!(k1, k1), aa!(l1, l1), v, &mut res.perturbed);
                    rescale!(s, n);
                    cc!(k1, l1) = x11;
                    cc!(l1, k1) = x11;
                } else if l1 == l2 {
                    w!(k1) = sum(l1 + 1..=n, |j| cc!(k1, j) * aa!(l1, j));
                    w!(k2) = sum(l1 + 1..=n, |j| cc!(k2, j) * aa!(l1, j));
                    let all = aa!(l1, l1);
                    let b = [
                        cc!(k1, l1) - (sum(k1..=n, |j| aa!(k1, j) * w!(j)) + sum(k2 + 1..=n, |j| aa!(k1, j) * cc!(j, l1)) * all),
                        cc!(k2, l1) - (sum(k1..=n, |j| aa!(k2, j) * w!(j)) + sum(k2 + 1..=n, |j| aa!(k2, j) * cc!(j, l1)) * all),
                    ];
                    let s = dlaln2(false, smin, all, blk(k1, k1), 1.0, 1.0, &b, 1.0);
                    res.perturbed |= s.perturbed;
                    rescale!(s.scale, n);
                    cc!(k1, l1) = s.x[0];
                    cc!(k2, l1) = s.x[1];
                    cc!(l1, k1) = s.x[0];
                    cc!(l1, k2) = s.x[1];
                } else if k1 == k2 {
                    w!(k1) = sum(l2 + 1..=n, |j| cc!(k1, j) * aa!(l1, j));
                    w!(n + k1) = sum(l2 + 1..=n, |j| cc!(k1, j) * aa!(l2, j));
                    let p11 = sum(k1 + 1..=n, |j| aa!(k1, j) * cc!(j, l1));
                    let p12 = sum(k1 + 1..=n, |j| aa!(k1, j) * cc!(j, l2));
                    let b = [
                        cc!(k1, l1) - (sum(k1..=n, |j| aa!(k1, j) * w!(j)) + p11 * aa!(l1, l1) + p12 * aa!(l1, l2)),
                        cc!(k1, l2) - (sum(k1..=n, |j| aa!(k1, j) * w!(n + j)) + p11 * aa!(l2, l1) + p12 * aa!(l2, l2)),
                    ];
                    let s = dlaln2(false, smin, aa!(k1, k1), blk(l1, l1), 1.0, 1.0, &b, 1.0);
                    res.perturbed |= s.perturbed;
                    rescale!(s.scale, 2 * n);
                    cc!(k1, l1) = s.x[0];
                    cc!(k1, l2) = s.x[1];
                    cc!(l1, k1) = s.x[0];
                    cc!(l2, k1) = s.x[1];
                } else {
                    w!(k1) = sum(l2 + 1..=n, |j| cc!(k1, j) * aa!(l1, j));
                    w!(k2) = sum(l2 + 1..=n, |j| cc!(k2, j) * aa!(l1, j));
                    w!(n + k1) = sum(l2 + 1..=n, |j| cc!(k1, j) * aa!(l2, j));
                    w!(n + k2) = sum(l2 + 1..=n, |j| cc!(k2, j) * aa!(l2, j));
                    let p = |kk: usize, ll: usize| sum(k2 + 1..=n, |j| aa!(kk, j) * cc!(j, ll));
                    let (p11, p12, p21, p22) = (p(k1, l1), p(k1, l2), p(k2, l1), p(k2, l2));
                    vec[(0, 0)] = cc!(k1, l1) - (sum(k1..=n, |j| aa!(k1, j) * w!(j)) + p11 * aa!(l1, l1) + p12 * aa!(l1, l2));
                    vec[(0, 1)] = cc!(k1, l2) - (sum(k1..=n, |j| aa!(k1, j) * w!(n + j)) + p11 * aa!(l2, l1) + p12 * aa!(l2, l2));
                    vec[(1, 0)] = cc!(k2, l1) - (sum(k1..=n, |j| aa!(k2, j) * w!(j)) + p21 * aa!(l1, l1) + p22 * aa!(l1, l2));
                    vec[(1, 1)] = cc!(k2, l2) - (sum(k1..=n, |j| aa!(k2, j) * w!(n + j)) + p21 * aa!(l2, l1) + p22 * aa!(l2, l2));
                    let (s, pert) = block22(k1, l1, true, &vec, &mut x)?;
                    res.perturbed |= pert;
                    rescale!(s, 2 * n);
                    cc!(k1, l1) = x[(0, 0)];
                    cc!(k1, l2) = x[(0, 1)];
                    cc!(k2, l1) = x[(1, 0)];
                    cc!(k2, l2) = x[(1, 1)];
                    if k1 != l1 {
                        cc!(l1, k1) = x[(0, 0)];
                        cc!(l2, k1) = x[(0, 1)];
                        cc!(l1, k2) = x[(1, 0)];
                        cc!(l2, k2) = x[(1, 1)];
                    }
                }
            }
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn check(a: &Mat<f64>) {
        let n = a.nrows();
        let c0 = Mat::from_fn(n, n, |i, j| 1.0 + (i + j) as f64 + if i == j { 3.0 } else { 0.0 });
        for tr in [Trans::No, Trans::Yes] {
            let mut x = c0.clone();
            let r = sb03mx(tr, a.as_ref(), x.as_mut()).unwrap();
            let op = if tr == Trans::Yes { a.transpose().to_owned() } else { a.clone() };
            let res: Mat<f64> = op.transpose() * &x * &op - &x - &c0 * r.scale;
            assert!(res.norm_max() < 1e-12, "{tr:?} {}", res.norm_max());
            assert!((&x - x.transpose()).norm_max() < 1e-14 && !r.perturbed);
        }
    }

    #[test]
    fn mixed_blocks() {
        check(&mat![[0.5]]);
        check(&mat![[0.3, 0.6], [-0.4, 0.3]]);
        // 1x1, 2x2, 1x1, 2x2 diagonal blocks.
        check(&mat![
            [0.5, 0.2, -0.1, 0.3, 0.1, 0.2],
            [0.0, 0.2, 0.7, 0.1, -0.2, 0.4],
            [0.0, -0.3, 0.2, 0.5, 0.1, 0.1],
            [0.0, 0.0, 0.0, -0.6, 0.3, 0.2],
            [0.0, 0.0, 0.0, 0.0, 0.1, 0.5],
            [0.0, 0.0, 0.0, 0.0, -0.4, 0.1],
        ]);
    }

    #[test]
    fn perturbed_and_errors() {
        let mut c = mat![[1.0]];
        assert!(sb03mx(Trans::No, mat![[1.0]].as_ref(), c.as_mut()).unwrap().perturbed);
        let mut c = Mat::<f64>::zeros(2, 2);
        assert!(sb03mx(Trans::No, mat![[1.0]].as_ref(), c.as_mut()).is_err());
    }
}
