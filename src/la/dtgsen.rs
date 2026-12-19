//! DTGSEN (IJOB = 0, WANTQ = false, WANTZ = true): reorder a real generalized
//! Schur form so that selected eigenvalues lead.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgges::dgges;
use crate::m::mb02::{mb02uu, mb02uv};
use faer::{Mat, MatMut, MatRef};

/// Result of [`dtgsen`].
#[derive(Debug, Clone)]
pub struct Tgsen {
    /// Number of selected eigenvalues, now leading (a complex pair counts 2).
    pub sdim: usize,
    /// Real parts of the eigenvalue numerators, in the new order.
    pub alphar: Vec<f64>,
    /// Imaginary parts of the eigenvalue numerators.
    pub alphai: Vec<f64>,
    /// Eigenvalue denominators.
    pub beta: Vec<f64>,
}

/// Purpose: Move the eigenvalues for which `select(alphar, alphai, beta)` holds
/// to the top of the generalized Schur pair `(s, t)` (as produced by
/// [`dgges`]) by orthogonal equivalence, accumulating the right transformation
/// into `z` (`z <- z * Z'`); the left one is not accumulated.
/// Rationale: Adjacent blocks are swapped as in LAPACK DTGEX2 (direct method:
/// generalized Sylvester solve by complete-pivoting LU, then two QR
/// factorizations); swapped 2x2 blocks are re-standardized by [`dgges`].
/// Constraints: A swap whose residual exceeds `20 eps ||(S,T)||` is rejected
/// with `Computation { info: n + 3 }` (DGGES INFO = N+3); if after
/// reordering the leading eigenvalues no longer satisfy `select`,
/// `Computation { info: n + 2 }` is returned (DGGES INFO = N+2).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dtgsen(
    select: impl Fn(f64, f64, f64) -> bool,
    mut s: MatMut<'_, f64>,
    mut t: MatMut<'_, f64>,
    mut z: MatMut<'_, f64>,
) -> Result<Tgsen> {
    let n = s.nrows();
    if s.ncols() != n {
        return Err(Error::IllegalArgument("S"));
    }
    if t.nrows() != n || t.ncols() != n {
        return Err(Error::IllegalArgument("T"));
    }
    if z.ncols() != n {
        return Err(Error::IllegalArgument("Z"));
    }
    let bsize = |s: &MatMut<'_, f64>, k: usize| if k + 1 < n && s[(k + 1, k)] != 0.0 { 2 } else { 1 };
    let (mut ks, mut k) = (0usize, 0usize);
    while k < n {
        let nb = bsize(&s, k);
        let (ar, ai, be) = block_eig(s.as_ref(), t.as_ref(), k, nb);
        if select(ar[0], ai[0], be[0]) {
            let mut here = k;
            let mut nbc = nb;
            while here > ks {
                let pnb = if here >= 2 && s[(here - 1, here - 2)] != 0.0 { 2 } else { 1 };
                swap(s.as_mut(), t.as_mut(), z.as_mut(), here - pnb, pnb, nbc)?;
                here -= pnb;
                if bsize(&s, here) != nbc {
                    return Err(Error::Computation { info: n as i32 + 3, reason: "reordering failed" });
                }
                nbc = bsize(&s, here);
            }
            ks += nb;
        }
        k += nb;
    }
    let (mut alphar, mut alphai, mut beta) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut k = 0;
    while k < n {
        let nb = bsize(&s, k);
        let (ar, ai, be) = block_eig(s.as_ref(), t.as_ref(), k, nb);
        for i in 0..nb {
            alphar[k + i] = ar[i];
            alphai[k + i] = ai[i];
            beta[k + i] = be[i];
        }
        k += nb;
    }
    if (0..ks).any(|i| !select(alphar[i], alphai[i], beta[i])) {
        return Err(Error::Computation { info: n as i32 + 2, reason: "reordered eigenvalues no longer satisfy the selection" });
    }
    Ok(Tgsen { sdim: ks, alphar, alphai, beta })
}

/// Eigenvalues `(alphar, alphai, beta)` of the 1x1 or standardized 2x2 block at `k`, in LAPACK form.
fn block_eig(s: MatRef<'_, f64>, t: MatRef<'_, f64>, k: usize, nb: usize) -> ([f64; 2], [f64; 2], [f64; 2]) {
    if nb == 1 {
        return ([s[(k, k)], 0.0], [0.0; 2], [t[(k, k)], 0.0]);
    }
    let j = k;
    let (a11, a12, a21, a22) = (s[(j, j)], s[(j, j + 1)], s[(j + 1, j)], s[(j + 1, j + 1)]);
    let (b11, b12, b22) = (t[(j, j)], t[(j, j + 1)], t[(j + 1, j + 1)]);
    let qa = b11 * b22;
    let qb = a11 * b22 + a22 * b11 - a21 * b12;
    let qc = a11 * a22 - a12 * a21;
    let disc = qb * qb - 4.0 * qa * qc;
    if qa != 0.0 && disc < 0.0 {
        let wr = qb / (2.0 * qa);
        let wi = (-disc).sqrt() / (2.0 * qa.abs());
        ([wr * b11, wr * b22], [wi * b11.abs(), -wi * b22.abs()], [b11, b22])
    } else {
        // Infinite or real pair in a 2x2 block: report the diagonal ratios.
        ([a11, a22], [0.0; 2], [b11, b22])
    }
}

/// Apply `(s, t) <- (ql' (s, t) w)` on rows/cols `j..j+m`, and `z <- z w`.
fn apply(mut s: MatMut<'_, f64>, mut t: MatMut<'_, f64>, mut z: MatMut<'_, f64>, j: usize, ql: MatRef<'_, f64>, w: MatRef<'_, f64>) {
    let n = s.nrows();
    let m = ql.nrows();
    for x in [s.as_mut(), t.as_mut()] {
        let mut x = x;
        let rows = ql.transpose() * x.as_ref().submatrix(j, j, m, n - j);
        x.as_mut().submatrix_mut(j, j, m, n - j).copy_from(&rows);
        let cols = x.as_ref().submatrix(0, j, j + m, m) * w;
        x.as_mut().submatrix_mut(0, j, j + m, m).copy_from(&cols);
    }
    let zr = z.nrows();
    let cols = z.as_ref().submatrix(0, j, zr, m) * w;
    z.as_mut().submatrix_mut(0, j, zr, m).copy_from(&cols);
}

/// Re-standardize the 2x2 block at `k` with [`dgges`].
fn standardize(mut s: MatMut<'_, f64>, mut t: MatMut<'_, f64>, z: MatMut<'_, f64>, k: usize) -> Result<()> {
    let mut sb = s.as_ref().submatrix(k, k, 2, 2).to_owned();
    let mut tb = t.as_ref().submatrix(k, k, 2, 2).to_owned();
    let g = dgges(sb.as_mut(), tb.as_mut())?;
    apply(s.as_mut(), t.as_mut(), z, k, g.q.as_ref(), g.z.as_ref());
    s.as_mut().submatrix_mut(k, k, 2, 2).copy_from(&sb);
    t.as_mut().submatrix_mut(k, k, 2, 2).copy_from(&tb);
    t[(k + 1, k)] = 0.0;
    Ok(())
}

/// DTGEX2: swap the adjacent blocks of orders `n1` (at `j1`) and `n2`.
fn swap(mut s: MatMut<'_, f64>, mut t: MatMut<'_, f64>, mut z: MatMut<'_, f64>, j1: usize, n1: usize, n2: usize) -> Result<()> {
    let n = s.nrows();
    let m = n1 + n2;
    let fail = Error::Computation { info: n as i32 + 3, reason: "reordering failed" };
    let sb = s.as_ref().submatrix(j1, j1, m, m).to_owned();
    let tb = t.as_ref().submatrix(j1, j1, m, m).to_owned();
    let mut dnorm = 0.0f64;
    for j in 0..m {
        for i in 0..m {
            dnorm = dnorm.hypot(sb[(i, j)]).hypot(tb[(i, j)]);
        }
    }
    let thresh = (20.0 * EPS * dnorm).max(f64::MIN_POSITIVE / EPS);
    // S11 R - L S22 = scale S12, T11 R - L T22 = scale T12, unknowns
    // vec(R) (index i + n1 j) then vec(L).
    let k = n1 * n2;
    let mut kmat = Mat::<f64>::zeros(2 * k, 2 * k);
    let mut rhs = vec![0.0; 2 * k];
    for (blk, x) in [&sb, &tb].into_iter().enumerate() {
        for j in 0..n2 {
            for i in 0..n1 {
                let row = blk * k + i + n1 * j;
                rhs[row] = x[(i, n1 + j)];
                for p in 0..n1 {
                    kmat[(row, p + n1 * j)] += x[(i, p)];
                }
                for p in 0..n2 {
                    kmat[(row, k + i + n1 * p)] -= x[(n1 + p, n1 + j)];
                }
            }
        }
    }
    let f = mb02uv(kmat.as_mut())?;
    let scale = mb02uu(kmat.as_ref(), &mut rhs, &f.ipiv, &f.jpiv)?;
    let r = |i: usize, j: usize| rhs[i + n1 * j];
    let l = |i: usize, j: usize| rhs[k + i + n1 * j];
    let li = Mat::from_fn(m, n2, |i, j| if i < n1 { -l(i, j) } else if i - n1 == j { scale } else { 0.0 });
    let ql = li.qr().compute_Q();
    let irt = Mat::from_fn(m, n1, |i, j| if i < n1 { if i == j { scale } else { 0.0 } } else { r(j, i - n1) });
    let qir = irt.qr().compute_Q();
    let w = Mat::from_fn(m, m, |i, j| if j < n2 { qir[(i, n1 + j)] } else { qir[(i, j - n2)] });
    if ql.nrows() != m || ql.ncols() != m || qir.ncols() != m {
        return Err(fail);
    }
    // Strong stability test on the transformed block before committing.
    let ns = ql.transpose() * &sb * &w;
    let nt = ql.transpose() * &tb * &w;
    let mut res = 0.0f64;
    for j in 0..n2 {
        for i in n2..m {
            res = res.max(ns[(i, j)].abs()).max(nt[(i, j)].abs());
        }
    }
    for j in 0..m {
        for i in j + 1..m {
            if !(j < n2 && i >= n2) && !(n2 == 2 && j == 0 && i == 1) && !(n1 == 2 && j == n2 && i == n2 + 1) {
                res = res.max(nt[(i, j)].abs());
            }
        }
    }
    if !(res <= thresh) {
        return Err(fail);
    }
    apply(s.as_mut(), t.as_mut(), z.as_mut(), j1, ql.as_ref(), w.as_ref());
    for j in 0..n2 {
        for i in n2..m {
            s[(j1 + i, j1 + j)] = 0.0;
            t[(j1 + i, j1 + j)] = 0.0;
        }
    }
    if n2 == 2 {
        standardize(s.as_mut(), t.as_mut(), z.as_mut(), j1)?;
    }
    if n1 == 2 {
        standardize(s.as_mut(), t.as_mut(), z.as_mut(), j1 + n2)?;
    }
    if n2 == 1 && n1 == 1 {
        t[(j1 + 1, j1)] = 0.0;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::DenseSolveCore;

    fn check(n: usize, seed: u64, sel: impl Fn(f64, f64, f64) -> bool + Copy) {
        let mut st = seed;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let a0 = Mat::from_fn(n, n, |_, _| rnd());
        let b0 = Mat::from_fn(n, n, |_, _| rnd());
        let (mut s, mut t) = (a0.clone(), b0.clone());
        let g = dgges(s.as_mut(), t.as_mut()).unwrap();
        let mut z = g.z.clone();
        let want = (0..n).filter(|&i| sel(g.alphar[i], g.alphai[i], g.beta[i])).count();
        let r = dtgsen(sel, s.as_mut(), t.as_mut(), z.as_mut()).unwrap();
        assert_eq!(r.sdim, want);
        // Z orthogonal, (S, T) in Schur form, and A Z = Q S with Q = B Z T^-1.
        let ztz = z.transpose() * &z;
        assert!((ztz - Mat::<f64>::identity(n, n)).norm_max() < 1e-12);
        for j in 0..n {
            for i in j + 1..n {
                assert_eq!(t[(i, j)], 0.0);
                if i > j + 1 {
                    assert_eq!(s[(i, j)], 0.0);
                }
            }
        }
        let bz = &b0 * &z;
        let tinv = t.as_ref().partial_piv_lu().inverse();
        let q = &bz * &tinv;
        let res = &a0 * &z - &q * &s;
        assert!(res.norm_max() < 1e-10, "{}", res.norm_max());
        for i in 0..r.sdim {
            assert!(sel(r.alphar[i], r.alphai[i], r.beta[i]));
        }
    }

    #[test]
    fn reorders() {
        let stable = |ar: f64, ai: f64, b: f64| ar.hypot(ai) < b.abs();
        let neg = |ar: f64, _ai: f64, b: f64| ar * b < 0.0;
        for seed in 1..8 {
            check(6, seed, stable);
            check(7, seed, neg);
        }
    }
}
