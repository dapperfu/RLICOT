//! DLALN2: solve `(ca*op(A) - wr*D)*X = scale*B` for a 1-by-1 or 2-by-2 `A`
//! and a real right-hand side, ported from reference LAPACK (complete
//! pivoting and perturbation behaviour matter to callers).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use faer::MatRef;

/// Result of [`dlaln2`]. `perturbed` is LAPACK's INFO = 1 (the system was
/// nearly singular and was perturbed by `smin`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dlaln2 {
    /// Solution (only `x[0]` is meaningful when `A` is 1-by-1).
    pub x: [f64; 2],
    pub scale: f64,
    pub xnorm: f64,
    pub perturbed: bool,
}

// LAPACK IPIVOT columns, 0-based, and the swap flags.
const IPIVOT: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]];
const RSWAP: [bool; 4] = [false, true, false, true];
const ZSWAP: [bool; 4] = [false, false, true, true];

/// Purpose: small block solver for Schur-form Lyapunov/Sylvester routines.
/// Rationale: only the real case (LAPACK NW = 1, WI = 0) is ported; SLICOT's
/// callers in this crate use no other.
/// Reference: plans/20261218_173616_complete-slicot-port.md
///
/// `a` is NA-by-NA with NA in {1, 2}; `b` has NA entries; `ltrans` selects `op(A) = A'`.
pub fn dlaln2(ltrans: bool, smin: f64, ca: f64, a: MatRef<'_, f64>, d1: f64, d2: f64, b: &[f64], wr: f64) -> Dlaln2 {
    let na = a.nrows();
    assert!((na == 1 || na == 2) && a.ncols() == na && b.len() >= na);
    let smlnum = 2.0 * SAFE_MIN;
    let bignum = 1.0 / smlnum;
    let smini = smin.max(smlnum);
    let mut r = Dlaln2 { x: [0.0; 2], scale: 1.0, xnorm: 0.0, perturbed: false };
    if na == 1 {
        let mut csr = ca * a[(0, 0)] - wr * d1;
        let mut cnorm = csr.abs();
        if cnorm < smini {
            csr = smini;
            cnorm = smini;
            r.perturbed = true;
        }
        let bnorm = b[0].abs();
        if cnorm < 1.0 && bnorm > 1.0 && bnorm > bignum * cnorm {
            r.scale = 1.0 / bnorm;
        }
        r.x[0] = (b[0] * r.scale) / csr;
        r.xnorm = r.x[0].abs();
        return r;
    }
    // CRV is CR in column-major order: CR11, CR21, CR12, CR22.
    let (c12, c21) = if ltrans { (ca * a[(1, 0)], ca * a[(0, 1)]) } else { (ca * a[(0, 1)], ca * a[(1, 0)]) };
    let crv = [ca * a[(0, 0)] - wr * d1, c21, c12, ca * a[(1, 1)] - wr * d2];
    let mut cmax = 0.0;
    let mut icmax = usize::MAX;
    for (j, v) in crv.iter().enumerate() {
        if v.abs() > cmax {
            cmax = v.abs();
            icmax = j;
        }
    }
    if cmax < smini {
        let bnorm = b[0].abs().max(b[1].abs());
        if smini < 1.0 && bnorm > 1.0 && bnorm > bignum * smini {
            r.scale = 1.0 / bnorm;
        }
        let temp = r.scale / smini;
        r.x = [temp * b[0], temp * b[1]];
        r.xnorm = temp * bnorm;
        r.perturbed = true;
        return r;
    }
    let ur11 = crv[icmax];
    let cr21 = crv[IPIVOT[icmax][1]];
    let ur12 = crv[IPIVOT[icmax][2]];
    let cr22 = crv[IPIVOT[icmax][3]];
    let ur11r = 1.0 / ur11;
    let lr21 = ur11r * cr21;
    let mut ur22 = cr22 - ur12 * lr21;
    if ur22.abs() < smini {
        ur22 = smini;
        r.perturbed = true;
    }
    let (br1, mut br2) = if RSWAP[icmax] { (b[1], b[0]) } else { (b[0], b[1]) };
    br2 -= lr21 * br1;
    let bbnd = (br1 * (ur22 * ur11r)).abs().max(br2.abs());
    if bbnd > 1.0 && ur22.abs() < 1.0 && bbnd >= bignum * ur22.abs() {
        r.scale = 1.0 / bbnd;
    }
    let xr2 = (br2 * r.scale) / ur22;
    let xr1 = (r.scale * br1) * ur11r - xr2 * (ur11r * ur12);
    r.x = if ZSWAP[icmax] { [xr2, xr1] } else { [xr1, xr2] };
    r.xnorm = xr1.abs().max(xr2.abs());
    if r.xnorm > 1.0 && cmax > 1.0 && r.xnorm > bignum / cmax {
        let temp = cmax / bignum;
        r.x = [r.x[0] * temp, r.x[1] * temp];
        r.xnorm *= temp;
        r.scale *= temp;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn solves_2x2() {
        let a = mat![[0.5, 2.0], [-3.0, 0.5]];
        let b = [1.0, -2.0];
        for lt in [false, true] {
            let s = dlaln2(lt, 1e-300, 0.7, a.as_ref(), 1.0, 1.0, &b, 1.0);
            let op = |i: usize, j: usize| if lt { a[(j, i)] } else { a[(i, j)] };
            for i in 0..2 {
                let lhs = 0.7 * (op(i, 0) * s.x[0] + op(i, 1) * s.x[1]) - s.x[i];
                assert!((lhs - s.scale * b[i]).abs() < 1e-14);
            }
            assert!(!s.perturbed && s.scale == 1.0);
        }
    }

    #[test]
    fn solves_1x1_and_perturbs() {
        let s = dlaln2(false, 0.0, 2.0, mat![[3.0]].as_ref(), 1.0, 1.0, &[10.0], 1.0);
        assert!((s.x[0] - 2.0).abs() < 1e-15);
        let s = dlaln2(false, 1e-3, 1.0, mat![[1.0]].as_ref(), 1.0, 1.0, &[1.0], 1.0);
        assert!(s.perturbed && (s.x[0] - 1e3).abs() < 1e-9);
        let z = mat![[1.0, 0.0], [0.0, 1.0]];
        assert!(dlaln2(false, 1e-3, 1.0, z.as_ref(), 1.0, 1.0, &[1.0, 1.0], 1.0).perturbed);
    }

    #[test]
    fn one_by_one() {
        let a = mat![[3.0]];
        let r = dlaln2(false, 0.0, 2.0, a.as_ref(), 1.0, 1.0, &[10.0], 1.0);
        assert!((r.x[0] - 2.0).abs() < 1e-15 && r.scale == 1.0 && !r.perturbed);
    }

    #[test]
    fn two_by_two_both_orientations() {
        let a = mat![[1.0, 2.0], [3.0, 4.0]];
        for lt in [false, true] {
            let b = [5.0, 6.0];
            let r = dlaln2(lt, 0.0, 1.0, a.as_ref(), 1.0, 1.0, &b, -1.0);
            // (op(A) + I) x = b
            let m = |i: usize, j: usize| if lt { a[(j, i)] } else { a[(i, j)] } + if i == j { 1.0 } else { 0.0 };
            for i in 0..2 {
                let lhs = m(i, 0) * r.x[0] + m(i, 1) * r.x[1];
                assert!((lhs - b[i]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn singular_is_perturbed() {
        let a = mat![[1.0, 1.0], [1.0, 1.0]];
        let r = dlaln2(false, 1e-3, 1.0, a.as_ref(), 1.0, 1.0, &[1.0, 1.0], 0.0);
        assert!(r.perturbed);
    }
}
