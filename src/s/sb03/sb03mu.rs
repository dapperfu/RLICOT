//! SB03MU: small discrete-time Sylvester equation `isgn*op(TL)*X*op(TR) - X = scale*B` (SSS-SB03MU).

use crate::error::{Error, Result};
use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::types::Trans;
use faer::{Mat, MatRef};

/// Solution of a small (at most 2-by-2) Sylvester or Lyapunov equation.
#[derive(Debug, Clone)]
pub struct SmallSolution {
    /// The solution `X`.
    pub x: Mat<f64>,
    /// Scale factor `<= 1` chosen to avoid overflow.
    pub scale: f64,
    /// Infinity norm of `X`.
    pub xnorm: f64,
    /// Fortran INFO = 1: the equation was nearly singular and was perturbed.
    pub perturbed: bool,
}

/// Purpose: Gaussian elimination with complete pivoting on an N-by-N system, shared by SB03MU, SB03MV and SB03MW.
/// Rationale: Faithful port of the Fortran loops so pivot choice, perturbation and scaling match.
/// Constraints: `fac` is the scaling factor of the caller (4 for 3x3, 8 for 4x4).
/// Reference: Req: SSS-SB03MU, plans/20261218_173616_complete-slicot-port.md
pub(crate) fn gecp_solve<const N: usize>(
    mut t: [[f64; N]; N],
    mut b: [f64; N],
    smin: f64,
    fac: f64,
) -> ([f64; N], f64, bool) {
    let smlnum = SAFE_MIN / PRECISION;
    let mut perturbed = false;
    let mut jpiv = [0usize; N];
    for i in 0..N - 1 {
        let (mut xmax, mut ipsv, mut jpsv) = (0.0, i, i);
        for ip in i..N {
            for jp in i..N {
                if t[ip][jp].abs() >= xmax {
                    xmax = t[ip][jp].abs();
                    ipsv = ip;
                    jpsv = jp;
                }
            }
        }
        if ipsv != i {
            t.swap(ipsv, i);
            b.swap(ipsv, i);
        }
        if jpsv != i {
            for row in t.iter_mut() {
                row.swap(jpsv, i);
            }
        }
        jpiv[i] = jpsv;
        if t[i][i].abs() < smin {
            perturbed = true;
            t[i][i] = smin;
        }
        for j in i + 1..N {
            t[j][i] /= t[i][i];
            b[j] -= t[j][i] * b[i];
            for k in i + 1..N {
                t[j][k] -= t[j][i] * t[i][k];
            }
        }
    }
    if t[N - 1][N - 1].abs() < smin {
        t[N - 1][N - 1] = smin;
    }
    let mut scale = 1.0;
    if (0..N).any(|k| (fac * smlnum) * b[k].abs() > t[k][k].abs()) {
        scale = (1.0 / fac) / b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
    let mut x = [0.0; N];
    for k in (0..N).rev() {
        let temp = 1.0 / t[k][k];
        x[k] = b[k] * temp;
        for j in k + 1..N {
            x[k] -= (temp * t[k][j]) * x[j];
        }
    }
    for k in (0..N - 1).rev() {
        if jpiv[k] != k {
            x.swap(k, jpiv[k]);
        }
    }
    (x, scale, perturbed)
}

fn maxabs(t: MatRef<'_, f64>) -> f64 {
    let mut m = 0.0f64;
    for j in 0..t.ncols() {
        for i in 0..t.nrows() {
            m = m.max(t[(i, j)].abs());
        }
    }
    m
}

/// SB03MU: solve `isgn*op(TL)*X*op(TR) - X = scale*B` for `X` (`n1 x n2`,
/// `n1, n2 <= 2`), where `TL` is `n1 x n1`, `TR` is `n2 x n2`, `isgn = ±1`.
/// `perturbed` is set when `TL` and `TR` have almost reciprocal eigenvalues.
///
/// Purpose: Building block of the discrete-time Lyapunov/Sylvester solvers.
/// Rationale: Ported faithfully (LU with complete pivoting of the 1, 2 or 4 unknown system).
/// Reference: Req: SSS-SB03MU, plans/20261218_173616_complete-slicot-port.md
pub fn sb03mu(
    ltranl: Trans,
    ltranr: Trans,
    isgn: i32,
    tl: MatRef<'_, f64>,
    tr: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
) -> Result<SmallSolution> {
    let (n1, n2) = (tl.nrows(), tr.nrows());
    if isgn != 1 && isgn != -1 {
        return Err(Error::IllegalArgument("ISGN"));
    }
    if n1 > 2 || tl.ncols() != n1 {
        return Err(Error::IllegalArgument("TL"));
    }
    if n2 > 2 || tr.ncols() != n2 {
        return Err(Error::IllegalArgument("TR"));
    }
    if b.nrows() != n1 || b.ncols() != n2 {
        return Err(Error::IllegalArgument("B"));
    }
    let mut x = Mat::<f64>::zeros(n1, n2);
    if n1 == 0 || n2 == 0 {
        return Ok(SmallSolution { x, scale: 1.0, xnorm: 0.0, perturbed: false });
    }
    let eps = PRECISION;
    let smlnum = SAFE_MIN / eps;
    let sgn = isgn as f64;
    let tlt = ltranl == Trans::Yes;
    let trt = ltranr == Trans::Yes;
    let mut scale = 1.0;
    let mut perturbed = false;
    if n1 == 1 && n2 == 1 {
        let mut tau1 = sgn * tl[(0, 0)] * tr[(0, 0)] - 1.0;
        let mut bet = tau1.abs();
        if bet <= smlnum {
            tau1 = smlnum;
            bet = smlnum;
            perturbed = true;
        }
        let gam = b[(0, 0)].abs();
        if smlnum * gam > bet {
            scale = 1.0 / gam;
        }
        x[(0, 0)] = (b[(0, 0)] * scale) / tau1;
        let xnorm = x[(0, 0)].abs();
        return Ok(SmallSolution { x, scale, xnorm, perturbed });
    }
    if n1 + n2 == 3 {
        // 2 unknowns: Fortran labels 20/30/40.
        let mut tmp = [0.0; 4];
        let mut btmp;
        let smin;
        if n1 == 1 {
            smin = (maxabs(tr) * tl[(0, 0)].abs() * eps).max(smlnum);
            let s = sgn * tl[(0, 0)];
            tmp[0] = s * tr[(0, 0)] - 1.0;
            tmp[3] = s * tr[(1, 1)] - 1.0;
            let (p, q) = if trt { ((1, 0), (0, 1)) } else { ((0, 1), (1, 0)) };
            tmp[1] = s * tr[p];
            tmp[2] = s * tr[q];
            btmp = [b[(0, 0)], b[(0, 1)]];
        } else {
            smin = (maxabs(tl) * tr[(0, 0)].abs() * eps).max(smlnum);
            let s = sgn * tr[(0, 0)];
            tmp[0] = s * tl[(0, 0)] - 1.0;
            tmp[3] = s * tl[(1, 1)] - 1.0;
            let (p, q) = if tlt { ((0, 1), (1, 0)) } else { ((1, 0), (0, 1)) };
            tmp[1] = s * tl[p];
            tmp[2] = s * tl[q];
            btmp = [b[(0, 0)], b[(1, 0)]];
        }
        const LOCU12: [usize; 4] = [2, 3, 0, 1];
        const LOCL21: [usize; 4] = [1, 0, 3, 2];
        const LOCU22: [usize; 4] = [3, 2, 1, 0];
        const XSWPIV: [bool; 4] = [false, false, true, true];
        const BSWPIV: [bool; 4] = [false, true, false, true];
        // IDAMAX: first index of the largest magnitude.
        let mut ipiv = 0;
        for k in 1..4 {
            if tmp[k].abs() > tmp[ipiv].abs() {
                ipiv = k;
            }
        }
        let mut u11 = tmp[ipiv];
        if u11.abs() <= smin {
            perturbed = true;
            u11 = smin;
        }
        let u12 = tmp[LOCU12[ipiv]];
        let l21 = tmp[LOCL21[ipiv]] / u11;
        let mut u22 = tmp[LOCU22[ipiv]] - u12 * l21;
        if u22.abs() <= smin {
            perturbed = true;
            u22 = smin;
        }
        if BSWPIV[ipiv] {
            let temp = btmp[1];
            btmp[1] = btmp[0] - l21 * temp;
            btmp[0] = temp;
        } else {
            btmp[1] -= l21 * btmp[0];
        }
        if (2.0 * smlnum) * btmp[1].abs() > u22.abs() || (2.0 * smlnum) * btmp[0].abs() > u11.abs() {
            scale = 0.5 / btmp[0].abs().max(btmp[1].abs());
            btmp[0] *= scale;
            btmp[1] *= scale;
        }
        let mut x2 = [0.0; 2];
        x2[1] = btmp[1] / u22;
        x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
        if XSWPIV[ipiv] {
            x2.swap(0, 1);
        }
        x[(0, 0)] = x2[0];
        let xnorm = if n1 == 1 {
            x[(0, 1)] = x2[1];
            x2[0].abs() + x2[1].abs()
        } else {
            x[(1, 0)] = x2[1];
            x2[0].abs().max(x2[1].abs())
        };
        return Ok(SmallSolution { x, scale, xnorm, perturbed });
    }
    // 4 unknowns: Fortran label 50. Unknowns ordered x11, x21, x12, x22.
    let smin = (eps * maxabs(tl) * maxabs(tr)).max(smlnum);
    let l = |i: usize, j: usize| if tlt { tl[(j, i)] } else { tl[(i, j)] };
    let r = |i: usize, j: usize| if trt { tr[(j, i)] } else { tr[(i, j)] };
    // Coefficient of X(k,l) in row (i,j) of op(TL)*X*op(TR): opTL(i,k)*opTR(l,j).
    let mut t16 = [[0.0; 4]; 4];
    let idx = [(0, 0), (1, 0), (0, 1), (1, 1)];
    for (row, &(i, j)) in idx.iter().enumerate() {
        for (col, &(k, m)) in idx.iter().enumerate() {
            t16[row][col] = sgn * l(i, k) * r(m, j);
        }
        t16[row][row] -= 1.0;
    }
    let btmp = [b[(0, 0)], b[(1, 0)], b[(0, 1)], b[(1, 1)]];
    let (tmp, s, p) = gecp_solve(t16, btmp, smin, 8.0);
    scale = s;
    perturbed = p;
    x[(0, 0)] = tmp[0];
    x[(1, 0)] = tmp[1];
    x[(0, 1)] = tmp[2];
    x[(1, 1)] = tmp[3];
    let xnorm = (tmp[0].abs() + tmp[2].abs()).max(tmp[1].abs() + tmp[3].abs());
    Ok(SmallSolution { x, scale, xnorm, perturbed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn residual(lt: Trans, rt: Trans, isgn: i32, tl: &Mat<f64>, tr: &Mat<f64>, b: &Mat<f64>) -> f64 {
        let s = sb03mu(lt, rt, isgn, tl.as_ref(), tr.as_ref(), b.as_ref()).unwrap();
        assert!(!s.perturbed);
        let opl = if lt == Trans::Yes { tl.transpose().to_owned() } else { tl.clone() };
        let opr = if rt == Trans::Yes { tr.transpose().to_owned() } else { tr.clone() };
        let res: Mat<f64> = (&opl * &s.x * &opr) * (isgn as f64) - &s.x - b * s.scale;
        let mut m = 0.0f64;
        for j in 0..res.ncols() {
            for i in 0..res.nrows() {
                m = m.max(res[(i, j)].abs());
            }
        }
        m
    }

    #[test]
    fn all_sizes_and_modes() {
        let t2a = mat![[0.5, 0.3], [-0.4, 0.2]];
        let t2b = mat![[1.5, -0.7], [0.2, 0.9]];
        let t1 = mat![[0.3]];
        let b22 = mat![[1.0, 2.0], [-3.0, 0.5]];
        let b12 = mat![[1.0, -2.0]];
        let b21 = mat![[1.0], [4.0]];
        let b11 = mat![[2.0]];
        for lt in [Trans::No, Trans::Yes] {
            for rt in [Trans::No, Trans::Yes] {
                for isgn in [1, -1] {
                    assert!(residual(lt, rt, isgn, &t2a, &t2b, &b22) < 1e-13);
                    assert!(residual(lt, rt, isgn, &t1, &t2b, &b12) < 1e-13);
                    assert!(residual(lt, rt, isgn, &t2a, &t1, &b21) < 1e-13);
                    assert!(residual(lt, rt, isgn, &t1, &t1, &b11) < 1e-13);
                }
            }
        }
    }

    #[test]
    fn singular_and_errors() {
        let s = sb03mu(Trans::No, Trans::No, 1, mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref()).unwrap();
        assert!(s.perturbed);
        let e = Mat::<f64>::zeros(0, 0);
        let z = sb03mu(Trans::No, Trans::No, 1, e.as_ref(), mat![[1.0]].as_ref(), Mat::<f64>::zeros(0, 1).as_ref()).unwrap();
        assert_eq!((z.scale, z.xnorm), (1.0, 0.0));
        assert!(sb03mu(Trans::No, Trans::No, 2, mat![[1.0]].as_ref(), mat![[1.0]].as_ref(), mat![[1.0]].as_ref()).is_err());
    }
}
