//! DLASY2: solve the small Sylvester equation
//! `op(TL)*X + isgn*X*op(TR) = scale*B` for N1, N2 in {1, 2}, ported from
//! reference LAPACK (pivoting and perturbation behaviour matter to callers).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Mat, MatRef};

/// Result of [`dlasy2`]. `perturbed` is LAPACK's INFO = 1 (TL and TR had
/// close eigenvalues and were perturbed to get a nonsingular system).
#[derive(Debug, Clone)]
pub struct Dlasy2 {
    pub x: Mat<f64>,
    pub scale: f64,
    pub xnorm: f64,
    pub perturbed: bool,
}

const LOCU12: [usize; 4] = [2, 3, 0, 1];
const LOCL21: [usize; 4] = [1, 0, 3, 2];
const LOCU22: [usize; 4] = [3, 2, 1, 0];
const XSWPIV: [bool; 4] = [false, false, true, true];
const BSWPIV: [bool; 4] = [false, true, false, true];

/// Purpose: elementary block solver used by Schur-form Sylvester solvers and
/// block swapping (MB03RY, DLAEXC).
/// Reference: plans/20261218_173616_complete-slicot-port.md
///
/// `tl` is N1-by-N1, `tr` is N2-by-N2, `b` is N1-by-N2, `isgn` is +1 or -1.
pub fn dlasy2(ltranl: bool, ltranr: bool, isgn: i32, tl: MatRef<'_, f64>, tr: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Dlasy2 {
    let n1 = tl.nrows();
    let n2 = tr.nrows();
    let mut x = Mat::<f64>::zeros(n1, n2);
    let mut info = false;
    if n1 == 0 || n2 == 0 {
        return Dlasy2 { x, scale: 1.0, xnorm: 0.0, perturbed: false };
    }
    let eps = f64::EPSILON;
    let smlnum = f64::MIN_POSITIVE / eps;
    let sgn = isgn as f64;
    let mut scale = 1.0;
    let xnorm;
    let tl11 = tl[(0, 0)];
    let tr11 = tr[(0, 0)];
    if n1 == 1 && n2 == 1 {
        let mut tau1 = tl11 + sgn * tr11;
        let mut bet = tau1.abs();
        if bet <= smlnum {
            tau1 = smlnum;
            bet = smlnum;
            info = true;
        }
        let gam = b[(0, 0)].abs();
        if smlnum * gam > bet {
            scale = 1.0 / gam;
        }
        x[(0, 0)] = (b[(0, 0)] * scale) / tau1;
        xnorm = x[(0, 0)].abs();
    } else if n1 == 1 || n2 == 1 {
        let mut tmp = [0.0; 4];
        let mut btmp = [0.0; 2];
        let smin;
        if n1 == 1 {
            smin = (eps * tl11.abs().max(tr11.abs()).max(tr[(0, 1)].abs()).max(tr[(1, 0)].abs()).max(tr[(1, 1)].abs())).max(smlnum);
            tmp[0] = tl11 + sgn * tr11;
            tmp[3] = tl11 + sgn * tr[(1, 1)];
            if ltranr {
                tmp[1] = sgn * tr[(1, 0)];
                tmp[2] = sgn * tr[(0, 1)];
            } else {
                tmp[1] = sgn * tr[(0, 1)];
                tmp[2] = sgn * tr[(1, 0)];
            }
            btmp = [b[(0, 0)], b[(0, 1)]];
        } else {
            smin = (eps * tr11.abs().max(tl11.abs()).max(tl[(0, 1)].abs()).max(tl[(1, 0)].abs()).max(tl[(1, 1)].abs())).max(smlnum);
            tmp[0] = tl11 + sgn * tr11;
            tmp[3] = tl[(1, 1)] + sgn * tr11;
            if ltranl {
                tmp[1] = tl[(0, 1)];
                tmp[2] = tl[(1, 0)];
            } else {
                tmp[1] = tl[(1, 0)];
                tmp[2] = tl[(0, 1)];
            }
            btmp = [b[(0, 0)], b[(1, 0)]];
        }
        let mut ipiv = 0;
        for k in 1..4 {
            if tmp[k].abs() > tmp[ipiv].abs() {
                ipiv = k;
            }
        }
        let mut u11 = tmp[ipiv];
        if u11.abs() <= smin {
            u11 = smin;
            info = true;
        }
        let u12 = tmp[LOCU12[ipiv]];
        let l21 = tmp[LOCL21[ipiv]] / u11;
        let mut u22 = tmp[LOCU22[ipiv]] - u12 * l21;
        if u22.abs() <= smin {
            u22 = smin;
            info = true;
        }
        if BSWPIV[ipiv] {
            let t = btmp[1];
            btmp[1] = btmp[0] - l21 * t;
            btmp[0] = t;
        } else {
            btmp[1] -= l21 * btmp[0];
        }
        if 2.0 * smlnum * btmp[1].abs() > u22.abs() || 2.0 * smlnum * btmp[0].abs() > u11.abs() {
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
        if n1 == 1 {
            x[(0, 1)] = x2[1];
            xnorm = x[(0, 0)].abs() + x[(0, 1)].abs();
        } else {
            x[(1, 0)] = x2[1];
            xnorm = x[(0, 0)].abs().max(x[(1, 0)].abs());
        }
    } else {
        let mut smin = 0.0f64;
        for i in 0..2 {
            for j in 0..2 {
                smin = smin.max(tr[(i, j)].abs()).max(tl[(i, j)].abs());
            }
        }
        let smin = (eps * smin).max(smlnum);
        let mut t = [[0.0f64; 4]; 4];
        t[0][0] = tl11 + sgn * tr11;
        t[1][1] = tl[(1, 1)] + sgn * tr11;
        t[2][2] = tl11 + sgn * tr[(1, 1)];
        t[3][3] = tl[(1, 1)] + sgn * tr[(1, 1)];
        let (tl12, tl21) = if ltranl { (tl[(1, 0)], tl[(0, 1)]) } else { (tl[(0, 1)], tl[(1, 0)]) };
        t[0][1] = tl12;
        t[1][0] = tl21;
        t[2][3] = tl12;
        t[3][2] = tl21;
        let (tr12, tr21) = if ltranr { (tr[(0, 1)], tr[(1, 0)]) } else { (tr[(1, 0)], tr[(0, 1)]) };
        t[0][2] = sgn * tr12;
        t[1][3] = sgn * tr12;
        t[2][0] = sgn * tr21;
        t[3][1] = sgn * tr21;
        let mut btmp = [b[(0, 0)], b[(1, 0)], b[(0, 1)], b[(1, 1)]];
        let mut jpiv = [0usize; 3];
        for i in 0..3 {
            let mut xmax = 0.0;
            let (mut ipsv, mut jpsv) = (i, i);
            for ip in i..4 {
                for jp in i..4 {
                    if t[ip][jp].abs() >= xmax {
                        xmax = t[ip][jp].abs();
                        ipsv = ip;
                        jpsv = jp;
                    }
                }
            }
            if ipsv != i {
                t.swap(ipsv, i);
                btmp.swap(ipsv, i);
            }
            if jpsv != i {
                for row in t.iter_mut() {
                    row.swap(jpsv, i);
                }
            }
            jpiv[i] = jpsv;
            if t[i][i].abs() < smin {
                info = true;
                t[i][i] = smin;
            }
            for j in i + 1..4 {
                t[j][i] /= t[i][i];
                btmp[j] -= t[j][i] * btmp[i];
                for k in i + 1..4 {
                    t[j][k] -= t[j][i] * t[i][k];
                }
            }
        }
        if t[3][3].abs() < smin {
            info = true;
            t[3][3] = smin;
        }
        if (0..4).any(|k| 8.0 * smlnum * btmp[k].abs() > t[k][k].abs()) {
            scale = 0.125 / btmp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for v in btmp.iter_mut() {
                *v *= scale;
            }
        }
        let mut tmp = [0.0; 4];
        for k in (0..4).rev() {
            let temp = 1.0 / t[k][k];
            tmp[k] = btmp[k] * temp;
            for j in k + 1..4 {
                tmp[k] -= temp * t[k][j] * tmp[j];
            }
        }
        for k in (0..3).rev() {
            if jpiv[k] != k {
                tmp.swap(k, jpiv[k]);
            }
        }
        x[(0, 0)] = tmp[0];
        x[(1, 0)] = tmp[1];
        x[(0, 1)] = tmp[2];
        x[(1, 1)] = tmp[3];
        xnorm = (tmp[0].abs() + tmp[2].abs()).max(tmp[1].abs() + tmp[3].abs());
    }
    Dlasy2 { x, scale, xnorm, perturbed: info }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    fn residual(lt: bool, rt: bool, isgn: i32, tl: &Mat<f64>, tr: &Mat<f64>, b: &Mat<f64>) {
        let r = dlasy2(lt, rt, isgn, tl.as_ref(), tr.as_ref(), b.as_ref());
        assert!(!r.perturbed && r.scale == 1.0);
        let opl: Mat<f64> = if lt { tl.transpose().to_owned() } else { tl.clone() };
        let opr: Mat<f64> = if rt { tr.transpose().to_owned() } else { tr.clone() };
        let lhs: Mat<f64> = &opl * &r.x + (&r.x * &opr) * (isgn as f64);
        for i in 0..b.nrows() {
            for j in 0..b.ncols() {
                assert!((lhs[(i, j)] - b[(i, j)]).abs() < 1e-13, "{lt} {rt} {isgn}");
            }
        }
    }

    #[test]
    fn all_sizes() {
        let tl2 = mat![[1.0, 2.0], [-3.0, 4.0]];
        let tr2 = mat![[5.0, -1.0], [2.0, 6.0]];
        let tl1 = mat![[2.5]];
        let tr1 = mat![[-0.5]];
        for &lt in &[false, true] {
            for &rt in &[false, true] {
                for &s in &[1, -1] {
                    residual(lt, rt, s, &tl1, &tr1, &mat![[3.0]]);
                    residual(lt, rt, s, &tl1, &tr2, &mat![[3.0, -1.0]]);
                    residual(lt, rt, s, &tl2, &tr1, &mat![[3.0], [7.0]]);
                    residual(lt, rt, s, &tl2, &tr2, &mat![[3.0, 1.0], [-2.0, 7.0]]);
                }
            }
        }
        let r = dlasy2(false, false, -1, tl1.as_ref(), tl1.as_ref(), mat![[1.0]].as_ref());
        assert!(r.perturbed);
    }
}
