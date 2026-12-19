//! DHSEQR (COMPZ = 'N' or 'V' with ILOZ/IHIZ = ILO/IHI) via DLAHQR with the
//! WANTT/WANTZ flags of reference LAPACK, for eigenvalues of Hessenberg matrices.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::aux::{PRECISION, SAFE_MIN};
use super::dgees::lanv2;
use super::dlarfg::dlarfg;
use faer::{Col, Mat, MatMut};

macro_rules! at {
    ($m:ident, $i:expr, $j:expr) => {
        $m[(($i) - 1, ($j) - 1)]
    };
}

/// DROT on two gathered vectors.
fn rot(x: &mut [f64], y: &mut [f64], cs: f64, sn: f64) {
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        let t = cs * *xi + sn * *yi;
        *yi = cs * *yi - sn * *xi;
        *xi = t;
    }
}

/// Purpose: DLAHQR with WANTT/WANTZ selectable, ILOZ = ILO, IHIZ = IHI (1-based indices).
/// Rationale: SLICOT calls DHSEQR('E','N') for eigenvalues only; WANTT = false restricts every
/// update to the active block, which changes rounding relative to the Schur-form path.
/// Constraints: `z` is referenced only when `wantz`. Returns the Fortran INFO (0 on success).
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn dlahqr(wantt: bool, wantz: bool, mut h: MatMut<'_, f64>, ilo: usize, ihi: usize, wr: &mut [f64], wi: &mut [f64], mut z: MatMut<'_, f64>) -> usize {
    let n = h.nrows();
    if n == 0 {
        return 0;
    }
    if ilo == ihi {
        wr[ilo - 1] = at!(h, ilo, ilo);
        wi[ilo - 1] = 0.0;
        return 0;
    }
    for j in ilo..=ihi.saturating_sub(3) {
        at!(h, j + 2, j) = 0.0;
        at!(h, j + 3, j) = 0.0;
    }
    if ilo + 2 <= ihi {
        at!(h, ihi, ihi - 2) = 0.0;
    }
    let (iloz, ihiz) = (ilo, ihi);
    let nh = ihi - ilo + 1;
    let safmin = SAFE_MIN;
    let ulp = PRECISION;
    let smlnum = safmin * (nh as f64 / ulp);
    let (mut i1, mut i2) = (1usize, n);
    let itmax = 30 * nh.max(10);
    let kexsh = 10;
    let (dat1, dat2) = (0.75, -0.4375);
    let mut kdefl = 0usize;
    let mut i = ihi;
    while i >= ilo {
        let mut l = ilo;
        let mut converged = false;
        for _its in 0..=itmax {
            let mut k = i;
            while k > l {
                if at!(h, k, k - 1).abs() <= smlnum {
                    break;
                }
                let mut tst = at!(h, k - 1, k - 1).abs() + at!(h, k, k).abs();
                if tst == 0.0 {
                    if k >= ilo + 2 {
                        tst += at!(h, k - 1, k - 2).abs();
                    }
                    if k < ihi {
                        tst += at!(h, k + 1, k).abs();
                    }
                }
                if at!(h, k, k - 1).abs() <= ulp * tst {
                    let ab = at!(h, k, k - 1).abs().max(at!(h, k - 1, k).abs());
                    let ba = at!(h, k, k - 1).abs().min(at!(h, k - 1, k).abs());
                    let aa = at!(h, k, k).abs().max((at!(h, k - 1, k - 1) - at!(h, k, k)).abs());
                    let bb = at!(h, k, k).abs().min((at!(h, k - 1, k - 1) - at!(h, k, k)).abs());
                    let s = aa + ab;
                    if ba * (ab / s) <= smlnum.max(ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                at!(h, l, l - 1) = 0.0;
            }
            if l + 1 >= i {
                converged = true;
                break;
            }
            if !wantt {
                i1 = l;
                i2 = i;
            }
            kdefl += 1;
            let (h11, h12, h21, h22);
            if kdefl % (2 * kexsh) == 0 {
                let s = at!(h, i, i - 1).abs() + at!(h, i - 1, i - 2).abs();
                h11 = dat1 * s + at!(h, i, i);
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else if kdefl % kexsh == 0 {
                let s = at!(h, l + 1, l).abs() + at!(h, l + 2, l + 1).abs();
                h11 = dat1 * s + at!(h, l, l);
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else {
                h11 = at!(h, i - 1, i - 1);
                h21 = at!(h, i, i - 1);
                h12 = at!(h, i - 1, i);
                h22 = at!(h, i, i);
            }
            let s = h11.abs() + h12.abs() + h21.abs() + h22.abs();
            let (rt1r, rt1i, rt2r, rt2i);
            if s == 0.0 {
                (rt1r, rt1i, rt2r, rt2i) = (0.0, 0.0, 0.0, 0.0);
            } else {
                let (h11, h12, h21, h22) = (h11 / s, h12 / s, h21 / s, h22 / s);
                let tr = (h11 + h22) / 2.0;
                let det = (h11 - tr) * (h22 - tr) - h12 * h21;
                let rtdisc = det.abs().sqrt();
                if det >= 0.0 {
                    rt1r = tr * s;
                    rt2r = rt1r;
                    rt1i = rtdisc * s;
                    rt2i = -rt1i;
                } else {
                    let a1 = tr + rtdisc;
                    let a2 = tr - rtdisc;
                    let r = if (a1 - h22).abs() <= (a2 - h22).abs() { a1 * s } else { a2 * s };
                    rt1r = r;
                    rt2r = r;
                    rt1i = 0.0;
                    rt2i = 0.0;
                }
            }
            let mut m = i - 2;
            let mut v = [0.0f64; 3];
            loop {
                let mut h21s = at!(h, m + 1, m);
                let mut s = (at!(h, m, m) - rt2r).abs() + rt2i.abs() + h21s.abs();
                h21s = at!(h, m + 1, m) / s;
                v[0] = h21s * at!(h, m, m + 1) + (at!(h, m, m) - rt1r) * ((at!(h, m, m) - rt2r) / s) - rt1i * (rt2i / s);
                v[1] = h21s * (at!(h, m, m) + at!(h, m + 1, m + 1) - rt1r - rt2r);
                v[2] = h21s * at!(h, m + 2, m + 1);
                s = v[0].abs() + v[1].abs() + v[2].abs();
                v[0] /= s;
                v[1] /= s;
                v[2] /= s;
                if m == l {
                    break;
                }
                let h00 = at!(h, m, m - 1).abs() * (v[1].abs() + v[2].abs());
                let h01 = v[0].abs() * (at!(h, m - 1, m - 1).abs() + at!(h, m, m).abs() + at!(h, m + 1, m + 1).abs());
                if h00 <= ulp * h01 {
                    break;
                }
                m -= 1;
            }
            for k in m..i {
                let nr = 3.min(i - k + 1);
                if k > m {
                    for q in 0..nr {
                        v[q] = at!(h, k + q, k - 1);
                    }
                }
                let mut alpha = v[0];
                let mut x = Col::from_fn(nr - 1, |q| v[q + 1]);
                let t1 = dlarfg(&mut alpha, x.as_mut());
                v[0] = alpha;
                for q in 1..nr {
                    v[q] = x[q - 1];
                }
                if k > m {
                    at!(h, k, k - 1) = v[0];
                    at!(h, k + 1, k - 1) = 0.0;
                    if k < i - 1 {
                        at!(h, k + 2, k - 1) = 0.0;
                    }
                } else if m > l {
                    at!(h, k, k - 1) *= 1.0 - t1;
                }
                let v2 = v[1];
                let t2 = t1 * v2;
                if nr == 3 {
                    let v3 = v[2];
                    let t3 = t1 * v3;
                    for j in k..=i2 {
                        let sum = at!(h, k, j) + v2 * at!(h, k + 1, j) + v3 * at!(h, k + 2, j);
                        at!(h, k, j) -= sum * t1;
                        at!(h, k + 1, j) -= sum * t2;
                        at!(h, k + 2, j) -= sum * t3;
                    }
                    for j in i1..=(k + 3).min(i) {
                        let sum = at!(h, j, k) + v2 * at!(h, j, k + 1) + v3 * at!(h, j, k + 2);
                        at!(h, j, k) -= sum * t1;
                        at!(h, j, k + 1) -= sum * t2;
                        at!(h, j, k + 2) -= sum * t3;
                    }
                    if wantz {
                        for j in iloz..=ihiz {
                            let sum = at!(z, j, k) + v2 * at!(z, j, k + 1) + v3 * at!(z, j, k + 2);
                            at!(z, j, k) -= sum * t1;
                            at!(z, j, k + 1) -= sum * t2;
                            at!(z, j, k + 2) -= sum * t3;
                        }
                    }
                } else if nr == 2 {
                    for j in k..=i2 {
                        let sum = at!(h, k, j) + v2 * at!(h, k + 1, j);
                        at!(h, k, j) -= sum * t1;
                        at!(h, k + 1, j) -= sum * t2;
                    }
                    for j in i1..=i {
                        let sum = at!(h, j, k) + v2 * at!(h, j, k + 1);
                        at!(h, j, k) -= sum * t1;
                        at!(h, j, k + 1) -= sum * t2;
                    }
                    if wantz {
                        for j in iloz..=ihiz {
                            let sum = at!(z, j, k) + v2 * at!(z, j, k + 1);
                            at!(z, j, k) -= sum * t1;
                            at!(z, j, k + 1) -= sum * t2;
                        }
                    }
                }
            }
        }
        if !converged {
            return i;
        }
        if l == i {
            wr[i - 1] = at!(h, i, i);
            wi[i - 1] = 0.0;
        } else if l + 1 == i {
            let (a, b, c, d, r1r, r1i, r2r, r2i, cs, sn) =
                lanv2(at!(h, i - 1, i - 1), at!(h, i - 1, i), at!(h, i, i - 1), at!(h, i, i));
            at!(h, i - 1, i - 1) = a;
            at!(h, i - 1, i) = b;
            at!(h, i, i - 1) = c;
            at!(h, i, i) = d;
            wr[i - 2] = r1r;
            wi[i - 2] = r1i;
            wr[i - 1] = r2r;
            wi[i - 1] = r2i;
            if wantt {
                if i2 > i {
                    let mut x: Vec<f64> = (i + 1..=i2).map(|j| at!(h, i - 1, j)).collect();
                    let mut y: Vec<f64> = (i + 1..=i2).map(|j| at!(h, i, j)).collect();
                    rot(&mut x, &mut y, cs, sn);
                    for (q, j) in (i + 1..=i2).enumerate() {
                        at!(h, i - 1, j) = x[q];
                        at!(h, i, j) = y[q];
                    }
                }
                let mut x: Vec<f64> = (i1..i - 1).map(|j| at!(h, j, i - 1)).collect();
                let mut y: Vec<f64> = (i1..i - 1).map(|j| at!(h, j, i)).collect();
                rot(&mut x, &mut y, cs, sn);
                for (q, j) in (i1..i - 1).enumerate() {
                    at!(h, j, i - 1) = x[q];
                    at!(h, j, i) = y[q];
                }
            }
            if wantz {
            let mut x: Vec<f64> = (iloz..=ihiz).map(|j| at!(z, j, i - 1)).collect();
            let mut y: Vec<f64> = (iloz..=ihiz).map(|j| at!(z, j, i)).collect();
            rot(&mut x, &mut y, cs, sn);
            for (q, j) in (iloz..=ihiz).enumerate() {
                at!(z, j, i - 1) = x[q];
                at!(z, j, i) = y[q];
            }
            }
        }
        kdefl = 0;
        if l == 0 {
            break;
        }
        i = l - 1;
    }
    0
}


/// Purpose: DHSEQR with JOB = 'E', COMPZ = 'N', ILO = 1, IHI = n: eigenvalues of the
/// upper Hessenberg `h` (destroyed) into `wr`/`wi`. Returns the Fortran INFO.
/// Rationale: TB04BD/TB04CD take poles and zeros from this call; matching its order
/// of operations keeps the eigenvalue order and rounding of the Fortran.
/// Constraints: DHSEQR's DLAQR0 path (n >= 75) and its DLAQR0 rescue after a DLAHQR
/// failure are not ported; DLAHQR is used for every n.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dhseqr_eig(mut h: MatMut<'_, f64>, wr: &mut [f64], wi: &mut [f64]) -> usize {
    let n = h.nrows();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        wr[0] = h[(0, 0)];
        wi[0] = 0.0;
        return 0;
    }
    let mut z = Mat::<f64>::zeros(0, 0);
    dlahqr(false, false, h.as_mut(), 1, n, wr, wi, z.as_mut())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companion_eigenvalues() {
        // Companion matrix of (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6.
        let mut h = faer::mat![[6.0, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        assert_eq!(dhseqr_eig(h.as_mut(), &mut wr, &mut wi), 0);
        let mut e = wr.clone();
        e.sort_by(f64::total_cmp);
        for (x, y) in e.iter().zip([1.0, 2.0, 3.0]) {
            assert!((x - y).abs() < 1e-10);
        }
        assert!(wi.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn complex_pair() {
        let mut h = faer::mat![[0.0, -1.0], [1.0, 0.0]];
        let (mut wr, mut wi) = (vec![0.0; 2], vec![0.0; 2]);
        assert_eq!(dhseqr_eig(h.as_mut(), &mut wr, &mut wi), 0);
        assert!((wi[0] - 1.0).abs() < 1e-15 && (wi[1] + 1.0).abs() < 1e-15);
    }
}
