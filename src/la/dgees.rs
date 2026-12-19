//! DGEES (JOBVS = 'V', SORT = 'N'): real Schur form with Schur vectors, reference LAPACK semantics.
//! The private helpers follow DGEBAL('P'), DGEHD2, DORGHR, DHSEQR/DLAHQR (small-matrix path),
//! DGEBAK and DLANV2.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use super::aux::{PRECISION, SAFE_MIN};
use super::dlarfg::dlarfg;
use crate::error::{Error, Result};
use faer::{Col, MatMut};

macro_rules! at {
    ($m:ident, $i:expr, $j:expr) => {
        $m[(($i) - 1, ($j) - 1)]
    };
}

fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 { a.abs() } else { -a.abs() }
}

/// DLANV2: standardized Schur factorization of the real 2x2 matrix
/// `[a b; c d]`. Returns `(a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)`.
///
/// Purpose: DLAHQR standardizes each converged 2x2 block with it.
/// Reference: plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::type_complexity)]
pub(crate) fn lanv2(mut a: f64, mut b: f64, mut c: f64, mut d: f64) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let multpl = 4.0;
    let eps = PRECISION;
    let safmn2 = 2f64.powi(((SAFE_MIN / eps).log2() / 2.0) as i32);
    let safmx2 = 1.0 / safmn2;
    let (mut cs, mut sn);
    if c == 0.0 {
        cs = 1.0;
        sn = 0.0;
    } else if b == 0.0 {
        cs = 0.0;
        sn = 1.0;
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = 0.0;
    } else if a - d == 0.0 && sign(1.0, b) != sign(1.0, c) {
        cs = 1.0;
        sn = 0.0;
    } else {
        let mut temp = a - d;
        let mut p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, b) * sign(1.0, c);
        let mut scale = p.abs().max(bcmax);
        let mut z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= multpl * eps {
            z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = c.hypot(z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = 0.0;
        } else {
            let mut count = 0;
            let mut sigma = b + c;
            loop {
                count += 1;
                scale = temp.abs().max(sigma.abs());
                if scale >= safmx2 {
                    sigma *= safmn2;
                    temp *= safmn2;
                    if count <= 20 {
                        continue;
                    }
                }
                if scale <= safmn2 {
                    sigma *= safmx2;
                    temp *= safmx2;
                    if count <= 20 {
                        continue;
                    }
                }
                break;
            }
            p = 0.5 * temp;
            let mut tau = sigma.hypot(temp);
            cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(1.0, sigma);
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            temp = 0.5 * (a + d);
            a = temp;
            d = temp;
            if c != 0.0 {
                if b != 0.0 {
                    if sign(1.0, b) == sign(1.0, c) {
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        p = sign(sab * sac, c);
                        tau = 1.0 / (b + c).abs().sqrt();
                        a = temp + p;
                        d = temp - p;
                        b -= c;
                        c = 0.0;
                        let cs1 = sab * tau;
                        let sn1 = sac * tau;
                        let t = cs * cs1 - sn * sn1;
                        sn = cs * sn1 + sn * cs1;
                        cs = t;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    let t = cs;
                    cs = -sn;
                    sn = t;
                }
            }
        }
    }
    let (rt1i, rt2i) = if c == 0.0 {
        (0.0, 0.0)
    } else {
        let r = b.abs().sqrt() * c.abs().sqrt();
        (r, -r)
    };
    (a, b, c, d, a, rt1i, d, rt2i, cs, sn)
}

/// DROT on two gathered vectors.
fn rot(x: &mut [f64], y: &mut [f64], cs: f64, sn: f64) {
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        let t = cs * *xi + sn * *yi;
        *yi = cs * *yi - sn * *xi;
        *xi = t;
    }
}

/// DLAHQR with WANTT = WANTZ = true, ILOZ = ILO, IHIZ = IHI (1-based indices).
/// Returns the Fortran INFO (0 on success).
pub(crate) fn lahqr(mut h: MatMut<'_, f64>, ilo: usize, ihi: usize, wr: &mut [f64], wi: &mut [f64], mut z: MatMut<'_, f64>) -> usize {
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
    let (i1, i2) = (1usize, n);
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
                    for j in iloz..=ihiz {
                        let sum = at!(z, j, k) + v2 * at!(z, j, k + 1) + v3 * at!(z, j, k + 2);
                        at!(z, j, k) -= sum * t1;
                        at!(z, j, k + 1) -= sum * t2;
                        at!(z, j, k + 2) -= sum * t3;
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
                    for j in iloz..=ihiz {
                        let sum = at!(z, j, k) + v2 * at!(z, j, k + 1);
                        at!(z, j, k) -= sum * t1;
                        at!(z, j, k + 1) -= sum * t2;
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
            let mut x: Vec<f64> = (iloz..=ihiz).map(|j| at!(z, j, i - 1)).collect();
            let mut y: Vec<f64> = (iloz..=ihiz).map(|j| at!(z, j, i)).collect();
            rot(&mut x, &mut y, cs, sn);
            for (q, j) in (iloz..=ihiz).enumerate() {
                at!(z, j, i - 1) = x[q];
                at!(z, j, i) = y[q];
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

/// DGEBAL with JOB = 'P': returns (ilo, ihi, scale) in 1-based Fortran form.
fn gebal_p(mut a: MatMut<'_, f64>) -> (usize, usize, Vec<usize>) {
    let n = a.nrows();
    let mut scale: Vec<usize> = (1..=n).collect();
    let mut k = 1usize;
    let mut l = n;
    let exchange = |a: &mut MatMut<'_, f64>, j: usize, m: usize, k: usize, l: usize| {
        if j != m {
            for r in 1..=l {
                let t = at!(a, r, j);
                at!(a, r, j) = at!(a, r, m);
                at!(a, r, m) = t;
            }
            for c in k..=n {
                let t = at!(a, j, c);
                at!(a, j, c) = at!(a, m, c);
                at!(a, m, c) = t;
            }
        }
    };
    if n == 0 {
        return (1, 0, scale);
    }
    // Search for rows isolating an eigenvalue and push them down.
    'rows: loop {
        if l == 1 {
            return (1, 1, scale);
        }
        for j in (1..=l).rev() {
            if (1..=l).all(|i| i == j || at!(a, j, i) == 0.0) {
                scale[l - 1] = j;
                exchange(&mut a, j, l, k, l);
                if l == 1 {
                    return (1, 1, scale);
                }
                l -= 1;
                continue 'rows;
            }
        }
        break;
    }
    // Search for columns isolating an eigenvalue and push them left.
    'cols: loop {
        for j in k..=l {
            if (k..=l).all(|i| i == j || at!(a, i, j) == 0.0) {
                scale[k - 1] = j;
                exchange(&mut a, j, k, k, l);
                k += 1;
                continue 'cols;
            }
        }
        break;
    }
    (k, l, scale)
}

/// DGEES (JOBVS = 'V', SORT = 'N'): compute the real Schur form `T = Z' A Z`
/// of the square `a` in place, the orthogonal Schur vectors `Z` in `vs`, and
/// the eigenvalues in `wr`/`wi` (complex pairs with positive imaginary part first).
/// `Error::Computation` with `info = i` means the QR algorithm failed;
/// eigenvalues `i+1..n` are then valid.
///
/// Purpose: SLICOT relies on LAPACK's Schur form (standardized 2x2 blocks) and its vectors.
/// Rationale: faer 0.24 does not export its real Schur decomposition, so the small-matrix DHSEQR path (DLAHQR) is ported.
/// Constraints: DHSEQR's multishift path (n >= 75) is replaced by DLAHQR, which gives a valid Schur form.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgees(mut a: MatMut<'_, f64>, mut vs: MatMut<'_, f64>, wr: &mut [f64], wi: &mut [f64]) -> Result<()> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if vs.nrows() != n || vs.ncols() != n {
        return Err(Error::IllegalArgument("VS"));
    }
    if wr.len() < n || wi.len() < n {
        return Err(Error::IllegalArgument("WR/WI"));
    }
    if n == 0 {
        return Ok(());
    }
    let smlnum = SAFE_MIN.sqrt() / PRECISION;
    let bignum = 1.0 / smlnum;
    let anrm = a.as_ref().norm_max();
    let cscale = if anrm > 0.0 && anrm < smlnum {
        Some(smlnum)
    } else if anrm > bignum {
        Some(bignum)
    } else {
        None
    };
    if let Some(cs) = cscale {
        let f = cs / anrm;
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] *= f;
            }
        }
    }
    let (ilo, ihi, scale) = gebal_p(a.as_mut());
    // DGEHD2 on rows/columns ilo..ihi.
    let mut tau = vec![0.0; n.saturating_sub(1)];
    for i in ilo..ihi {
        let mut alpha = at!(a, i + 1, i);
        let mut x = Col::from_fn(ihi - i - 1, |q| at!(a, i + 2 + q, i));
        let t = dlarfg(&mut alpha, x.as_mut());
        tau[i - 1] = t;
        let v = Col::from_fn(ihi - i, |q| if q == 0 { 1.0 } else { x[q - 1] });
        for q in 1..ihi - i {
            at!(a, i + 1 + q, i) = x[q - 1];
        }
        if t != 0.0 {
            // Right: A(1:ihi, i+1:ihi) (I - t v v').
            for r in 1..=ihi {
                let w: f64 = (0..v.nrows()).map(|q| at!(a, r, i + 1 + q) * v[q]).sum();
                for q in 0..v.nrows() {
                    at!(a, r, i + 1 + q) -= t * w * v[q];
                }
            }
            // Left: (I - t v v') A(i+1:ihi, i+1:n).
            for c in i + 1..=n {
                let w: f64 = (0..v.nrows()).map(|q| at!(a, i + 1 + q, c) * v[q]).sum();
                for q in 0..v.nrows() {
                    at!(a, i + 1 + q, c) -= t * v[q] * w;
                }
            }
        }
        at!(a, i + 1, i) = alpha;
    }
    // DORGHR: Z = H(ilo) ... H(ihi-1), identity outside ilo..ihi.
    vs.fill(0.0);
    vs.as_mut().diagonal_mut().column_vector_mut().fill(1.0);
    for i in (ilo..ihi).rev() {
        let t = tau[i - 1];
        if t == 0.0 {
            continue;
        }
        let len = ihi - i;
        let v: Vec<f64> = (0..len).map(|q| if q == 0 { 1.0 } else { at!(a, i + 1 + q, i) }).collect();
        for c in i + 1..=ihi {
            let w: f64 = (0..len).map(|q| at!(vs, i + 1 + q, c) * v[q]).sum();
            for q in 0..len {
                at!(vs, i + 1 + q, c) -= t * v[q] * w;
            }
        }
    }
    // DHSEQR: isolated eigenvalues, then DLAHQR, then clear below the subdiagonal.
    for i in (1..ilo).chain(ihi + 1..=n) {
        wr[i - 1] = at!(a, i, i);
        wi[i - 1] = 0.0;
    }
    let mut info = 0;
    if ilo == ihi {
        wr[ilo - 1] = at!(a, ilo, ilo);
        wi[ilo - 1] = 0.0;
    } else if ilo < ihi {
        info = lahqr(a.as_mut(), ilo, ihi, wr, wi, vs.as_mut());
    }
    for j in 1..=n {
        for i in j + 2..=n {
            at!(a, i, j) = 0.0;
        }
    }
    // DGEBAK('P', 'R') on the Schur vectors.
    for ii in 1..=n {
        let mut i = ii;
        if i >= ilo && i <= ihi {
            continue;
        }
        if i < ilo {
            i = ilo - ii;
        }
        let k = scale[i - 1];
        if k != i {
            for c in 0..n {
                let t = vs[(i - 1, c)];
                vs[(i - 1, c)] = vs[(k - 1, c)];
                vs[(k - 1, c)] = t;
            }
        }
    }
    if let Some(cs) = cscale {
        let f = anrm / cs;
        for j in 0..n {
            for i in 0..n.min(j + 2) {
                a[(i, j)] *= f;
            }
        }
        for i in 0..n {
            wr[i] = a[(i, i)];
            wi[i] *= f;
        }
    }
    if info > 0 {
        return Err(Error::Computation { info: info as i32, reason: "the QR algorithm failed to compute all eigenvalues" });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn schur_of_random() {
        let n = 6;
        let a0 = Mat::from_fn(n, n, |i, j| (((7 * i + 3 * j * j + 1) % 13) as f64) - 6.0);
        let mut t = a0.clone();
        let mut z = Mat::zeros(n, n);
        let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
        dgees(t.as_mut(), z.as_mut(), &mut wr, &mut wi).unwrap();
        assert!((z.transpose() * &z - Mat::<f64>::identity(n, n)).norm_max() < 1e-13);
        assert!((&z * &t * z.transpose() - &a0).norm_max() < 1e-12);
        for i in 1..n {
            for j in 0..i - 1 {
                assert_eq!(t[(i, j)], 0.0);
            }
        }
        // Standardized 2x2 blocks: equal diagonal, opposite-sign off-diagonals.
        for i in 0..n - 1 {
            if t[(i + 1, i)] != 0.0 {
                assert_eq!(t[(i, i)], t[(i + 1, i + 1)]);
                assert!(t[(i, i + 1)] * t[(i + 1, i)] < 0.0);
                assert!(wi[i] > 0.0);
            }
        }
        let tr: f64 = (0..n).map(|i| a0[(i, i)]).sum();
        assert!((wr.iter().sum::<f64>() - tr).abs() < 1e-12);
    }

    #[test]
    fn permuted_triangular() {
        let a0 = faer::mat![[1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [4.0, 5.0, 6.0]];
        let mut t = a0.clone();
        let mut z = Mat::zeros(3, 3);
        let (mut wr, mut wi) = (vec![0.0; 3], vec![0.0; 3]);
        dgees(t.as_mut(), z.as_mut(), &mut wr, &mut wi).unwrap();
        assert!((&z * &t * z.transpose() - &a0).norm_max() < 1e-14);
        let mut w = wr.clone();
        w.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(w, vec![1.0, 3.0, 6.0]);
    }

    #[test]
    fn lanv2_complex_pair() {
        let (a, b, c, d, r1r, r1i, _, r2i, cs, sn) = lanv2(1.0, 2.0, -3.0, 4.0);
        assert!((a - d).abs() < 1e-15 && b * c < 0.0);
        assert!((r1r - 2.5).abs() < 1e-14);
        assert!((r1i - (6.0f64 - 2.25).sqrt()).abs() < 1e-14 && r2i == -r1i);
        assert!((cs * cs + sn * sn - 1.0).abs() < 1e-15);
    }
}
