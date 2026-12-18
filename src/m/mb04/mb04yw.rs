//! MB04YW: one implicit QR or QL sweep on a bidiagonal submatrix (SSS-MB04YW).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::dlasr::{dlasr, Direct, Pivot};
use crate::types::Side;
use faer::MatMut;

/// Purpose: perform one implicit QR (`qrit`) or QL sweep with the given
/// `shift` on the bidiagonal block `d[l..=k]`, `e[l..k]` of a bidiagonal
/// matrix `J`, optionally accumulating the right rotations in `v`
/// (columns `l..=k`) and the left rotations in `u`.
/// Rationale: faithful port, since the chased rotations define the result.
/// Assumptions: `l` and `k` are 0-based (Fortran `L-1`, `K-1`); `d` has
/// `min(m, n)` entries and `e` one less. With `shift == 0` the zero-shift
/// variant of Demmel and Kahan is used. `u` (`m` rows) and `v` (`n` rows) are
/// not referenced unless `updatu` / `updatv`.
/// Reference: Req: SSS-MB04YW, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn mb04yw(
    qrit: bool,
    updatu: bool,
    updatv: bool,
    m: usize,
    n: usize,
    l: usize,
    k: usize,
    shift: f64,
    d: &mut [f64],
    e: &mut [f64],
    mut u: MatMut<'_, f64>,
    mut v: MatMut<'_, f64>,
) -> Result<()> {
    let ncv = m.min(n);
    if ncv <= 1 || l == k {
        return Ok(());
    }
    if l > k || k >= ncv || d.len() < ncv || e.len() < ncv - 1 {
        return Err(Error::IllegalArgument("L, K, D or E"));
    }
    if updatu && (u.nrows() != m || u.ncols() <= k) {
        return Err(Error::IllegalArgument("U"));
    }
    if updatv && (v.nrows() != n || v.ncols() <= k) {
        return Err(Error::IllegalArgument("V"));
    }
    // Fortran 1-based indexing below: D!(i) is D(i).
    let (l, k) = (l + 1, k + 1);
    macro_rules! D {
        ($i:expr) => {
            d[($i) - 1]
        };
    }
    macro_rules! E {
        ($i:expr) => {
            e[($i) - 1]
        };
    }
    let nm1 = ncv - 1;
    let (mut cv, mut sv, mut cu, mut su) = (vec![0.0; nm1], vec![0.0; nm1], vec![0.0; nm1], vec![0.0; nm1]);
    // Store rotation `irot` (1-based) for V and U.
    let mut put = |irot: usize, c1: f64, s1: f64, c2: f64, s2: f64| {
        cv[irot - 1] = c1;
        sv[irot - 1] = s1;
        cu[irot - 1] = c2;
        su[irot - 1] = s2;
    };
    let forward;
    if shift == 0.0 {
        if qrit {
            forward = true;
            let (mut cs, sn, r) = dlartg(D!(l), E!(l));
            let (mut sn, mut r) = (sn, r);
            let (mut oldcs, mut oldsn, dl) = dlartg(r, D!(l + 1) * sn);
            D!(l) = dl;
            put(1, cs, sn, oldcs, oldsn);
            let mut irot = 1;
            for i in l + 1..k {
                (cs, sn, r) = dlartg(D!(i) * cs, E!(i));
                E!(i - 1) = oldsn * r;
                let di;
                (oldcs, oldsn, di) = dlartg(oldcs * r, D!(i + 1) * sn);
                D!(i) = di;
                irot += 1;
                put(irot, cs, sn, oldcs, oldsn);
            }
            let h = D!(k) * cs;
            D!(k) = h * oldcs;
            E!(k - 1) = h * oldsn;
        } else {
            forward = false;
            let (mut cs, mut sn, mut r) = dlartg(D!(k), E!(k - 1));
            let (mut oldcs, mut oldsn, dk) = dlartg(r, D!(k - 1) * sn);
            D!(k) = dk;
            put(k - l, oldcs, -oldsn, cs, -sn);
            let mut irot = k - l;
            for i in (l + 1..k).rev() {
                (cs, sn, r) = dlartg(D!(i) * cs, E!(i - 1));
                E!(i) = oldsn * r;
                let di;
                (oldcs, oldsn, di) = dlartg(oldcs * r, D!(i - 1) * sn);
                D!(i) = di;
                irot -= 1;
                put(irot, oldcs, -oldsn, cs, -sn);
            }
            let h = D!(l) * cs;
            D!(l) = h * oldcs;
            E!(l) = h * oldsn;
        }
    } else if qrit {
        forward = true;
        let mut f = (D!(l).abs() - shift) * (1.0f64.copysign(D!(l)) + shift / D!(l));
        let mut g = E!(l);
        let (mut cosr, mut sinr, _) = dlartg(f, g);
        f = cosr * D!(l) + sinr * E!(l);
        E!(l) = cosr * E!(l) - sinr * D!(l);
        g = sinr * D!(l + 1);
        D!(l + 1) *= cosr;
        let (mut cosl, mut sinl, mut r) = dlartg(f, g);
        D!(l) = r;
        f = cosl * E!(l) + sinl * D!(l + 1);
        D!(l + 1) = cosl * D!(l + 1) - sinl * E!(l);
        g = sinl * E!(l + 1);
        E!(l + 1) *= cosl;
        put(1, cosr, sinr, cosl, sinl);
        let mut irot = 1;
        for i in l + 1..k.saturating_sub(1) {
            (cosr, sinr, r) = dlartg(f, g);
            E!(i - 1) = r;
            f = cosr * D!(i) + sinr * E!(i);
            E!(i) = cosr * E!(i) - sinr * D!(i);
            g = sinr * D!(i + 1);
            D!(i + 1) *= cosr;
            (cosl, sinl, r) = dlartg(f, g);
            D!(i) = r;
            f = cosl * E!(i) + sinl * D!(i + 1);
            D!(i + 1) = cosl * D!(i + 1) - sinl * E!(i);
            g = sinl * E!(i + 1);
            E!(i + 1) *= cosl;
            irot += 1;
            put(irot, cosr, sinr, cosl, sinl);
        }
        if l < k - 1 {
            (cosr, sinr, r) = dlartg(f, g);
            E!(k - 2) = r;
            f = cosr * D!(k - 1) + sinr * E!(k - 1);
            E!(k - 1) = cosr * E!(k - 1) - sinr * D!(k - 1);
            g = sinr * D!(k);
            D!(k) *= cosr;
            (cosl, sinl, r) = dlartg(f, g);
            D!(k - 1) = r;
            f = cosl * E!(k - 1) + sinl * D!(k);
            D!(k) = cosl * D!(k) - sinl * E!(k - 1);
            irot += 1;
            put(irot, cosr, sinr, cosl, sinl);
        }
        E!(k - 1) = f;
    } else {
        forward = false;
        let mut f = (D!(k).abs() - shift) * (1.0f64.copysign(D!(k)) + shift / D!(k));
        let mut g = E!(k - 1);
        let mut irot;
        let (mut cosr, mut sinr, mut cosl, mut sinl, mut r);
        if l < k - 1 {
            (cosr, sinr, _) = dlartg(f, g);
            f = cosr * D!(k) + sinr * E!(k - 1);
            E!(k - 1) = cosr * E!(k - 1) - sinr * D!(k);
            g = sinr * D!(k - 1);
            D!(k - 1) *= cosr;
            (cosl, sinl, r) = dlartg(f, g);
            D!(k) = r;
            f = cosl * E!(k - 1) + sinl * D!(k - 1);
            D!(k - 1) = cosl * D!(k - 1) - sinl * E!(k - 1);
            g = sinl * E!(k - 2);
            E!(k - 2) *= cosl;
            put(k - l, cosl, -sinl, cosr, -sinr);
            irot = k - l;
        } else {
            irot = k - l + 1;
        }
        for i in (l + 2..k).rev() {
            (cosr, sinr, r) = dlartg(f, g);
            E!(i) = r;
            f = cosr * D!(i) + sinr * E!(i - 1);
            E!(i - 1) = cosr * E!(i - 1) - sinr * D!(i);
            g = sinr * D!(i - 1);
            D!(i - 1) *= cosr;
            (cosl, sinl, r) = dlartg(f, g);
            D!(i) = r;
            f = cosl * E!(i - 1) + sinl * D!(i - 1);
            D!(i - 1) = cosl * D!(i - 1) - sinl * E!(i - 1);
            g = sinl * E!(i - 2);
            E!(i - 2) *= cosl;
            irot -= 1;
            put(irot, cosl, -sinl, cosr, -sinr);
        }
        (cosr, sinr, r) = dlartg(f, g);
        E!(l + 1) = r;
        f = cosr * D!(l + 1) + sinr * E!(l);
        E!(l) = cosr * E!(l) - sinr * D!(l + 1);
        g = sinr * D!(l);
        D!(l) *= cosr;
        (cosl, sinl, r) = dlartg(f, g);
        D!(l + 1) = r;
        f = cosl * E!(l) + sinl * D!(l);
        D!(l) = cosl * D!(l) - sinl * E!(l);
        irot -= 1;
        put(irot, cosl, -sinl, cosr, -sinr);
        E!(l) = f;
    }
    let dir = if forward { Direct::Forward } else { Direct::Backward };
    let w = k - l + 1;
    if updatv {
        dlasr(Side::Right, Pivot::Variable, dir, &cv, &sv, v.as_mut().submatrix_mut(0, l - 1, n, w));
    }
    if updatu {
        dlasr(Side::Right, Pivot::Variable, dir, &cu, &su, u.as_mut().submatrix_mut(0, l - 1, m, w));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn bidiag(d: &[f64], e: &[f64]) -> Mat<f64> {
        let n = d.len();
        Mat::from_fn(n, n, |i, j| if i == j { d[i] } else if j == i + 1 { e[i] } else { 0.0 })
    }

    #[test]
    fn sweeps_preserve_j() {
        let d0 = [4.0, 3.0, 2.0, 1.0];
        let e0 = [1.0, 0.5, 0.25];
        let j0 = bidiag(&d0, &e0);
        for &qrit in &[true, false] {
            for &shift in &[0.0, 0.7] {
                let (mut d, mut e) = (d0, e0);
                let mut u = Mat::<f64>::identity(4, 4);
                let mut v = Mat::<f64>::identity(4, 4);
                mb04yw(qrit, true, true, 4, 4, 0, 3, shift, &mut d, &mut e, u.as_mut(), v.as_mut()).unwrap();
                // J0 = U J1 V^T
                let j1 = bidiag(&d, &e);
                let r: Mat<f64> = &u * &j1 * v.transpose();
                assert!((&r - &j0).norm_max() < 1e-12, "qrit={qrit} shift={shift}");
            }
        }
    }
}
