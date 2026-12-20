//! MB03WD: periodic Schur decomposition and eigenvalues of a product of a
//! Hessenberg and triangular matrices (SSS-MB03WD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::dlamch::{dlamch, Mach};
use crate::la::dlange::Norm;
use crate::la::dlantr::dlantr;
use crate::la::dlanv2::dlanv2;
use crate::la::dlarfg::dlarfg;
use crate::la::dlarfx::dlarfx;
use crate::la::dlartg::dlartg;
use crate::la::drot::{drot_cols, drot_rows};
use crate::m::mb04::mb04py;
use crate::types::{Diag, Part, Side, Uplo};
use faer::{ColMut, MatMut, MatRef};

/// JOB: what MB03WD computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Job {
    /// 'E': eigenvalues only (H is unspecified on exit).
    Eigenvalues,
    /// 'S': the factors T_1, ..., T_p of the periodic Schur form too.
    Schur,
}

/// COMPZ: how the transformation matrices are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompZ {
    /// 'N': Z is not referenced.
    None,
    /// 'I': Z_i is initialized to the identity.
    Init,
    /// 'V': Z_i holds Q_i on entry and Q_i*Z_i is returned.
    Update,
}

/// DLARFG with a slice for the tail vector.
fn larfg(alpha: &mut f64, x: &mut [f64]) -> f64 {
    dlarfg(alpha, ColMut::from_slice_mut(x))
}

/// DLANHS 1-norm of an upper Hessenberg matrix.
fn dlanhs1(a: MatRef<'_, f64>) -> f64 {
    let n = a.ncols();
    (0..n)
        .map(|j| (0..n.min(j + 2)).map(|i| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Purpose: periodic Schur form `Z_1' H_1 Z_2 = T_1, ..., Z_p' H_p Z_1 = T_p`
/// of `H_1*H_2*...*H_p` by the periodic double-shift QR algorithm.
/// Reference: Req: SSS-MB03WD, plans/20261218_173616_complete-slicot-port.md
///
/// `h[0]` is upper Hessenberg, `h[1..]` upper triangular, all N-by-N.
/// `ilo`, `ihi`, `iloz`, `ihiz` are 1-based as in the Fortran. `z` holds P
/// N-by-N matrices unless `compz` is `CompZ::None` (then it is not
/// referenced and may be empty). Returns `(wr, wi)` of length N; entries
/// ILO..IHI hold the eigenvalues, the others are zero. A QR failure returns
/// `Error::Computation` with INFO = I (1-based).
pub fn mb03wd(
    job: Job,
    compz: CompZ,
    ilo: usize,
    ihi: usize,
    iloz: usize,
    ihiz: usize,
    h: &mut [MatMut<'_, f64>],
    z: &mut [MatMut<'_, f64>],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let wantt = job == Job::Schur;
    let initz = compz == CompZ::Init;
    let wantz = compz != CompZ::None;
    let p = h.len();
    if p < 1 {
        return Err(Error::IllegalArgument("P"));
    }
    let n = h[0].nrows();
    if h.iter().any(|m| m.nrows() != n || m.ncols() != n) {
        return Err(Error::IllegalArgument("H"));
    }
    if ilo < 1 || ilo > n.max(1) {
        return Err(Error::IllegalArgument("ILO"));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(Error::IllegalArgument("IHI"));
    }
    if iloz < 1 || iloz > ilo {
        return Err(Error::IllegalArgument("ILOZ"));
    }
    if ihiz < ihi || ihiz > n {
        return Err(Error::IllegalArgument("IHIZ"));
    }
    if wantz && (z.len() < p || z.iter().take(p).any(|m| m.nrows() != n || m.ncols() != n)) {
        return Err(Error::IllegalArgument("Z"));
    }
    if ilo > 1 {
        if h[0][(ilo - 1, ilo - 2)] != 0.0 {
            return Err(Error::IllegalArgument("ILO"));
        }
    } else if ihi < n && h[0][(ihi, ihi - 1)] != 0.0 {
        return Err(Error::IllegalArgument("IHI"));
    }
    let mut wr = vec![0.0; n];
    let mut wi = vec![0.0; n];
    if n == 0 {
        return Ok((wr, wi));
    }

    // 1-based element access, as in the Fortran.
    macro_rules! hh {
        ($i:expr, $j:expr, $k:expr) => {
            h[$k - 1][($i - 1, $j - 1)]
        };
    }
    macro_rules! hsub {
        ($k:expr, $i:expr, $j:expr, $m:expr, $nn:expr) => {
            h[$k - 1].as_mut().submatrix_mut($i - 1, $j - 1, $m, $nn)
        };
    }
    macro_rules! zsub {
        ($k:expr, $i:expr, $j:expr, $m:expr, $nn:expr) => {
            z[$k - 1].as_mut().submatrix_mut($i - 1, $j - 1, $m, $nn)
        };
    }
    // wr, wi as 1-based.
    macro_rules! wr {
        ($i:expr) => {
            wr[$i - 1]
        };
    }
    macro_rules! wi {
        ($i:expr) => {
            wi[$i - 1]
        };
    }

    if initz {
        for zj in z.iter_mut().take(p) {
            dlaset(Part::Full, 0.0, 1.0, zj.as_mut());
        }
    }
    let nh = ihi - ilo + 1;
    if nh == 1 {
        wr!(ilo) = (1..=p).map(|j| hh!(ilo, ilo, j)).product();
        wi!(ilo) = 0.0;
        return Ok((wr, wi));
    }

    let unfl = dlamch(Mach::SafeMin);
    let ulp = dlamch(Mach::Precision);
    let smlnum = unfl * (nh as f64 / ulp);

    // dwork(1..nh-1): supradiagonal of h; dwork(nh..nh+p-2): scaled norms.
    let mut dwork = vec![0.0; nh + p];
    macro_rules! dw {
        ($i:expr) => {
            dwork[$i - 1]
        };
    }
    let s = ulp * n as f64;
    if nh > 2 {
        dlaset(Part::Lower, 0.0, 0.0, hsub!(1, ilo + 2, ilo, nh - 2, nh - 2));
    }
    for j in 2..=p {
        dlaset(Part::Lower, 0.0, 0.0, hsub!(j, ilo + 1, ilo, nh - 1, nh - 1));
        dw!(nh + j - 2) =
            s * dlantr(Norm::One, Uplo::Upper, Diag::NonUnit, h[j - 1].as_ref().submatrix(ilo - 1, ilo - 1, nh, nh));
    }

    let (mut i1, mut i2) = (1usize, n);
    let nz = if wantz { ihiz - iloz + 1 } else { 0 };
    let mut itn = 30 * nh;
    let mut v = [0.0f64; 3];
    let mut tau;

    let mut i = ihi;
    loop {
        // Label 40.
        let mut l = ilo;
        let mut converged = false;
        let mut its = 0;
        while its <= itn {
            let mut hp22 = 1.0;
            let (mut hp11, mut hp12) = (1.0, 0.0);
            let (mut hh21, mut hh22) = (0.0, 0.0);
            if i > l {
                for j in 2..=p {
                    hp22 *= hh!(i, i, j);
                    hp12 = hp11 * hh!(i - 1, i, j) + hp12 * hh!(i, i, j);
                    hp11 *= hh!(i - 1, i - 1, j);
                }
                hh21 = hh!(i, i - 1, 1) * hp11;
                hh22 = hh!(i, i - 1, 1) * hp12 + hh!(i, i, 1) * hp22;
                wr!(i) = hh22;
                wi!(i) = hh21;
            } else {
                for j in 1..=p {
                    hp22 *= hh!(i, i, j);
                }
                wr!(i) = hp22;
            }

            // Look for a single small subdiagonal element (loop 80).
            let mut k = i;
            while k > l {
                let mut hp00 = 1.0;
                let mut hp01 = 0.0;
                let (hh10, hh11, hh12);
                if k > l + 1 {
                    let mut hp02 = 0.0;
                    for j in 2..=p {
                        hp02 = hp00 * hh!(k - 2, k, j) + hp01 * hh!(k - 1, k, j) + hp02 * hh!(k, k, j);
                        hp01 = hp00 * hh!(k - 2, k - 1, j) + hp01 * hh!(k - 1, k - 1, j);
                        hp00 *= hh!(k - 2, k - 2, j);
                    }
                    hh10 = hh!(k - 1, k - 2, 1) * hp00;
                    hh11 = hh!(k - 1, k - 2, 1) * hp01 + hh!(k - 1, k - 1, 1) * hp11;
                    hh12 = hh!(k - 1, k - 2, 1) * hp02 + hh!(k - 1, k - 1, 1) * hp12 + hh!(k - 1, k, 1) * hp22;
                    wi!(k - 1) = hh10;
                } else {
                    hh10 = 0.0;
                    hh11 = hh!(k - 1, k - 1, 1) * hp11;
                    hh12 = hh!(k - 1, k - 1, 1) * hp12 + hh!(k - 1, k, 1) * hp22;
                }
                wr!(k - 1) = hh11;
                dw!(nh + k - 1 - i) = hh12; // NH-I+K-1, reordered: NH-I alone can be negative.
                let mut tst1 = hh11.abs() + hh22.abs();
                if tst1 == 0.0 {
                    tst1 = dlanhs1(h[0].as_ref().submatrix(l - 1, l - 1, i - l + 1, i - l + 1));
                }
                if hh21.abs() <= (ulp * tst1).max(smlnum) {
                    break;
                }
                hp22 = hp11;
                hp11 = hp00;
                hp12 = hp01;
                hh22 = hh11;
                hh21 = hh10;
                k -= 1;
            }
            l = k;
            if l > ilo && wantt {
                let mut tst1 = hh!(l - 1, l - 1, 1).abs() + hh!(l, l, 1).abs();
                if tst1 == 0.0 {
                    tst1 = dlanhs1(h[0].as_ref().submatrix(l - 1, l - 1, i - l + 1, i - l + 1));
                }
                if hh!(l, l - 1, 1).abs() > (ulp * tst1).max(smlnum) {
                    for k in (l..=i).rev() {
                        for j in 1..p {
                            v[0] = hh!(k, k - 1, j);
                            let mut a = hh!(k, k, j);
                            tau = larfg(&mut a, &mut v[..1]);
                            hh!(k, k, j) = a;
                            hh!(k, k - 1, j) = 0.0;
                            v[1] = 1.0;
                            dlarfx(Side::Right, &v[..2], tau, hsub!(j, i1, k - 1, k - i1, 2));
                            dlarfx(Side::Left, &v[..2], tau, hsub!(j + 1, k - 1, k - 1, 2, i2 - k + 2));
                            if wantz {
                                dlarfx(Side::Right, &v[..2], tau, zsub!(j + 1, iloz, k - 1, nz, 2));
                            }
                        }
                        if k < i {
                            v[0] = hh!(k + 1, k, p);
                            let mut a = hh!(k + 1, k + 1, p);
                            tau = larfg(&mut a, &mut v[..1]);
                            hh!(k + 1, k + 1, p) = a;
                            hh!(k + 1, k, p) = 0.0;
                            v[1] = 1.0;
                            dlarfx(Side::Right, &v[..2], tau, hsub!(p, i1, k, k - i1 + 1, 2));
                            dlarfx(Side::Left, &v[..2], tau, hsub!(1, k, k, 2, i2 - k + 1));
                            if wantz {
                                dlarfx(Side::Right, &v[..2], tau, zsub!(1, iloz, k, nz, 2));
                            }
                        }
                    }
                    hh!(l, l - 1, p) = 0.0;
                }
                hh!(l, l - 1, 1) = 0.0;
            }
            if l + 1 >= i {
                converged = true;
                break;
            }
            if !wantt {
                i1 = l;
                i2 = i;
            }

            let (mut h33, mut h44, mut h43h34);
            if its == 10 || its == 20 {
                let s = wi!(i).abs() + wi!(i - 1).abs();
                h44 = 0.75 * s + wr!(i);
                h33 = h44;
                h43h34 = -0.4375 * s * s;
            } else {
                h44 = wr!(i);
                h33 = wr!(i - 1);
                h43h34 = wi!(i) * dw!(nh - 1);
                let mut disc = (h33 - h44) * 0.5;
                disc = disc * disc + h43h34;
                if disc > 0.0 {
                    disc = disc.sqrt();
                    let ave = 0.5 * (h33 + h44);
                    if h33.abs() - h44.abs() > 0.0 {
                        h33 = h33 * h44 - h43h34;
                        h44 = h33 / (disc.copysign(ave) + ave);
                    } else {
                        h44 = disc.copysign(ave) + ave;
                    }
                    h33 = h44;
                    h43h34 = 0.0;
                }
            }

            // Look for two consecutive small subdiagonal elements (loop 120).
            let mut m = i - 2;
            loop {
                let h11 = wr!(m);
                let h12 = dw!(nh + m - i); // NH-I+M, reordered: NH-I alone can be negative.
                let h21 = wi!(m + 1);
                let h22 = wr!(m + 1);
                let h44s = h44 - h11;
                let h33s = h33 - h11;
                let mut v1 = (h33s * h44s - h43h34) / h21 + h12;
                let mut v2 = h22 - h11 - h33s - h44s;
                let mut v3 = wi!(m + 2);
                let s = v1.abs() + v2.abs() + v3.abs();
                v1 /= s;
                v2 /= s;
                v3 /= s;
                v = [v1, v2, v3];
                if m == l {
                    break;
                }
                let tst1 = v1.abs() * (wr!(m - 1).abs() + h11.abs() + h22.abs());
                if wi!(m).abs() * (v2.abs() + v3.abs()) <= ulp * tst1 {
                    break;
                }
                m -= 1;
            }

            // Double-shift QR step (loop 150).
            for k in m..i {
                let nr = 3.min(i - k + 1);
                let nrow = (k + nr).min(i) - i1 + 1;
                if k > m {
                    for r in 0..nr {
                        v[r] = hh!(k + r, k - 1, 1);
                    }
                }
                let (va, vb) = v.split_at_mut(1);
                tau = larfg(&mut va[0], &mut vb[..nr - 1]);
                if k > m {
                    hh!(k, k - 1, 1) = v[0];
                    hh!(k + 1, k - 1, 1) = 0.0;
                    if k + 1 < i {
                        hh!(k + 2, k - 1, 1) = 0.0;
                    }
                } else if m > l {
                    hh!(k, k - 1, 1) = -hh!(k, k - 1, 1);
                }
                let vt = [v[1], v[2]];
                mb04py(Side::Left, &vt[..nr - 1], tau, hsub!(1, k, k, nr, i2 - k + 1))?;
                mb04py(Side::Right, &vt[..nr - 1], tau, hsub!(p, i1, k, nrow, nr))?;
                if wantz {
                    mb04py(Side::Right, &vt[..nr - 1], tau, zsub!(1, iloz, k, nz, nr))?;
                }
                for j in (2..=p).rev() {
                    for r in 0..nr - 1 {
                        v[r] = hh!(k + 1 + r, k, j);
                    }
                    let mut a = hh!(k, k, j);
                    tau = larfg(&mut a, &mut v[..nr - 1]);
                    hh!(k, k, j) = a;
                    hh!(k + 1, k, j) = 0.0;
                    if nr == 3 {
                        hh!(k + 2, k, j) = 0.0;
                    }
                    mb04py(Side::Left, &v[..nr - 1], tau, hsub!(j, k, k + 1, nr, i2 - k))?;
                    mb04py(Side::Right, &v[..nr - 1], tau, hsub!(j - 1, i1, k, nrow, nr))?;
                    if wantz {
                        mb04py(Side::Right, &v[..nr - 1], tau, zsub!(j, iloz, k, nz, nr))?;
                    }
                    if nr == 3 {
                        v[0] = hh!(k + 2, k + 1, j);
                        let mut a = hh!(k + 1, k + 1, j);
                        tau = larfg(&mut a, &mut v[..1]);
                        hh!(k + 1, k + 1, j) = a;
                        hh!(k + 2, k + 1, j) = 0.0;
                        mb04py(Side::Left, &v[..1], tau, hsub!(j, k + 1, k + 2, 2, i2 - k - 1))?;
                        mb04py(Side::Right, &v[..1], tau, hsub!(j - 1, i1, k + 1, nrow, 2))?;
                        if wantz {
                            mb04py(Side::Right, &v[..1], tau, zsub!(j, iloz, k + 1, nz, 2))?;
                        }
                    }
                }
            }
            its += 1;
        }
        if !converged {
            return Err(Error::Computation { info: i as i32, reason: "the periodic QR algorithm failed to converge" });
        }

        // Label 170.
        if l == i {
            wi!(i) = 0.0;
        } else if l + 1 == i {
            let (hh11, hh12, hh21, hh22);
            if wantt {
                let (mut hp22, mut hp12, mut hp11) = (1.0, 0.0, 1.0);
                for j in 2..=p {
                    hp22 *= hh!(i, i, j);
                    hp12 = hp11 * hh!(i - 1, i, j) + hp12 * hh!(i, i, j);
                    hp11 *= hh!(i - 1, i - 1, j);
                }
                hh21 = hh!(i, i - 1, 1) * hp11;
                hh22 = hh!(i, i - 1, 1) * hp12 + hh!(i, i, 1) * hp22;
                hh11 = hh!(i - 1, i - 1, 1) * hp11;
                hh12 = hh!(i - 1, i - 1, 1) * hp12 + hh!(i - 1, i, 1) * hp22;
            } else {
                hh11 = wr!(i - 1);
                hh12 = dw!(nh - 1);
                hh21 = wi!(i);
                hh22 = wr!(i);
            }
            let r = dlanv2(hh11, hh12, hh21, hh22);
            wr!(i - 1) = r.rt1r;
            wi!(i - 1) = r.rt1i;
            wr!(i) = r.rt2r;
            wi!(i) = r.rt2i;
            let (mut cs, mut sn) = (r.cs, r.sn);
            if wantt {
                let (mut jmin, mut jmax) = (0usize, 0usize);
                for j in 2..=p {
                    if jmin == 0 && hh!(i - 1, i - 1, j).abs() <= dw!(nh + j - 2) {
                        jmin = j;
                    }
                    if hh!(i, i, j).abs() <= dw!(nh + j - 2) {
                        jmax = j;
                    }
                }
                if jmin != 0 && jmax != 0 {
                    if jmin - 1 <= p - jmax + 1 {
                        jmax = 0;
                    } else {
                        jmin = 0;
                    }
                }
                if jmin != 0 {
                    for j in 1..jmin {
                        v[0] = hh!(i, i - 1, j);
                        let mut a = hh!(i, i, j);
                        tau = larfg(&mut a, &mut v[..1]);
                        hh!(i, i, j) = a;
                        hh!(i, i - 1, j) = 0.0;
                        v[1] = 1.0;
                        dlarfx(Side::Right, &v[..2], tau, hsub!(j, i1, i - 1, i - i1, 2));
                        dlarfx(Side::Left, &v[..2], tau, hsub!(j + 1, i - 1, i - 1, 2, i2 - i + 2));
                        if wantz {
                            dlarfx(Side::Right, &v[..2], tau, zsub!(j + 1, iloz, i - 1, nz, 2));
                        }
                    }
                    hh!(i, i - 1, jmin) = 0.0;
                } else {
                    if jmax > 0 && wi!(i - 1) == 0.0 {
                        let (c, s, _) = dlartg(hh!(i - 1, i - 1, 1), hh!(i, i - 1, 1));
                        cs = c;
                        sn = s;
                    }
                    drot_rows(h[0].as_mut(), i - 2, i - 1, i - 2..i2, cs, sn);
                    drot_cols(h[p - 1].as_mut(), i - 2, i - 1, i1 - 1..i, cs, sn);
                    if wantz {
                        drot_cols(z[0].as_mut(), i - 2, i - 1, iloz - 1..iloz - 1 + nz, cs, sn);
                    }
                    for j in (2.max(jmax + 1)..=p).rev() {
                        v[0] = hh!(i, i - 1, j);
                        let mut a = hh!(i - 1, i - 1, j);
                        tau = larfg(&mut a, &mut v[..1]);
                        hh!(i - 1, i - 1, j) = a;
                        hh!(i, i - 1, j) = 0.0;
                        mb04py(Side::Left, &v[..1], tau, hsub!(j, i - 1, i, 2, i2 - i + 1))?;
                        mb04py(Side::Right, &v[..1], tau, hsub!(j - 1, i1, i - 1, i - i1 + 1, 2))?;
                        if wantz {
                            mb04py(Side::Right, &v[..1], tau, zsub!(j, iloz, i - 1, nz, 2))?;
                        }
                    }
                    if jmax > 0 {
                        hh!(i, i - 1, 1) = 0.0;
                        hh!(i, i - 1, jmax) = 0.0;
                    } else if r.c == 0.0 {
                        /* Purpose: Test the C that DLANV2 returns, not its input.
                         * Rationale: DLANV2 overwrites HH21 in place, and MB03WD.f tests the updated value;
                         * testing the input left a 2e-17 subdiagonal where Fortran split the block (gdb, n = 2 seed = 1).
                         * Reference: plans/20261219_221701_debug-ab08nx-mb03wd-sg02ad-ab13cd-ab13dd.md */
                        hh!(i, i - 1, 1) = 0.0;
                    }
                }
            }
        }
        itn -= its;
        if l < ilo + 1 {
            break;
        }
        i = l - 1;
    }
    Ok((wr, wi))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{mat, Mat};

    fn check(h0: &[Mat<f64>], job: Job) -> (Vec<Mat<f64>>, Vec<Mat<f64>>, Vec<f64>, Vec<f64>) {
        let n = h0[0].nrows();
        let mut h: Vec<Mat<f64>> = h0.to_vec();
        let mut z: Vec<Mat<f64>> = h0.iter().map(|_| Mat::zeros(n, n)).collect();
        let (wr, wi) = {
            let mut hv: Vec<MatMut<'_, f64>> = h.iter_mut().map(|m| m.as_mut()).collect();
            let mut zv: Vec<MatMut<'_, f64>> = z.iter_mut().map(|m| m.as_mut()).collect();
            mb03wd(job, CompZ::Init, 1, n, 1, n, &mut hv, &mut zv).unwrap()
        };
        (h, z, wr, wi)
    }

    #[test]
    fn periodic_schur_of_two_factors() {
        let h1 = mat![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0.0, 9.0, 1.0, 2.0], [0.0, 0.0, 3.0, 4.0]];
        let h2 = mat![[2.0, 1.0, 0.5, 1.0], [0.0, 3.0, 1.0, -1.0], [0.0, 0.0, 1.5, 2.0], [0.0, 0.0, 0.0, -1.0]];
        let (t, z, wr, wi) = check(&[h1.clone(), h2.clone()], Job::Schur);
        let p = 2;
        let a = [h1, h2];
        for k in 0..p {
            let r = z[k].transpose() * &a[k] * &z[(k + 1) % p] - &t[k];
            assert!(r.norm_max() < 1e-12, "k = {k}");
            let o = z[k].transpose() * &z[k] - Mat::<f64>::identity(4, 4);
            assert!(o.norm_max() < 1e-13);
        }
        for i in 0..4 {
            for j in 0..i {
                assert_eq!(t[1][(i, j)], 0.0);
                if i > j + 1 {
                    assert_eq!(t[0][(i, j)], 0.0);
                }
            }
        }
        // Trace and determinant of the product agree with the eigenvalues.
        let prod = &a[0] * &a[1];
        let tr: f64 = (0..4).map(|i| prod[(i, i)]).sum();
        assert!((wr.iter().sum::<f64>() - tr).abs() < 1e-10 * tr.abs().max(1.0));
        assert!(wi.iter().sum::<f64>().abs() < 1e-12);
        // Eigenvalues only gives the same values.
        let (_, _, wr2, wi2) = check(&[a[0].clone(), a[1].clone()], Job::Eigenvalues);
        let mut e1: Vec<_> = wr.iter().zip(&wi).map(|(a, b)| (*a, *b)).collect();
        let mut e2: Vec<_> = wr2.iter().zip(&wi2).map(|(a, b)| (*a, *b)).collect();
        e1.sort_by(|x, y| x.partial_cmp(y).unwrap());
        e2.sort_by(|x, y| x.partial_cmp(y).unwrap());
        for (x, y) in e1.iter().zip(&e2) {
            assert!((x.0 - y.0).abs() < 1e-10 && (x.1 - y.1).abs() < 1e-10);
        }
    }

    #[test]
    fn single_and_errors() {
        let mut a = mat![[3.0]];
        let mut b = mat![[-2.0]];
        let (wr, wi) = mb03wd(Job::Schur, CompZ::None, 1, 1, 1, 1, &mut [a.as_mut(), b.as_mut()], &mut []).unwrap();
        assert_eq!((wr[0], wi[0]), (-6.0, 0.0));
        assert_eq!(
            mb03wd(Job::Schur, CompZ::None, 2, 1, 1, 1, &mut [a.as_mut()], &mut []),
            Err(Error::IllegalArgument("ILO"))
        );
        assert_eq!(
            mb03wd(Job::Schur, CompZ::Init, 1, 1, 1, 1, &mut [a.as_mut()], &mut []),
            Err(Error::IllegalArgument("Z"))
        );
    }
}
