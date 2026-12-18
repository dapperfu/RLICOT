//! TD05AD: value of a rational transfer function at a frequency (SSS-TD05AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Frequency unit of [`td05ad`] (Fortran UNITF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreqUnit {
    /// Radians per second ('R').
    Radians,
    /// Hertz ('H').
    Hertz,
}

/// Output co-ordinates of [`td05ad`] (Fortran OUTPUT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputForm {
    /// Real and imaginary parts ('C').
    Cartesian,
    /// Magnitude in dB and phase in degrees ('P').
    Polar,
}

/// Complex division (tr + j ti) / (br + j bi) by Smith's method, as ZLADIV.
fn cdiv(tr: f64, ti: f64, br: f64, bi: f64) -> (f64, f64) {
    if bi.abs() <= br.abs() {
        let e = bi / br;
        let f = br + bi * e;
        ((tr + ti * e) / f, (ti - tr * e) / f)
    } else {
        let e = br / bi;
        let f = bi + br * e;
        ((tr * e + ti) / f, (ti * e - tr) / f)
    }
}

/// TD05AD: evaluate G(jW) = B(jW)/A(jW), with `a` (length NP1 >= 1) and `b`
/// (length MP1 >= 1) the coefficients in ascending powers of jW. Returns
/// (VALR, VALI): real/imaginary parts, or magnitude (dB) and phase
/// (degrees). Fails with INFO = 1 when W is a pole or A is identically zero.
///
/// Purpose: Frequency response of a SISO transfer function.
/// Rationale: Leading zero coefficients are factored out as powers of jW,
/// following the Fortran evaluation order.
/// Reference: Req: SSS-TD05AD, plans/20261218_173616_complete-slicot-port.md
pub fn td05ad(unitf: FreqUnit, output: OutputForm, w: f64, a: &[f64], b: &[f64]) -> Result<(f64, f64)> {
    if a.is_empty() {
        return Err(Error::IllegalArgument("NP1"));
    }
    if b.is_empty() {
        return Err(Error::IllegalArgument("MP1"));
    }
    let (np1, mp1) = (a.len() as i64, b.len() as i64);
    let (m, n) = (mp1 - 1, np1 - 1);
    let av = |i: i64| a[(i - 1) as usize];
    let bv = |i: i64| b[(i - 1) as usize];
    let twopi = 8.0 * 1f64.atan();
    let wc = if unitf == FreqUnit::Hertz { w * twopi } else { w };
    let w2 = wc * wc;
    let mut i = 1;
    while i <= m && bv(i) == 0.0 {
        i += 1;
    }
    let nzzero = i - 1;
    let mut i = 1;
    while i <= n && av(i) == 0.0 {
        i += 1;
    }
    let npzero = i - 1;
    let iphase = nzzero - npzero;

    // Even and odd parts of a polynomial by Horner's scheme in W**2.
    let eval = |c: &dyn Fn(i64) -> f64, deg: i64, nz: i64| -> (f64, f64) {
        let d2 = (deg - nz) % 2;
        let mut re = c(deg + 1 - d2);
        let mut k = deg - 1 - d2;
        while k >= nz + 1 {
            re = c(k) - w2 * re;
            k -= 2;
        }
        let im = if deg == 0 {
            0.0
        } else {
            let mut im = c(deg + d2);
            let mut k = deg + d2 - 2;
            while k >= nz + 2 {
                im = c(k) - w2 * im;
                k -= 2;
            }
            im * wc
        };
        (re, im)
    };
    let (treal, timag) = eval(&bv, m, nzzero);
    let (breal, bimag) = eval(&av, n, npzero);

    if breal.abs().max(bimag.abs()) == 0.0 || (w == 0.0 && iphase < 0) {
        return Err(Error::Computation { info: 1, reason: "W is a pole of G(jW) or A is zero" });
    }
    let (zr, zi) = cdiv(treal, timag, breal, bimag);
    let scale = wc.powi(iphase as i32);
    let (mut valr, mut vali) = (zr * scale, zi * scale);
    match output {
        OutputForm::Cartesian => {
            let k = iphase.abs() % 4;
            if (iphase > 0 && k > 1) || (iphase < 0 && (k == 1 || k == 2)) {
                valr = -valr;
                vali = -vali;
            }
            if k % 2 != 0 {
                let g = valr;
                valr = -vali;
                vali = g;
            }
        }
        OutputForm::Polar => {
            let g = valr.hypot(vali);
            if valr == 0.0 {
                vali = 90f64.copysign(vali);
            } else {
                vali = ((vali / valr).atan() / twopi) * 360.0;
                if vali == 0.0 && nzzero == m && npzero == n && bv(nzzero + 1) * av(npzero + 1) < 0.0 {
                    vali = 180.0;
                }
            }
            valr = 20.0 * g.log10();
            if iphase != 0 {
                vali += (nzzero - npzero) as f64 * 90.0;
            }
        }
    }
    Ok((valr, vali))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_values() {
        // 1/(1+jw) at w = 1: 0.5 - 0.5j
        let (r, i) = td05ad(FreqUnit::Radians, OutputForm::Cartesian, 1.0, &[1.0, 1.0], &[1.0]).unwrap();
        assert!((r - 0.5).abs() < 1e-15 && (i + 0.5).abs() < 1e-15);
        let (g, ph) = td05ad(FreqUnit::Radians, OutputForm::Polar, 1.0, &[1.0, 1.0], &[1.0]).unwrap();
        assert!((g + 3.0103).abs() < 1e-4 && (ph + 45.0).abs() < 1e-12);
        // jw/(1) at w = 2: 2j
        let (r, i) = td05ad(FreqUnit::Radians, OutputForm::Cartesian, 2.0, &[1.0], &[0.0, 1.0]).unwrap();
        assert!(r.abs() < 1e-15 && (i - 2.0).abs() < 1e-15);
        assert!(td05ad(FreqUnit::Radians, OutputForm::Cartesian, 0.0, &[0.0, 1.0], &[1.0]).is_err());
    }
}
