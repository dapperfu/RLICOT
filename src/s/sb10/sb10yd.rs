//! SB10YD: fit a stable, minimum-phase SISO system to frequency response
//! data (SSS-SB10YD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab04::ab04md;
use crate::d::dg01::{dg01md, FourierDir};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::la::dgelsy::dgelsy;
use crate::s::sb10::sb10zp;
use crate::types::Dico;
use faer::{c64, Mat};

/// Number of points of the Fortran HNPTS frequency grid.
const HNPTS: usize = 2048;

/// Fitted system returned by [`sb10yd`]; its order `a.nrows()` may be
/// smaller than the requested order when `flag` is set.
#[derive(Debug, Clone)]
pub struct Sb10yd {
    /// State matrix A (n-by-n; upper Hessenberg when `flag`).
    pub a: Mat<f64>,
    /// Input vector B (n-by-1).
    pub b: Mat<f64>,
    /// Output vector C (1-by-n).
    pub c: Mat<f64>,
    /// Feedthrough D.
    pub d: f64,
}

/// Purpose: Port of SLICOT SB10YD: fit the magnitude data `|rfrdat + j*ifrdat|`
/// at frequencies `omega` with a SISO system of order `n`, continuous or
/// discrete per `discfl`; with `flag` the result is made stable and minimum
/// phase by SB10ZP.
/// Rationale: Same steps as the Fortran: log-magnitude interpolation on a
/// 2*HNPTS grid, cepstral minimum-phase reconstruction with DG01MD, linear
/// interpolation back to the data points, a DGELSY least-squares fit of the
/// numerator and denominator coefficients, AB04MD for continuous systems, and
/// SB10ZP.
/// Assumptions: the data magnitudes are nonzero.
/// Constraints: `omega` nonnegative and nondecreasing (and <= pi for discrete),
/// `rfrdat`, `ifrdat`, `omega` of equal length >= 2, `n <= len - 1`.
/// Errors: `Computation { info: 1 }` when AB04MD fails; SB10ZP's INFO 1..6
/// pass through unchanged as in the Fortran.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn sb10yd(discfl: Dico, flag: bool, rfrdat: &[f64], ifrdat: &[f64], omega: &[f64], n: usize, tol: f64) -> Result<Sb10yd> {
    let lendat = omega.len();
    if lendat < 2 || rfrdat.len() != lendat || ifrdat.len() != lendat {
        return Err(Error::IllegalArgument("LENDAT"));
    }
    let pi = std::f64::consts::PI;
    if omega[0] < 0.0 || omega.windows(2).any(|w| w[1] < w[0]) || (discfl == Dico::Discrete && omega[lendat - 1] > pi) {
        return Err(Error::IllegalArgument("OMEGA"));
    }
    if n + 1 > lendat {
        return Err(Error::IllegalArgument("N"));
    }
    let tolb = EPS;
    let toll = if tol <= 0.0 { 4.0 * (lendat * n) as f64 * tolb } else { tol };

    // Frequencies on [0, pi]: bilinear map for continuous data.
    let mut pw = 0.0;
    let domo: Vec<f64> = if discfl == Dico::Continuous {
        pw = (omega[0] * omega[lendat - 1] + tolb.sqrt()).sqrt();
        omega
            .iter()
            .map(|&w| {
                let d = (w / pw).powi(2);
                ((1.0 - d) / (1.0 + d)).acos()
            })
            .collect()
    } else {
        omega.to_vec()
    };
    let mag: Vec<f64> = (0..lendat).map(|k| (1.0 / 10f64.ln()) * rfrdat[k].hypot(ifrdat[k]).ln()).collect();

    // Piecewise-linear interpolation of log10 |data| on the HNPTS grid.
    let mut dme = vec![0.0; 2 * HNPTS];
    let mut ymag = vec![0.0; 2 * HNPTS];
    for k in 0..HNPTS {
        dme[k] = k as f64 * pi / HNPTS as f64;
        if dme[k] < domo[0] {
            ymag[k] = mag[0];
        } else if dme[k] >= domo[lendat - 1] {
            ymag[k] = mag[lendat - 1];
        }
    }
    let ceil_idx = |x: f64| {
        let p = HNPTS as f64 * x / pi + 1.0;
        let ip = p as usize;
        if ip as f64 != p {
            ip + 1
        } else {
            ip
        }
    };
    for i in 1..lendat {
        let (ip1, ip2) = (ceil_idx(domo[i - 1]), ceil_idx(domo[i]));
        for p in ip1..ip2 {
            let rat = (dme[p - 1] - domo[i - 1]) / (domo[i] - domo[i - 1]);
            ymag[p - 1] = (1.0 - rat) * mag[i - 1] + rat * mag[i];
        }
    }
    for y in ymag.iter_mut().take(HNPTS) {
        *y = (10f64.ln() * *y).exp();
    }
    for k in 0..HNPTS {
        dme[HNPTS + k] = 2.0 * pi - dme[HNPTS - 1 - k];
        ymag[HNPTS + k] = ymag[HNPTS - 1 - k];
    }
    for y in ymag.iter_mut() {
        *y = 2.0 * y.ln();
    }

    // Cepstrum -> minimum-phase spectrum.
    let (mut xr, mut xi) = (ymag, vec![0.0; 2 * HNPTS]);
    dg01md(FourierDir::Inverse, &mut xr, &mut xi)?;
    let sc = 1.0 / (2 * HNPTS) as f64;
    xr[..HNPTS].iter_mut().for_each(|x| *x *= sc);
    xi[..HNPTS].iter_mut().for_each(|x| *x *= sc);
    xr[0] /= 2.0;
    xi[0] /= 2.0;
    dg01md(FourierDir::Direct, &mut xr[..HNPTS], &mut xi[..HNPTS])?;
    let h2 = HNPTS / 2;
    let mut xhat = vec![c64::new(0.0, 0.0); h2];
    for k in 0..h2 {
        xhat[k] = c64::new(xi[k].cos(), xi[k].sin()) * xr[k].exp();
        dme[k] = dme[2 * k];
    }

    // Interpolate the minimum-phase response back to the data frequencies.
    let mut z = vec![c64::new(0.0, 0.0); lendat];
    let (mut istart, mut istop) = (1usize, lendat);
    for i in 0..lendat {
        if domo[i] <= dme[0] {
            z[i] = xhat[0];
            istart = i + 2;
        } else if domo[i] >= dme[h2 - 1] {
            z[i] = xhat[h2 - 1];
            istop -= 1;
        }
    }
    let mut p = 2usize;
    for i in istart..=istop {
        for ii in (1..=h2).rev() {
            if dme[ii - 1] >= domo[i - 1] {
                p = ii;
            }
        }
        let rat = (domo[i - 1] - dme[p - 2]) / (dme[p - 1] - dme[p - 2]);
        z[i - 1] = xhat[p - 1] * rat + xhat[p - 2] * (1.0 - rat);
    }

    if n == 0 {
        let mut a = Mat::<f64>::from_fn(2 * lendat, 1, |i, _| if i < lendat { 1.0 } else { 0.0 });
        let mut bm = Mat::<f64>::from_fn(2 * lendat, 1, |i, _| if i < lendat { z[i].re } else { z[i - lendat].im });
        dgelsy(a.as_mut(), bm.as_mut(), toll)?;
        return Ok(Sb10yd { a: Mat::zeros(0, 0), b: Mat::zeros(0, 1), c: Mat::zeros(1, 0), d: bm[(0, 0)] });
    }

    // Least squares for numerator (n+1) and denominator (n) coefficients.
    let n1 = n + 1;
    let n2 = n + n1;
    let var: Vec<c64> = (0..lendat).map(|k| c64::new(domo[k].cos(), domo[k].sin())).collect();
    // a0[j][k] = var[k]^(n - j).
    let mut a0 = vec![vec![c64::new(1.0, 0.0); lendat]; n1];
    for i in 1..=n {
        for k in 0..lendat {
            a0[n - i][k] = a0[n1 - i][k] * var[k];
        }
    }
    let l2 = 2 * lendat;
    let mut mat = Mat::<f64>::zeros(l2, n2);
    for (j, col) in a0.iter().enumerate() {
        for k in 0..lendat {
            mat[(k, j)] = col[k].re;
            mat[(lendat + k, j)] = col[k].im;
        }
    }
    for i in 0..n {
        for k in 0..lendat {
            let ab = -(z[k] * a0[i + 1][k]);
            mat[(k, n1 + i)] = ab.re;
            mat[(lendat + k, n1 + i)] = ab.im;
        }
    }
    let mut bx = Mat::<f64>::zeros(l2.max(n2), 1);
    for k in 0..lendat {
        let bp = a0[0][k] * z[k];
        bx[(k, 0)] = bp.re;
        bx[(lendat + k, 0)] = bp.im;
    }
    dgelsy(mat.as_mut(), bx.as_mut(), toll)?;

    // Observable companion realization.
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, 1);
    let mut c = Mat::<f64>::zeros(1, n);
    let mut d = Mat::<f64>::from_fn(1, 1, |_, _| bx[(0, 0)]);
    for k in 0..n {
        a[(k, 0)] = -bx[(n1 + k, 0)];
        if k + 1 < n {
            a[(k, k + 1)] = 1.0;
        }
        b[(k, 0)] = bx[(n1 + k, 0)] * bx[(0, 0)] - bx[(k + 1, 0)];
    }
    c[(0, 0)] = -1.0;
    if discfl == Dico::Continuous {
        ab04md(Dico::Discrete, 1.0, pw, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut())
            .map_err(|_| Error::Computation { info: 1, reason: "the discrete -> continuous transformation failed" })?;
    }
    let d = d[(0, 0)];
    if flag {
        let r = sb10zp(discfl, a.as_ref(), b.as_ref(), c.as_ref(), d)?;
        return Ok(Sb10yd { a: r.a, b: r.b, c: r.c, d: r.d });
    }
    Ok(Sb10yd { a, b, c, d })
}
