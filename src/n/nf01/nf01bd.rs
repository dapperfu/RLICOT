//! NF01BD: Jacobian of a Wiener system with respect to all its parameters,
//! compressed to omit the zero blocks (SSS-NF01BD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::simd::{dot, mat_col, with_mat_col};
use crate::la::dlamch::{dlamch, Mach};
use crate::n::nf01::nf01ad::nf01ad;
use crate::n::nf01::nf01ay::nf01ay;
use crate::n::nf01::nf01by::nf01by;
use crate::t::tb01::{tb01vy, Apply};
use crate::t::tf01::tf01mx;
use faer::{ColRef, Mat, MatRef};

/// Length of `J` and its leading dimension, the values NF01BD returns in
/// `IPAR(1)` and `LDJ` when called with `IPAR(1) < 0`.
pub fn nf01bd_size(nsmp: usize, m: usize, l: usize, n: usize, nn: usize) -> (usize, usize) {
    let nsml = nsmp * l;
    (nsml * (n * (m + l + 1) + l * m + nn * (l + 2) + 1), nsml.max(1))
}

/// Result of [`nf01bd`].
#[derive(Debug, Clone)]
pub struct Nf01bd {
    /// `NSMP*L x (NN*(L+2)+1 + N*(M+L+1)+L*M)` compressed Jacobian
    /// `[dy(i)/dwb(i), dy(i)/dtheta]` stacked over the outputs `i`.
    pub j: Mat<f64>,
    /// `J'*e` (full length LPAR) when `e` was given.
    pub jte: Option<Vec<f64>>,
}

/// NF01BD: Jacobian `dy/dX` of the Wiener system with linear part of order
/// `n` and `nn` neurons per output, for parameters
/// `x = (wb(1), ..., wb(L), theta)` and NSMP-by-M inputs `u`. The blocks
/// `dy(i)/dwb(i)` are analytic (NF01BY); `dy/dtheta` is a forward
/// difference. If `e` (length NSMP*L) is given (`CJTE = 'C'`), `J'*e` is
/// also returned.
///
/// Purpose: Jacobian evaluation of the Wiener-system identification (NF chapter).
/// Rationale: Same evaluation order and step sizes as the Fortran, so the
/// finite differences agree to rounding.
/// Constraints: the size query (`IPAR(1) < 0`) is [`nf01bd_size`].
/// Reference: Req: SSS-NF01BD, plans/20261218_173616_complete-slicot-port.md
pub fn nf01bd(n: usize, nn: usize, l: usize, x: &[f64], u: MatRef<'_, f64>, e: Option<&[f64]>) -> Result<Nf01bd> {
    let (nsmp, m) = (u.nrows(), u.ncols());
    let bsn = nn * (l + 2) + 1;
    let nsml = nsmp * l;
    let nths = bsn * l;
    let lths = n * (m + l + 1) + l * m;
    let lpar = nths + lths;
    if x.len() < lpar {
        return Err(Error::IllegalArgument("X"));
    }
    if let Some(e) = e {
        if e.len() < nsml {
            return Err(Error::IllegalArgument("E"));
        }
    }
    let mut j = Mat::<f64>::zeros(nsml, bsn + lths);
    if nsmp == 0 || l == 0 {
        return Ok(Nf01bd { j, jte: e.map(|_| vec![0.0; lpar]) });
    }
    // Output z of the linear part.
    let mut s = Mat::<f64>::zeros(n + l, n + m);
    let mut x0 = vec![0.0; n];
    {
        let (top, bot) = s.as_mut().split_at_row_mut(n);
        let (a, b) = top.split_at_col_mut(n);
        let (c, d) = bot.split_at_col_mut(n);
        tb01vy(Apply::Bijective, &x[nths..lpar], a, b, c, d, &mut x0)?;
    }
    let mut x0c = faer::Col::<f64>::from_fn(n, |i| x0[i]);
    let z = tf01mx(s.as_ref(), u, x0c.as_mut())?;
    // Blocks dy(i)/dwb(i) and their parts of J'*e.
    let mut jte = e.map(|_| vec![0.0; lpar]);
    for i in 0..l {
        let wb = ColRef::from_slice(&x[i * bsn..(i + 1) * bsn]);
        let ei = e.map(|e| ColRef::from_slice(&e[i * nsmp..(i + 1) * nsmp]));
        let r = nf01by(nn, wb, z.as_ref(), ei, j.as_mut().submatrix_mut(i * nsmp, 0, nsmp, bsn))?;
        if let (Some(jte), Some(r)) = (jte.as_mut(), r) {
            for k in 0..bsn {
                jte[i * bsn + k] = r[k];
            }
        }
    }
    // Output of the system with unchanged parameters.
    let ipar = [nn as i32];
    let mut y = Mat::<f64>::zeros(nsmp, l);
    nf01ay(&ipar, &x[..nths], z.as_ref(), y.as_mut())?;
    // dy/dtheta by forward differences.
    let eps = dlamch(Mach::Eps).sqrt();
    let mut xp = x[..lpar].to_vec();
    for k in nths..lpar {
        let kcol = k - nths + bsn;
        let parsav = xp[k];
        let h = if parsav == 0.0 { eps } else { eps * parsav.abs() };
        xp[k] += h;
        let yk = nf01ad(l, n, nn, &xp, u)?;
        xp[k] = parsav;
        // Reference: plans/20261219_184953_simd-vectorization.md
        with_mat_col(j.as_mut(), kcol, |col| {
            for c in 0..l {
                let (a, b) = (mat_col(yk.as_ref(), c), mat_col(y.as_ref(), c));
                for ((o, p), q) in col[c * nsmp..(c + 1) * nsmp].iter_mut().zip(a.iter()).zip(b.iter()) {
                    *o = (p - q) / h;
                }
            }
        });
    }
    if let (Some(jte), Some(e)) = (jte.as_mut(), e) {
        for k in 0..lths {
            jte[nths + k] = dot(&mat_col(j.as_ref(), bsn + k), &e[..nsml]);
        }
    }
    Ok(Nf01bd { j, jte })
}
