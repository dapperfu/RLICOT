//! SB10MD: D-step of the D-K iteration for a continuous-time system (SSS-SB10MD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::a::ab13::{ab13md, Ab13mdFact, BlockType};
use crate::error::{Error, Result};
use crate::la::aux::EPS;
use crate::s::sb10::sb10yd;
use crate::t::tb05::{tb05ad, BalEig, InitA};
use crate::types::Dico;
use faer::{c64, Mat, MatMut, MatRef};

/// Results of [`sb10md`].
#[derive(Debug, Clone)]
pub struct Sb10md {
    /// Upper bound of the structured singular value at each frequency (LENDAT).
    pub mju: Vec<f64>,
    /// Total order of the D-scaling system (0 when `qutol < 0`).
    pub totord: usize,
    /// AD (totord-by-totord), BD (totord-by-(mp+f)), CD ((mp+f)-by-totord),
    /// DD ((mp+f)-by-(mp+f)) of the D-scaling system; all empty when `qutol < 0`.
    pub ad: Mat<f64>,
    pub bd: Mat<f64>,
    pub cd: Mat<f64>,
    pub dd: Mat<f64>,
    /// Minimum reciprocal condition estimate of the Hessenberg matrices (DWORK(3)).
    pub rcond: f64,
}

/// Purpose: Port of SLICOT SB10MD: D-step of the D-K iteration (continuous time).
/// For each frequency in `omega` it forms `D + C inv(jw I - A) B` (TB05AD), gets the
/// D-scaling and mu bound from AB13MD, then fits each scaling entry with SB10YD with
/// increasing order up to `ord` until the mean/max relative error is within `qutol`,
/// and assembles the D-scaling system augmented with `I_f`.
/// Rationale: Same loop order, TB05AD ('C', general then Hessenberg) and SB10YD calls
/// as the Fortran.
/// Assumptions: `a` nc-by-nc, `b` nc-by-mp, `c` mp-by-nc, `d` mp-by-mp. On exit A is
/// upper Hessenberg (with reflectors below) and B, C transformed, as in the Fortran,
/// when nc > 0 and mp > 0. `ord < 1` is treated as 1.
/// Constraints: Errors (Fortran INFO) 1 `jw` near a pole, 2/3/4 block structure errors
/// (from AB13MD), 6 linear solve, 7 eigenvalue/SVD failure, 10+i SB10YD INFO = i.
/// INFO = 5 (block type not 1 or 2) cannot occur because `itype` is an enum.
/// Reference: Req: SSS-SB10MD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn sb10md(
    f: usize,
    ord: usize,
    nblock: &[usize],
    itype: &[BlockType],
    qutol: f64,
    mut a: MatMut<'_, f64>,
    mut b: MatMut<'_, f64>,
    mut c: MatMut<'_, f64>,
    d: MatRef<'_, f64>,
    omega: &[f64],
) -> Result<Sb10md> {
    let nc = a.nrows();
    let mp = d.nrows();
    let lendat = omega.len();
    let mnb = nblock.len();
    if lendat < 2 {
        return Err(Error::IllegalArgument("LENDAT"));
    }
    if ord > lendat - 1 {
        return Err(Error::IllegalArgument("ORD"));
    }
    if mnb < 1 || mnb > mp || itype.len() != mnb {
        return Err(Error::IllegalArgument("MNB"));
    }
    if a.ncols() != nc {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != nc || b.ncols() != mp {
        return Err(Error::IllegalArgument("B"));
    }
    if c.nrows() != mp || c.ncols() != nc {
        return Err(Error::IllegalArgument("C"));
    }
    if d.ncols() != mp {
        return Err(Error::IllegalArgument("D"));
    }
    let ord = ord.max(1);
    let mut out = Sb10md {
        mju: vec![0.0; lendat],
        totord: 0,
        ad: Mat::zeros(0, 0),
        bd: Mat::zeros(0, mp + f),
        cd: Mat::zeros(mp + f, 0),
        dd: Mat::zeros(0, 0),
        rcond: 1.0,
    };
    if nc == 0 {
        return Ok(out);
    }
    let toler = EPS.sqrt();
    let mut rcond = 1.0f64;
    // Scalings D(jw), stored as dsc[w*mp + i].
    let mut dsc = vec![0.0; mp * lendat];
    let mut x = vec![0.0; 2 * mnb - 1];
    for w in 0..lendat {
        let freq = c64::new(0.0, omega[w]);
        let inita = if w == 0 { InitA::General } else { InitA::Hessenberg };
        let r = tb05ad(BalEig::Condition, inita, freq, a.as_mut(), b.as_mut(), c.as_mut())
            .map_err(|_| Error::Computation { info: 1, reason: "jw is (close to) a pole of the closed-loop system" })?;
        rcond = rcond.min(r.rcond);
        let z = Mat::from_fn(mp, mp, |i, k| r.g[(i, k)] + c64::new(d[(i, k)], 0.0));
        let mu = ab13md(Ab13mdFact::NoInfo, z.as_ref(), nblock, itype, &mut x).map_err(|e| match e {
            Error::Computation { info, reason } => Error::Computation { info: info + 1, reason },
            e => e,
        })?;
        out.mju[w] = mu.bound;
        let last = mu.d[mp - 1];
        for i in 0..mp {
            dsc[w * mp + i] = if last != 0.0 { mu.d[i] * (1.0 / last) } else { mu.d[i] };
        }
    }
    if qutol < 0.0 {
        out.rcond = rcond;
        return Ok(out);
    }

    let n = mp * ord;
    let mut ad = Mat::<f64>::zeros(n, n);
    let mut bd = Mat::<f64>::zeros(n, mp + f);
    let mut cd = Mat::<f64>::zeros(mp + f, n);
    let mut dd = Mat::<f64>::from_fn(mp + f, mp + f, |i, j| if i == j { 1.0 } else { 0.0 });
    let ifrd = vec![0.0; lendat];
    let mut totord = 0;
    for ii in 0..mp {
        let rfrd: Vec<f64> = (0..lendat).map(|w| dsc[w * mp + ii]).collect();
        let mut cord = 1;
        let fit = loop {
            let fit = sb10yd(Dico::Continuous, true, &rfrd, &ifrd, omega, cord, -1.0).map_err(|e| match e {
                Error::Computation { info, reason } => Error::Computation { info: 10 + info, reason },
                e => e,
            })?;
            let mut meqe = 0.0;
            let mut maqe = 0.0f64;
            for w in 0..lendat {
                let freq = c64::new(0.0, omega[w]);
                let (mut fa, mut fb, mut fc) = (fit.a.clone(), fit.b.clone(), fit.c.clone());
                let r = tb05ad(BalEig::Condition, InitA::Hessenberg, freq, fa.as_mut(), fb.as_mut(), fc.as_mut())
                    .map_err(|_| Error::Computation { info: 1, reason: "jw is (close to) a pole of the fitted block" })?;
                rcond = rcond.min(r.rcond);
                let g = r.g[(0, 0)] + c64::new(fit.d, 0.0);
                let mod1 = rfrd[w].abs();
                let mod2 = g.norm();
                let rqe = ((mod1 - mod2) / (mod1 + toler)).abs();
                meqe += rqe;
                maqe = maqe.max(rqe);
            }
            meqe /= lendat as f64;
            if (meqe + maqe) / 2.0 <= qutol || cord == ord {
                break fit;
            }
            cord += 1;
        };
        let lord = fit.a.nrows();
        let o = totord;
        totord += lord;
        ad.as_mut().submatrix_mut(o, o, lord, lord).copy_from(fit.a.as_ref());
        for k in 0..lord {
            bd[(o + k, ii)] = fit.b[(k, 0)];
            cd[(ii, o + k)] = fit.c[(0, k)];
        }
        dd[(ii, ii)] = fit.d;
    }
    out.totord = totord;
    out.ad = ad.as_ref().submatrix(0, 0, totord, totord).to_owned();
    out.bd = bd.as_ref().subrows(0, totord).to_owned();
    out.cd = cd.as_ref().subcols(0, totord).to_owned();
    out.dd = dd;
    out.rcond = rcond;
    Ok(out)
}
