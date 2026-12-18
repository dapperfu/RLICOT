//! FD01AD: one time update of a fast QR-based least-squares filter (SSS-FD01AD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;

/// Mode JP of FD01AD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jp {
    /// 'B': prediction and filtering parts.
    Both,
    /// 'P': prediction part only (`yin` and `yq` not referenced).
    Prediction,
}

/// Scalar outputs of [`fd01ad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fd01adOut {
    /// A posteriori forward prediction error residual.
    pub epos: f64,
    /// A posteriori output error residual (`None` for `Jp::Prediction`).
    pub eout: Option<f64>,
    /// 1 when an element to be annihilated was below machine precision.
    pub iwarn: i32,
}

/// FD01AD: one time update. The filter length `L` is `xf.len()`;
/// `epsbck` has `L+1` entries, `cteta`, `steta`, `salph` have `L`, and `yq`
/// has `L` when `jp == Jp::Both` (otherwise it is not referenced).
/// `0 < lambda <= 1`.
///
/// Purpose: Recursive least-squares lattice filter update.
/// Rationale: Rotations ported loop for loop; the output depends on their sign conventions.
/// Reference: Req: SSS-FD01AD, plans/20261218_173616_complete-slicot-port.md
#[allow(clippy::too_many_arguments)]
pub fn fd01ad(
    jp: Jp,
    lambda: f64,
    xin: f64,
    yin: f64,
    efor: &mut f64,
    xf: &mut [f64],
    epsbck: &mut [f64],
    cteta: &mut [f64],
    steta: &mut [f64],
    yq: &mut [f64],
    salph: &mut [f64],
) -> Result<Fd01adOut> {
    let l = xf.len();
    if l < 1 {
        return Err(Error::IllegalArgument("L"));
    }
    if !(lambda > 0.0 && lambda <= 1.0) {
        return Err(Error::IllegalArgument("LAMBDA"));
    }
    if epsbck.len() != l + 1 {
        return Err(Error::IllegalArgument("EPSBCK"));
    }
    if cteta.len() != l {
        return Err(Error::IllegalArgument("CTETA"));
    }
    if steta.len() != l {
        return Err(Error::IllegalArgument("STETA"));
    }
    if jp == Jp::Both && yq.len() != l {
        return Err(Error::IllegalArgument("YQ"));
    }
    if salph.len() != l {
        return Err(Error::IllegalArgument("SALPH"));
    }
    let eps = f64::EPSILON;
    let mut iwarn = 0;
    let mut fnode = xin;
    for i in 0..l {
        let xfi = xf[i] * lambda;
        xf[i] = steta[i] * fnode + cteta[i] * xfi;
        fnode = cteta[i] * fnode - steta[i] * xfi;
    }
    let epos = fnode * epsbck[l];
    *efor *= lambda;
    let mut temp = fnode.hypot(*efor);
    if temp < eps {
        fnode = 0.0;
        iwarn = 1;
    } else {
        fnode = fnode * epsbck[l] / temp;
    }
    *efor = temp;
    for i in (0..l).rev() {
        if xf[i].abs() < eps {
            iwarn = 1;
        }
        let (ctemp, s, norm) = dlartg(temp, xf[i]);
        salph[i] = s;
        epsbck[i + 1] = ctemp * epsbck[i] - s * fnode;
        fnode = ctemp * fnode + s * epsbck[i];
        temp = norm;
    }
    epsbck[0] = fnode;
    let norm = epsbck[..l].iter().map(|v| v * v).sum::<f64>().sqrt();
    temp = ((1.0 + norm) * (1.0 - norm)).sqrt();
    epsbck[l] = temp;
    for i in (0..l).rev() {
        if epsbck[i].abs() < eps {
            iwarn = 1;
        }
        let (c, s, norm) = dlartg(temp, epsbck[i]);
        cteta[i] = c;
        steta[i] = s;
        temp = norm;
    }
    let eout = if jp == Jp::Both {
        let mut fnode = yin;
        for i in 0..l {
            let yqi = yq[i] * lambda;
            yq[i] = steta[i] * fnode + cteta[i] * yqi;
            fnode = cteta[i] * fnode - steta[i] * yqi;
        }
        Some(fnode * epsbck[l])
    } else {
        None
    };
    Ok(Fd01adOut { epos, eout, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_step_and_errors() {
        let (mut efor, mut xf, mut eb) = (0.0, vec![0.0], vec![0.0, 1.0]);
        let (mut ct, mut st, mut yq, mut sa) = (vec![1.0], vec![0.0], vec![], vec![0.0]);
        let o = fd01ad(Jp::Prediction, 0.9, 2.0, 0.0, &mut efor, &mut xf, &mut eb, &mut ct, &mut st, &mut yq, &mut sa).unwrap();
        assert_eq!(o.epos, 2.0);
        assert_eq!(o.eout, None);
        assert_eq!(efor, 2.0);
        assert_eq!(o.iwarn, 1);
        assert!(fd01ad(Jp::Both, 1.5, 0.0, 0.0, &mut efor, &mut xf, &mut eb, &mut ct, &mut st, &mut yq, &mut sa).is_err());
    }
}
