//! TB04BV: separate the strictly proper part of a proper transfer function matrix.
//! Reference: Req: SSS-TB04BV, plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use faer::MatMut;

/// Storage order of polynomial coefficients (Fortran ORDER = 'I' or 'D').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolyOrder {
    /// Increasing powers of the indeterminate.
    Increasing,
    /// Decreasing powers of the indeterminate.
    Decreasing,
}

/// Check the shared argument layout of TB04BV/TB04BW: `ign`, `igd` hold
/// `p*m` degrees column-wise, `gn`, `gd` hold `p*m*md` coefficients, every
/// degree is below `md`.
pub(crate) fn check_poly_args(
    p: usize,
    m: usize,
    md: usize,
    ign: &[usize],
    igd: &[usize],
    gn: &[f64],
    gd: &[f64],
) -> Result<()> {
    if md < 1 {
        return Err(Error::IllegalArgument("MD"));
    }
    if ign.len() < p * m || ign[..p * m].iter().any(|&d| d >= md) {
        return Err(Error::IllegalArgument("IGN"));
    }
    if igd.len() < p * m || igd[..p * m].iter().any(|&d| d >= md) {
        return Err(Error::IllegalArgument("IGD"));
    }
    if gn.len() < p * m * md {
        return Err(Error::IllegalArgument("GN"));
    }
    if gd.len() < p * m * md {
        return Err(Error::IllegalArgument("GD"));
    }
    Ok(())
}

/// TB04BV: split the `p x m` proper transfer function matrix `G = GN ./ GD`
/// into `G0 + D` with `G0` strictly proper. `D` is written to `d`, `gn` and
/// `ign` are overwritten by the numerators of `G0` and their degrees.
///
/// Polynomial `(i,j)` occupies `gn[(j*p+i)*md ..][..md]` (same for `gd`);
/// `ign`/`igd` hold degrees column-wise (`j*p+i`). `tol > 0` is an absolute
/// threshold for negligible leading coefficients of `G0`; `tol <= 0` uses
/// `IGN(i,j)*EPS*max|Num(i,j)|`.
///
/// Errors: `Computation { info: 1 }` if `G` is not proper, `info: 2` if a
/// denominator is null.
#[allow(clippy::too_many_arguments)]
pub fn tb04bv(
    order: PolyOrder,
    md: usize,
    ign: &mut [usize],
    igd: &[usize],
    gn: &mut [f64],
    gd: &[f64],
    mut d: MatMut<'_, f64>,
    tol: f64,
) -> Result<()> {
    let (p, m) = (d.nrows(), d.ncols());
    check_poly_args(p, m, md, ign, igd, gn, gd)?;
    if p.min(m) == 0 {
        return Ok(());
    }
    let eps = crate::la::aux::EPS;
    let ascend = order == PolyOrder::Increasing;
    for j in 0..m {
        for i in 0..p {
            let idx = j * p + i;
            let k = idx * md;
            let mut nn = ign[idx];
            let nd = igd[idx];
            if nn > nd {
                return Err(Error::Computation { info: 1, reason: "the transfer function matrix is not proper" });
            }
            if nn < nd || (nd == 0 && gn[k] == 0.0) {
                d[(i, j)] = 0.0;
                continue;
            }
            // Here nn = nd; the leading coefficient is at kk.
            let mut kk = if ascend { k + nn } else { k };
            if gd[kk] == 0.0 {
                return Err(Error::Computation { info: 2, reason: "a denominator polynomial is null" });
            }
            let dij = gn[kk] / gd[kk];
            d[(i, j)] = dij;
            gn[kk] = 0.0;
            if nn == 0 {
                continue;
            }
            // The nn coefficients below the leading one.
            let s = if ascend { k } else { k + 1 };
            for t in s..s + nn {
                gn[t] -= dij * gd[t];
            }
            let toldef = if tol <= 0.0 {
                nn as f64 * eps * gn[s..s + nn].iter().fold(0.0f64, |a, &x| a.max(x.abs()))
            } else {
                tol
            };
            for _ in 0..nn {
                if ascend {
                    kk -= 1;
                } else {
                    kk += 1;
                }
                nn -= 1;
                if gn[kk].abs() > toldef {
                    break;
                }
            }
            ign[idx] = nn;
            if !ascend {
                for ii in 0..=nn {
                    gn[k + ii] = gn[kk + ii];
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn increasing_split() {
        // (2s^2 + 3s + 5) / (s^2 + s + 1) = 2 + (s + 3)/(s^2 + s + 1)
        let mut ign = [2];
        let mut gn = [5.0, 3.0, 2.0];
        let mut d = Mat::<f64>::zeros(1, 1);
        tb04bv(PolyOrder::Increasing, 3, &mut ign, &[2], &mut gn, &[1.0, 1.0, 1.0], d.as_mut(), 0.0).unwrap();
        assert_eq!(d[(0, 0)], 2.0);
        assert_eq!(ign[0], 1);
        assert_eq!(&gn[..2], &[3.0, 1.0]);
    }

    #[test]
    fn decreasing_split_drops_negligible() {
        // (2s^2 + 2s + 5) / (s^2 + s + 1) = 2 + 3/(s^2 + s + 1); second entry strictly proper.
        let mut ign = [2, 1];
        let mut gn = [2.0, 2.0, 5.0, 1.0, 4.0, 0.0];
        let gd = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0];
        let mut d = Mat::<f64>::zeros(2, 1);
        tb04bv(PolyOrder::Decreasing, 3, &mut ign, &[2, 2], &mut gn, &gd, d.as_mut(), 0.0).unwrap();
        assert_eq!((d[(0, 0)], d[(1, 0)]), (2.0, 0.0));
        assert_eq!(ign, [0, 1]);
        assert_eq!(gn[0], 3.0);
    }

    #[test]
    fn errors() {
        let mut d = Mat::<f64>::zeros(1, 1);
        let r = tb04bv(PolyOrder::Increasing, 2, &mut [1], &[0], &mut [1.0, 1.0], &[1.0, 0.0], d.as_mut(), 0.0);
        assert!(matches!(r, Err(Error::Computation { info: 1, .. })));
        let r = tb04bv(PolyOrder::Increasing, 2, &mut [1], &[1], &mut [1.0, 1.0], &[1.0, 0.0], d.as_mut(), 0.0);
        assert!(matches!(r, Err(Error::Computation { info: 2, .. })));
        let r = tb04bv(PolyOrder::Increasing, 0, &mut [0], &[0], &mut [], &[], d.as_mut(), 0.0);
        assert_eq!(r, Err(Error::IllegalArgument("MD")));
    }
}
