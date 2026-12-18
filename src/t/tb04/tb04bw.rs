//! TB04BW: add a real matrix D to a rational matrix G.
//! Reference: Req: SSS-TB04BW, plans/20261218_173616_complete-slicot-port.md

use super::tb04bv::{check_poly_args, PolyOrder};
use crate::error::Result;
use faer::MatRef;

/// TB04BW: overwrite the numerators `gn` (and degrees `ign`) of the `p x m`
/// rational matrix `G = GN ./ GD` by those of `G + D`; denominators are
/// unchanged. Storage is as in [`super::tb04bv`]: polynomial `(i,j)` at
/// `gn[(j*p+i)*md ..][..md]`, degrees column-wise. A zero `g(i,j)` (degree 0
/// numerator equal to 0) is taken to have denominator 1.
pub fn tb04bw(
    order: PolyOrder,
    md: usize,
    ign: &mut [usize],
    igd: &[usize],
    gn: &mut [f64],
    gd: &[f64],
    d: MatRef<'_, f64>,
) -> Result<()> {
    let (p, m) = (d.nrows(), d.ncols());
    check_poly_args(p, m, md, ign, igd, gn, gd)?;
    let ascend = order == PolyOrder::Increasing;
    for j in 0..m {
        for i in 0..p {
            let dij = d[(i, j)];
            if dij == 0.0 {
                continue;
            }
            let idx = j * p + i;
            let k = idx * md;
            let (nn, nd) = (ign[idx], igd[idx]);
            if nn == 0 && nd == 0 {
                gn[k] = if gn[k] == 0.0 { dij } else { gn[k] + dij * gd[k] };
                continue;
            }
            let km = nn.min(nd) + 1;
            let axpy = |gn: &mut [f64], x: usize, y: usize| {
                for t in 0..km {
                    gn[y + t] += dij * gd[x + t];
                }
            };
            if ascend {
                axpy(gn, k, k);
                if nn < nd {
                    for ii in k + km..=k + nd {
                        gn[ii] = dij * gd[ii];
                    }
                    ign[idx] = nd;
                }
            } else if nn < nd {
                let kk = k + nd - nn;
                for ii in (k..=k + nn).rev() {
                    gn[ii + nd - nn] = gn[ii];
                }
                for ii in k..kk {
                    gn[ii] = dij * gd[ii];
                }
                ign[idx] = nd;
                axpy(gn, kk, kk);
            } else {
                axpy(gn, k, k + nn - nd);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn add_constant_both_orders() {
        // (s + 3)/(s^2 + s + 1) + 2 = (2s^2 + 3s + 5)/(s^2 + s + 1)
        let d = mat![[2.0]];
        let mut ign = [1];
        let mut gn = [3.0, 1.0, 0.0];
        tb04bw(PolyOrder::Increasing, 3, &mut ign, &[2], &mut gn, &[1.0, 1.0, 1.0], d.as_ref()).unwrap();
        assert_eq!((ign[0], gn), (2, [5.0, 3.0, 2.0]));
        let mut ign = [1];
        let mut gn = [1.0, 3.0, 0.0];
        tb04bw(PolyOrder::Decreasing, 3, &mut ign, &[2], &mut gn, &[1.0, 1.0, 1.0], d.as_ref()).unwrap();
        assert_eq!((ign[0], gn), (2, [2.0, 3.0, 5.0]));
    }

    #[test]
    fn zero_entry_gets_d() {
        let d = mat![[4.0]];
        let mut gn = [0.0];
        tb04bw(PolyOrder::Increasing, 1, &mut [0], &[0], &mut gn, &[7.0], d.as_ref()).unwrap();
        assert_eq!(gn[0], 4.0);
    }
}
