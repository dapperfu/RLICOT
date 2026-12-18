//! NF01BY: Jacobian of the error function of a one-hidden-layer tanh neural
//! network, single-output case (SSS-NF01BY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::level2::dgemv;
use crate::types::Trans;
use faer::{Col, ColRef, MatMut, MatRef};

/// Length `NSMP*(nn*(nz+2)+1)` of `J` and its leading dimension `NSMP`, the
/// values NF01BY returns in `IPAR(1)` and `LDJ` when called with `IPAR(1) < 0`.
pub fn nf01by_size(nsmp: usize, nz: usize, nn: usize) -> (usize, usize) {
    (nsmp * (nn * (nz + 2) + 1), nsmp)
}

/// NF01BY: fill the `nsmp x nwb` Jacobian `j` (`nwb = nn*(nz+2)+1`) of the
/// network with `nn` neurons, weights and biases `wb = (w(1,1..nz), ...,
/// w(nn,1..nz), ws(1..nn), b(1..nn+1))`, and inputs `z` (`nsmp x nz`). The
/// output length `L` of the Fortran routine must be 1 and is implied.
/// If `e` is given (`CJTE = 'C'`), `J'*e` is returned. If `nsmp` or `nz` is 0,
/// `j` is not referenced and `J'*e` is not computed (returns `None`).
/// Purpose: Jacobian needed by the Wiener-system identification of chapter NF.
/// Reference: Req: SSS-NF01BY, plans/20261218_173616_complete-slicot-port.md
pub fn nf01by(
    nn: usize,
    wb: ColRef<'_, f64>,
    z: MatRef<'_, f64>,
    e: Option<ColRef<'_, f64>>,
    mut j: MatMut<'_, f64>,
) -> Result<Option<Col<f64>>> {
    let (nsmp, nz) = (z.nrows(), z.ncols());
    let nwb = nn * (nz + 2) + 1;
    if wb.nrows() < nwb {
        return Err(Error::IllegalArgument("WB"));
    }
    if j.nrows() != nsmp || j.ncols() != nwb {
        return Err(Error::IllegalArgument("J"));
    }
    if let Some(e) = e {
        if e.nrows() != nsmp {
            return Err(Error::IllegalArgument("E"));
        }
    }
    if nsmp == 0 || nz == 0 {
        return Ok(None);
    }
    let eps = f64::EPSILON * 0.5;
    let sml = (f64::MIN_POSITIVE / eps).ln();
    let big = -sml;
    let ws = nz * nn;
    let ib = ws + nn;
    let bp1 = ib + nn;
    for k in 0..nsmp {
        j[(k, bp1)] = 1.0;
    }
    for i in 0..nn {
        // tmp = -2*(w_i'z + b_i); tanh = 2/(1+exp(tmp)) - 1, guarded as in Fortran.
        for k in 0..nsmp {
            let mut s = wb[ib + i];
            for l in 0..nz {
                s += z[(k, l)] * wb[i * nz + l];
            }
            let tmp = -2.0 * s;
            let t = if tmp.abs() >= big {
                if tmp > 0.0 { -1.0 } else { 1.0 }
            } else if tmp.abs() <= sml {
                0.0
            } else {
                2.0 / (1.0 + tmp.exp()) - 1.0
            };
            j[(k, ws + i)] = t;
            j[(k, ib + i)] = wb[ws + i] * (1.0 - t * t);
        }
        for l in 0..nz {
            for k in 0..nsmp {
                j[(k, i * nz + l)] = j[(k, ib + i)] * z[(k, l)];
            }
        }
    }
    Ok(e.map(|e| {
        let mut jte = Col::<f64>::zeros(nwb);
        dgemv(Trans::Yes, 1.0, j.as_ref(), e, 0.0, jte.as_mut());
        jte
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{col, mat, Mat};

    fn output(nn: usize, wb: &Col<f64>, z: &[f64]) -> f64 {
        let nz = z.len();
        let mut y = wb[nn * (nz + 2)];
        for i in 0..nn {
            let mut s = wb[nn * (nz + 1) + i];
            for l in 0..nz {
                s += wb[i * nz + l] * z[l];
            }
            y += wb[nn * nz + i] * s.tanh();
        }
        y
    }

    #[test]
    fn finite_differences() {
        let (nn, nz) = (2, 2);
        let z = mat![[0.3, -0.7], [1.1, 0.2], [-0.4, 0.9]];
        let wb = col![0.5, -0.2, 0.8, 0.1, 1.5, -0.7, 0.05, -0.3, 0.2];
        let nwb = nn * (nz + 2) + 1;
        let e = col![1.0, -2.0, 0.5];
        let mut j = Mat::<f64>::zeros(3, nwb);
        let jte = nf01by(nn, wb.as_ref(), z.as_ref(), Some(e.as_ref()), j.as_mut()).unwrap().unwrap();
        let h = 1e-6;
        for p in 0..nwb {
            for k in 0..3 {
                let zk = [z[(k, 0)], z[(k, 1)]];
                let (mut a, mut b) = (wb.clone(), wb.clone());
                a[p] += h;
                b[p] -= h;
                let d = (output(nn, &a, &zk) - output(nn, &b, &zk)) / (2.0 * h);
                assert!((j[(k, p)] - d).abs() < 1e-8, "{k} {p}");
            }
            let want: f64 = (0..3).map(|k| j[(k, p)] * e[k]).sum();
            assert!((jte[p] - want).abs() < 1e-13);
        }
        assert_eq!(nf01by_size(3, 2, 2), (27, 3));
    }
}
