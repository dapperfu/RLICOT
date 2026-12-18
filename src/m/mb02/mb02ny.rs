//! MB02NY: separate a zero singular value of a bidiagonal submatrix (SSS-MB02NY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::dlartg::dlartg;
use crate::la::dlasr::{dlasr, Direct, Pivot};
use crate::types::Side;
use faer::MatMut;

/// Purpose: Set `q[i] = 0` and annihilate `e[i-1]` (if i > 0) and `e[i]` (if
/// i < k) of the bidiagonal matrix with diagonal `q` (length p = min(M, N))
/// and superdiagonal `e`, by Givens rotations S' J T.
/// Rationale: Left rotations are postmultiplied into `u` (M-by-p) and right
/// rotations into `v` (N-by-p) when given; `None` means not referenced.
/// Assumptions: `i` and `k` are 0-based (Fortran I-1, K-1), `i <= k < p`.
/// Reference: Req: SSS-MB02NY, plans/20261218_173616_complete-slicot-port.md
pub fn mb02ny(
    i: usize,
    k: usize,
    q: &mut [f64],
    e: &mut [f64],
    u: Option<MatMut<'_, f64>>,
    v: Option<MatMut<'_, f64>>,
) -> Result<()> {
    let p = q.len();
    if p == 0 {
        return Ok(());
    }
    if e.len() + 1 < p {
        return Err(Error::IllegalArgument("E"));
    }
    if k >= p || i > k {
        return Err(Error::IllegalArgument("K"));
    }
    if u.as_ref().is_some_and(|u| u.ncols() < p) {
        return Err(Error::IllegalArgument("U"));
    }
    if v.as_ref().is_some_and(|v| v.ncols() < p) {
        return Err(Error::IllegalArgument("V"));
    }
    q[i] = 0.0;
    if i < k {
        let nrot = k - i;
        let (mut c, mut s) = (0.0, 1.0);
        let (mut cs, mut ss) = (Vec::with_capacity(nrot), Vec::with_capacity(nrot));
        for l in i..k {
            let g = e[l];
            e[l] = c * g;
            let (cn, sn, r) = dlartg(q[l + 1], s * g);
            (c, s) = (cn, sn);
            q[l + 1] = r;
            cs.push(c);
            ss.push(s);
        }
        if let Some(u) = u {
            dlasr(Side::Right, Pivot::Top, Direct::Forward, &cs, &ss, u.subcols_mut(i, nrot + 1));
        }
    }
    if i > 0 {
        let mut f = e[i - 1];
        e[i - 1] = 0.0;
        let (mut cs, mut ss) = (vec![0.0; i], vec![0.0; i]);
        for l in (1..i).rev() {
            let (c, s, r) = dlartg(q[l], f);
            q[l] = r;
            cs[l] = c;
            ss[l] = s;
            let g = e[l - 1];
            f = -s * g;
            e[l - 1] = c * g;
        }
        let (c, s, r) = dlartg(q[0], f);
        q[0] = r;
        cs[0] = c;
        ss[0] = s;
        if let Some(v) = v {
            dlasr(Side::Right, Pivot::Bottom, Direct::Backward, &cs, &ss, v.subcols_mut(0, i + 1));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    fn bidiag(q: &[f64], e: &[f64]) -> Mat<f64> {
        let p = q.len();
        Mat::from_fn(p, p, |r, c| if r == c { q[r] } else if c == r + 1 { e[r] } else { 0.0 })
    }

    #[test]
    fn preserves_u_j_vt() {
        for (i, k) in [(2, 2), (4, 4), (1, 1)] {
            check(i, k);
        }
    }

    fn check(i: usize, k: usize) {
        let mut q0 = [1.0, 2.0, 1.5, 3.0, 4.0];
        q0[i] = 1e-18;
        let e0 = [0.5, 0.7, 0.9, 1.1];
        let mut q0z = q0;
        q0z[i] = 0.0;
        let j0 = bidiag(&q0z, &e0);
        let (mut q, mut e) = (q0, e0);
        let mut u = Mat::<f64>::identity(5, 5);
        let mut v = Mat::<f64>::identity(5, 5);
        mb02ny(i, k, &mut q, &mut e, Some(u.as_mut()), Some(v.as_mut())).unwrap();
        if i > 0 {
            assert_eq!(e[i - 1], 0.0);
        }
        if i < k {
            assert_eq!(e[i], 0.0);
        }
        let j = bidiag(&q, &e);
        let back: Mat<f64> = &u * &j * v.transpose();
        assert!((&back - &j0).norm_max() < 1e-14, "i={i} k={k}");
    }

    /// Left rotations for I = 1, K = 5, checked against the Fortran MB02NY output.
    #[test]
    fn matches_fortran_left_rotations() {
        let mut q = [1e-18, 2.0, 1.5, 3.0, 4.0];
        let mut e = [0.5, 0.7, 0.9, 1.1];
        let mut u = Mat::<f64>::identity(5, 5);
        mb02ny(0, 4, &mut q, &mut e, Some(u.as_mut()), None).unwrap();
        let qf = [0.0, 2.0615528128088303, 1.5095772684469533, 3.0017070517580633, 4.0001719772178390];
        let ef = [0.0, 0.67909975010173229, 0.89429009578878615, 1.0993744369781955];
        let u0 = [9.6339795395315519E-01, -2.4253562503633297E-01, -1.0910728837510245E-01, -3.2506025967816363E-02, -8.9336894014296064E-03];
        for j in 0..5 {
            assert!((q[j] - qf[j]).abs() < 1e-14);
            assert!((u[(0, j)] - u0[j]).abs() < 1e-14);
        }
        for j in 0..4 {
            assert!((e[j] - ef[j]).abs() < 1e-14);
        }
    }
}
