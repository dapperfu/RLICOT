//! DGEEQU: row and column scalings to equilibrate a general matrix.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::SAFE_MIN;
use faer::MatRef;

/// Scalings computed by DGEEQU.
#[derive(Debug, Clone, PartialEq)]
pub struct Equilibration {
    pub r: Vec<f64>,
    pub c: Vec<f64>,
    pub rowcnd: f64,
    pub colcnd: f64,
    pub amax: f64,
}

/// Purpose: DGEEQU: row scalings `r` and column scalings `c` so that the
/// largest entry of each row and column of diag(r) A diag(c) is 1 in magnitude.
/// Rationale: LAPACK semantics; `Err(i)` is LAPACK's INFO = i > 0 (row i, or
/// column i - m, is exactly zero, 1-based).
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dgeequ(a: MatRef<'_, f64>) -> Result<Equilibration, usize> {
    let (m, n) = (a.nrows(), a.ncols());
    let mut e = Equilibration { r: vec![0.0; m], c: vec![0.0; n], rowcnd: 1.0, colcnd: 1.0, amax: 0.0 };
    if m == 0 || n == 0 {
        return Ok(e);
    }
    let smlnum = SAFE_MIN;
    let bignum = 1.0 / smlnum;
    for j in 0..n {
        for i in 0..m {
            e.r[i] = e.r[i].max(a[(i, j)].abs());
        }
    }
    let rcmin = e.r.iter().cloned().fold(bignum, f64::min);
    let rcmax = e.r.iter().cloned().fold(0.0, f64::max);
    e.amax = rcmax;
    if rcmin == 0.0 {
        return Err(e.r.iter().position(|&v| v == 0.0).unwrap() + 1);
    }
    for v in e.r.iter_mut() {
        *v = 1.0 / v.max(smlnum).min(bignum);
    }
    e.rowcnd = rcmin.max(smlnum) / rcmax.min(bignum);
    for j in 0..n {
        for i in 0..m {
            e.c[j] = e.c[j].max(a[(i, j)].abs() * e.r[i]);
        }
    }
    let rcmin = e.c.iter().cloned().fold(bignum, f64::min);
    let rcmax = e.c.iter().cloned().fold(0.0, f64::max);
    if rcmin == 0.0 {
        return Err(m + e.c.iter().position(|&v| v == 0.0).unwrap() + 1);
    }
    for v in e.c.iter_mut() {
        *v = 1.0 / v.max(smlnum).min(bignum);
    }
    e.colcnd = rcmin.max(smlnum) / rcmax.min(bignum);
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn scalings() {
        let a = mat![[4.0, 1.0], [0.5, 0.25]];
        let e = dgeequ(a.as_ref()).unwrap();
        assert_eq!(e.r, vec![0.25, 2.0]);
        assert_eq!(e.c, vec![1.0, 2.0]);
        assert_eq!((e.rowcnd, e.colcnd, e.amax), (0.125, 0.5, 4.0));
        assert_eq!(dgeequ(mat![[1.0, 0.0], [0.0, 0.0]].as_ref()), Err(2));
    }
}
