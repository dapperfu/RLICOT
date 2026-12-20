//! DLAQGE: equilibrate a general matrix with given scalings.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::la::aux::{PRECISION, SAFE_MIN};
use crate::la::simd::{scal, with_mat_col};
use faer::MatMut;

/// Form of equilibration (Fortran EQUED = 'N', 'R', 'C', 'B').
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Equed {
    None,
    Row,
    Col,
    Both,
}

impl Equed {
    pub fn rows(self) -> bool {
        matches!(self, Equed::Row | Equed::Both)
    }
    pub fn cols(self) -> bool {
        matches!(self, Equed::Col | Equed::Both)
    }
}

/// Purpose: DLAQGE: scale `a` by diag(r) and/or diag(c) when the ratios
/// `rowcnd`, `colcnd` or the size `amax` call for it; returns what was done.
/// Rationale: LAPACK thresholds (0.1, safe minimum / precision) are kept.
/// Reference: plans/20261218_173616_complete-slicot-port.md
pub fn dlaqge(mut a: MatMut<'_, f64>, r: &[f64], c: &[f64], rowcnd: f64, colcnd: f64, amax: f64) -> Equed {
    const THRESH: f64 = 0.1;
    let (m, n) = (a.nrows(), a.ncols());
    if m == 0 || n == 0 {
        return Equed::None;
    }
    let small = SAFE_MIN / PRECISION;
    let large = 1.0 / small;
    let equed = if rowcnd >= THRESH && amax >= small && amax <= large {
        if colcnd >= THRESH { Equed::None } else { Equed::Col }
    } else if colcnd >= THRESH {
        Equed::Row
    } else {
        Equed::Both
    };
    // Reference: plans/20261219_184953_simd-vectorization.md
    for j in 0..n {
        let r = &r[..m];
        with_mat_col(a.as_mut(), j, |d| match equed {
            Equed::None => {}
            Equed::Col => scal(c[j], d),
            Equed::Row => d.iter_mut().zip(r).for_each(|(x, ri)| *x *= ri),
            Equed::Both => d.iter_mut().zip(r).for_each(|(x, ri)| *x *= ri * c[j]),
        });
    }
    equed
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn chooses_scaling() {
        let mut a = mat![[4.0, 1.0], [0.5, 0.25]];
        let e = dlaqge(a.as_mut(), &[0.25, 2.0], &[1.0, 2.0], 0.05, 0.5, 4.0);
        assert_eq!(e, Equed::Row);
        assert_eq!(a, mat![[1.0, 0.25], [1.0, 0.5]]);
        let mut b = mat![[1.0]];
        assert_eq!(dlaqge(b.as_mut(), &[1.0], &[1.0], 1.0, 1.0, 1.0), Equed::None);
    }
}
