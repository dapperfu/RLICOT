//! NF01BV: `J'J + c*I` for a full Jacobian, in full or packed storage (SSS-NF01BV).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::la::aux::dlaset;
use crate::la::level3::dsyrk;
use crate::types::{Part, Trans, Uplo};
use faer::{Mat, MatRef};

/// Storage scheme of the result (Fortran STOR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stor {
    /// 'F': n-by-n matrix.
    Full,
    /// 'P': packed triangle, column by column, n(n+1)/2 entries.
    Packed,
}

/// Result of [`nf01bv`].
#[derive(Debug, Clone, PartialEq)]
pub enum Jtj {
    /// Only the `uplo` triangle is set; the other triangle is zero.
    Full(Mat<f64>),
    /// Packed `uplo` triangle.
    Packed(Vec<f64>),
}

/// Purpose: Form the `uplo` triangle of `J'J + c*I`, where J is the leading
/// `ipar[0]`-by-n part of `j` and `c = dpar[0]`.
/// Reference: Req: SSS-NF01BV, plans/20261218_173616_complete-slicot-port.md
pub fn nf01bv(stor: Stor, uplo: Uplo, ipar: &[i32], dpar: &[f64], j: MatRef<'_, f64>) -> Result<Jtj> {
    let n = j.ncols();
    let m = match ipar.first() {
        None => return Err(Error::IllegalArgument("LIPAR")),
        Some(&v) if v < 0 => return Err(Error::IllegalArgument("IPAR")),
        Some(&v) => v as usize,
    };
    let c = *dpar.first().ok_or(Error::IllegalArgument("LDPAR"))?;
    if j.nrows() < m {
        return Err(Error::IllegalArgument("J"));
    }
    let j = j.subrows(0, m);
    let part = if uplo == Uplo::Upper { Part::Upper } else { Part::Lower };
    match stor {
        Stor::Full => {
            let mut a = Mat::<f64>::zeros(n, n);
            dlaset(part, 0.0, c, a.as_mut());
            if m > 0 && n > 0 {
                dsyrk(uplo, Trans::Yes, 1.0, j, 1.0, a.as_mut());
            }
            Ok(Jtj::Full(a))
        }
        Stor::Packed => {
            let mut p = Vec::with_capacity(n * (n + 1) / 2);
            let dot = |a: usize, b: usize| -> f64 { (0..m).map(|r| j[(r, a)] * j[(r, b)]).sum() };
            for col in 0..n {
                let rows: Box<dyn Iterator<Item = usize>> =
                    if uplo == Uplo::Upper { Box::new(0..=col) } else { Box::new(col..n) };
                for row in rows {
                    let v = if m == 0 { 0.0 } else { dot(row, col) };
                    p.push(if row == col { v + c } else { v });
                }
            }
            Ok(Jtj::Packed(p))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn full_and_packed() {
        let j = mat![[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]];
        // m = 2 uses the first two rows: J'J = [[10, 14], [14, 20]].
        let Jtj::Full(f) = nf01bv(Stor::Full, Uplo::Upper, &[2], &[0.5], j.as_ref()).unwrap() else { panic!() };
        assert_eq!(f, mat![[10.5, 14.0], [0.0, 20.5]]);
        let Jtj::Full(f) = nf01bv(Stor::Full, Uplo::Lower, &[2], &[0.5], j.as_ref()).unwrap() else { panic!() };
        assert_eq!(f, mat![[10.5, 0.0], [14.0, 20.5]]);
        let up = nf01bv(Stor::Packed, Uplo::Upper, &[2], &[0.5], j.as_ref()).unwrap();
        assert_eq!(up, Jtj::Packed(vec![10.5, 14.0, 20.5]));
        let lo = nf01bv(Stor::Packed, Uplo::Lower, &[0], &[2.0], j.as_ref()).unwrap();
        assert_eq!(lo, Jtj::Packed(vec![2.0, 0.0, 2.0]));
        assert!(nf01bv(Stor::Full, Uplo::Upper, &[4], &[0.0], j.as_ref()).is_err());
        assert!(nf01bv(Stor::Full, Uplo::Upper, &[-1], &[0.0], j.as_ref()).is_err());
    }
}
