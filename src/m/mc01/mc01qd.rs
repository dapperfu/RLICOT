//! MC01QD: quotient and remainder of polynomial division.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Result of [`mc01qd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mc01qd {
    /// If `da < db`, the remainder `R(x) = A(x)`; otherwise the first `db`
    /// entries are `R(x)` and the next `da-db+1` are `Q(x)`, increasing powers.
    pub rq: Vec<f64>,
    /// Degree of `B(x)` after dropping zero leading coefficients.
    pub db: usize,
    /// Number of zero leading coefficients of `B(x)` dropped (IWARN).
    pub iwarn: usize,
}

/// MC01QD: `A(x) = B(x) * Q(x) + R(x)` for real polynomials given in
/// increasing powers; `a` may be empty (zero polynomial, DA = -1)
/// (SSS-MC01QD). Fails with INFO = 1 when `B(x)` is the zero polynomial.
///
/// Reference: Req: SSS-MC01QD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01qd(a: &[f64], b: &[f64]) -> Result<Mc01qd> {
    if b.is_empty() {
        return Err(Error::IllegalArgument("DB"));
    }
    let mut db = b.len() as isize - 1;
    let mut iwarn = 0;
    while db >= 0 && b[db as usize] == 0.0 {
        db -= 1;
        iwarn += 1;
    }
    if db == -1 {
        return Err(Error::Computation { info: 1, reason: "B(x) is the zero polynomial" });
    }
    let db = db as usize;
    let mut rq = a.to_vec();
    if !a.is_empty() {
        let mut n = a.len() as isize - 1;
        while n >= db as isize {
            let nu = n as usize;
            if rq[nu] != 0.0 {
                let q = rq[nu] / b[db];
                for t in 0..db {
                    rq[nu - db + t] -= q * b[t];
                }
                rq[nu] = q;
            }
            n -= 1;
        }
    }
    Ok(Mc01qd { rq, db, iwarn })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division() {
        // x^2 - 1 = (x + 1)(x - 1) + 0, with a dropped zero in B.
        let r = mc01qd(&[-1.0, 0.0, 1.0], &[-1.0, 1.0, 0.0]).unwrap();
        assert_eq!(r, Mc01qd { rq: vec![0.0, 1.0, 1.0], db: 1, iwarn: 1 });
        // da < db: remainder is A
        let r = mc01qd(&[3.0], &[1.0, 1.0]).unwrap();
        assert_eq!(r.rq, vec![3.0]);
        assert!(mc01qd(&[], &[2.0]).unwrap().rq.is_empty());
    }

    #[test]
    fn errors() {
        assert_eq!(mc01qd(&[1.0], &[]), Err(Error::IllegalArgument("DB")));
        assert!(matches!(mc01qd(&[1.0], &[0.0]), Err(Error::Computation { info: 1, .. })));
    }
}
