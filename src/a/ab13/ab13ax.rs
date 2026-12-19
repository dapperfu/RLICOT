//! AB13AX: Hankel-norm of a stable system with `A` in real Schur form (SSS-AB13AX).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};
use crate::m::mb03::mb03ud;
use crate::s::sb03::sb03ou;
use crate::types::Dico;
use faer::{Mat, MatRef};

/// Output of [`ab13ax`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ab13ax {
    /// Hankel-norm of G (the Fortran function value, `hsv[0]`; 0 when min(n,m,p) = 0).
    pub norm: f64,
    /// Hankel singular values in decreasing order (empty when min(n,m,p) = 0).
    pub hsv: Vec<f64>,
}

/// Purpose: Hankel-norm and Hankel singular values of the stable system
/// `(A,B,C)` (`a` n x n in real Schur form, `b` n x m, `c` p x n).
/// Rationale: Same square-root steps as the Fortran: SB03OU for the
/// observability factor R and controllability factor S, the triangular
/// product R*S in DTPMV order, MB03UD for its singular values, then scaling.
/// Assumptions: inputs are not modified.
/// Constraints: `Computation{info:1}` A not stable (convergent); `info:2` SVD failure.
/// Reference: Req: SSS-AB13AX, plans/20261218_173616_complete-slicot-port.md
pub fn ab13ax(dico: Dico, a: MatRef<'_, f64>, b: MatRef<'_, f64>, c: MatRef<'_, f64>) -> Result<Ab13ax> {
    let discr = dico == Dico::Discrete;
    let n = a.nrows();
    let (m, p) = (b.ncols(), c.nrows());
    if a.ncols() != n {
        return Err(Error::IllegalArgument("A"));
    }
    if b.nrows() != n {
        return Err(Error::IllegalArgument("B"));
    }
    if c.ncols() != n {
        return Err(Error::IllegalArgument("C"));
    }
    if n.min(m).min(p) == 0 {
        return Ok(Ab13ax { norm: 0.0, hsv: Vec::new() });
    }
    let unstable = || Error::Computation { info: 1, reason: "the state matrix A is not stable (convergent)" };
    // Observability factor R: A'*(R'*R) + (R'*R)*A + scaleo^2*C'*C = 0 (or discrete form).
    let mut cw = c.to_owned();
    let mut r = Mat::<f64>::zeros(n, n);
    let o = sb03ou(discr, false, a, cw.as_mut(), r.as_mut()).map_err(|_| unstable())?;
    if o.perturbed {
        return Err(unstable());
    }
    let scaleo = o.scale;
    // Controllability factor S: A*(S*S') + (S*S')*A' + scalec^2*B*B' = 0 (or discrete form).
    // The Fortran does not test this second INFO; an error here cannot occur after the first call succeeded.
    let mut bw = b.to_owned();
    let mut s = Mat::<f64>::zeros(n, n);
    let scalec = sb03ou(discr, true, a, bw.as_mut(), s.as_mut()).map_err(|_| unstable())?.scale;
    // R*S column by column, as DTPMV('Upper','NoTranspose','NonUnit', i, R, S(:,i)).
    for i in 0..n {
        for i2 in i + 1..n {
            s[(i2, i)] = 0.0;
        }
        for j in 0..=i {
            let t = s[(j, i)];
            if t != 0.0 {
                for k in 0..j {
                    s[(k, i)] += t * r[(k, j)];
                }
                s[(j, i)] *= r[(j, j)];
            }
        }
    }
    let (sv, _) = mb03ud(false, false, s.as_mut())
        .map_err(|_| Error::Computation { info: 2, reason: "the computation of Hankel singular values failed" })?;
    let f = 1.0 / scalec / scaleo;
    let hsv: Vec<f64> = sv.iter().map(|x| f * x).collect();
    Ok(Ab13ax { norm: hsv[0], hsv })
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn first_order() {
        // G(s) = 1/(s+1): Hankel singular value 1/2.
        let a = mat![[-1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        let r = ab13ax(Dico::Continuous, a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
        assert!((r.norm - 0.5).abs() < 1e-14);
    }

    #[test]
    fn unstable() {
        let a = mat![[1.0]];
        let b = mat![[1.0]];
        let c = mat![[1.0]];
        assert!(ab13ax(Dico::Continuous, a.as_ref(), b.as_ref(), c.as_ref()).is_err());
    }
}
