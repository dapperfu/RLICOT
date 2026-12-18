//! DNRM2: Euclidean norm of a vector without overflow.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// DNRM2: `sqrt(x^T x)`, computed with scaling so intermediate squares
/// neither overflow nor underflow (classic reference BLAS algorithm).
pub fn dnrm2(x: ColRef<'_, f64>) -> f64 {
    let n = x.nrows();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return x[0].abs();
    }
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for i in 0..n {
        if x[i] != 0.0 {
            let a = x[i].abs();
            if scale < a {
                ssq = 1.0 + ssq * (scale / a) * (scale / a);
                scale = a;
            } else {
                ssq += (a / scale) * (a / scale);
            }
        }
    }
    scale * ssq.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn norm() {
        assert_eq!(dnrm2(col![3.0, -4.0].as_ref()), 5.0);
        assert_eq!(dnrm2(col![1e300, 1e300].as_ref()), 1e300 * 2f64.sqrt());
        assert_eq!(dnrm2(col![0.0, 0.0].as_ref()), 0.0);
    }
}
