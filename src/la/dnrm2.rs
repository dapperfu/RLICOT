//! DNRM2: Euclidean norm of a vector, without destructive overflow.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// DNRM2: `||x||_2`.
pub fn dnrm2(x: ColRef<'_, f64>) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for i in 0..x.nrows() {
        let v = x[i];
        if v != 0.0 {
            let a = v.abs();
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
        assert_eq!(dnrm2(col![1e300, 1e300].as_ref()), 2f64.sqrt() * 1e300);
        assert_eq!(dnrm2(faer::Col::<f64>::zeros(0).as_ref()), 0.0);
    }
}
