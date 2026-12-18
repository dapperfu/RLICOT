//! IDAMAX: index of the element of largest magnitude.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// IDAMAX: zero-based index of the first element with the largest `|x(i)|`
/// (0 for an empty vector, as the Fortran returns 0 for N < 1).
pub fn idamax(x: ColRef<'_, f64>) -> usize {
    let mut k = 0;
    let mut m = -1.0f64;
    for i in 0..x.nrows() {
        if x[i].abs() > m {
            m = x[i].abs();
            k = i;
        }
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::col;

    #[test]
    fn first_largest() {
        assert_eq!(idamax(col![1.0, -3.0, 3.0, 2.0].as_ref()), 1);
    }
}
