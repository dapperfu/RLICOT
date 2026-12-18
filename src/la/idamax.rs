//! IDAMAX: index of the first entry of largest absolute value.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::ColRef;

/// IDAMAX: 0-based index of the first entry of largest `|x_i|`; 0 for an empty vector.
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
    fn first_max() {
        assert_eq!(idamax(col![1.0, -3.0, 3.0, 2.0].as_ref()), 1);
    }
}
