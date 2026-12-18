//! MC01SX: exponent spread of a floating-point sequence.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// MC01SX: `max(e) - min(e)` over the first entry and every later entry
/// with nonzero mantissa, for the sequence `mant[i] * b**e[i]`
/// (SSS-MC01SX). The caller passes the slice `LB..=UB`; it must be
/// nonempty and `e` and `mant` must have equal length.
///
/// Reference: Req: SSS-MC01SX, plans/20261218_173616_complete-slicot-port.md
pub fn mc01sx(e: &[i32], mant: &[f64]) -> i32 {
    let mut maxe = e[0];
    let mut mine = maxe;
    for (&ej, &mj) in e.iter().zip(mant).skip(1) {
        if mj != 0.0 {
            maxe = maxe.max(ej);
            mine = mine.min(ej);
        }
    }
    maxe - mine
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread() {
        assert_eq!(mc01sx(&[1, 5, -3, 9], &[1.0, 2.0, 1.0, 0.0]), 8);
        assert_eq!(mc01sx(&[4], &[0.0]), 0);
    }
}
