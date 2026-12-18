//! MC01SW: mantissa and exponent of a real number in base B.
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// MC01SW: `(m, e)` with `a = m * b**e` and `1 <= |m| < b`; `(0, 0)` when
/// `a = 0` (SSS-MC01SW). `b` is the base, `b >= 2`.
///
/// Reference: Req: SSS-MC01SW, plans/20261218_173616_complete-slicot-port.md
pub fn mc01sw(a: f64, b: i32) -> (f64, i32) {
    if a == 0.0 {
        return (0.0, 0);
    }
    let db = f64::from(b);
    let mut m = a.abs();
    let mut e = 0;
    while m >= db {
        m /= db;
        e += 1;
    }
    while m < 1.0 {
        m *= db;
        e -= 1;
    }
    if a < 0.0 {
        m = -m;
    }
    (m, e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(mc01sw(0.0, 2), (0.0, 0));
        assert_eq!(mc01sw(-12.0, 2), (-1.5, 3));
        assert_eq!(mc01sw(0.25, 2), (1.0, -2));
        assert_eq!(mc01sw(500.0, 10), (5.0, 2));
    }
}
