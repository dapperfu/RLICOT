//! MC01RD: P(x) = P1(x) * P2(x) + alpha * P3(x).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// MC01RD: coefficients of `P(x) = P1(x) * P2(x) + alpha * P3(x)` for real
/// polynomials given in increasing powers (SSS-MC01RD). An empty slice is
/// the zero polynomial (degree -1).
///
/// Returns the coefficients of `P(x)` with zero leading coefficients
/// removed, so its length is DP3+1; empty when `P(x)` is zero.
///
/// Reference: Req: SSS-MC01RD, plans/20261218_173616_complete-slicot-port.md
pub fn mc01rd(alpha: f64, p1: &[f64], p2: &[f64], p3: &[f64]) -> Vec<f64> {
    fn trimmed(p: &[f64]) -> &[f64] {
        let mut d = p.len();
        while d > 0 && p[d - 1] == 0.0 {
            d -= 1;
        }
        &p[..d]
    }
    let p1 = trimmed(p1);
    let p2 = trimmed(p2);
    let p3: &[f64] = if alpha == 0.0 { &[] } else { trimmed(p3) };
    let mut p: Vec<f64> = p3.iter().map(|x| alpha * x).collect();
    if p1.is_empty() || p2.is_empty() {
        return p;
    }
    let n = p1.len() + p2.len() - 1;
    if p.len() < n {
        p.resize(n, 0.0);
    }
    // Reference: plans/20261219_184953_simd-vectorization.md
    // Convolution as contiguous dots against the reversed p2.
    let p2r: Vec<f64> = p2.iter().rev().copied().collect();
    for (i, pi) in p.iter_mut().enumerate().take(n) {
        let lo = i.saturating_sub(p2.len() - 1);
        let hi = i.min(p1.len() - 1);
        let start = p2.len() - 1 - (i - lo);
        let s = crate::la::simd::dot(&p1[lo..=hi], &p2r[start..start + hi - lo + 1]);
        *pi += s;
    }
    let d = trimmed(&p).len();
    p.truncate(d);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cases() {
        // (1 + x)(1 - x) + 1 * x^2 = 1
        assert_eq!(mc01rd(1.0, &[1.0, 1.0], &[1.0, -1.0], &[0.0, 0.0, 1.0]), vec![1.0]);
        // zero factor: alpha * P3 only
        assert_eq!(mc01rd(2.0, &[0.0], &[1.0], &[1.0, 3.0, 0.0]), vec![2.0, 6.0]);
        assert!(mc01rd(0.0, &[], &[1.0], &[5.0]).is_empty());
        // constant factor
        assert_eq!(mc01rd(0.0, &[2.0], &[1.0, 2.0, 3.0], &[]), vec![2.0, 4.0, 6.0]);
    }
}
