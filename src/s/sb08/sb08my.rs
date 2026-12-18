//! SB08MY: coefficients of `B(s) = A(s) * A(-s)` and their accuracy bound (SSS-SB08MY).
//! Reference: plans/20261218_173616_complete-slicot-port.md

/// SB08MY: for `A(s)` with coefficients `a` (increasing powers of s, degree
/// `a.len() - 1`), returns the coefficients of `B(s) = A(s) * A(-s)` in
/// increasing powers of `s^2`, and `3 * max_i(sum |terms of b_i|) * epsb`,
/// where `epsb` is the machine precision on entry.
/// Reference: Req: SSS-SB08MY, plans/20261218_173616_complete-slicot-port.md
pub fn sb08my(a: &[f64], epsb: f64) -> (Vec<f64>, f64) {
    let da = a.len().saturating_sub(1);
    let mut b = vec![0.0; a.len()];
    let mut signi = 1.0;
    let mut maxsa = 0.0f64;
    for i in 0..a.len() {
        let mut sabs = a[i] * a[i];
        let mut sa = signi * sabs;
        let mut signk = -2.0 * signi;
        for k in 1..=i.min(da - i) {
            let term = signk * a[i - k] * a[i + k];
            sa += term;
            sabs += term.abs();
            signk = -signk;
        }
        b[i] = sa;
        maxsa = maxsa.max(sabs);
        signi = -signi;
    }
    (b, 3.0 * maxsa * epsb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product() {
        // A(s) = 1 + 2s + 3s^2: A(s)A(-s) = 1 + (6 - 4)s^2 + 9s^4.
        let (b, e) = sb08my(&[1.0, 2.0, 3.0], 1.0);
        assert_eq!(b, vec![1.0, 2.0, 9.0]);
        assert_eq!(e, 3.0 * 10.0);
        assert_eq!(sb08my(&[], 1.0), (vec![], 0.0));
    }
}
