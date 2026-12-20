//! DG01OD: fast Hartley transform of a real signal (SSS-DG01OD).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use crate::error::{Error, Result};

/// Bit-reversal scrambling of the signal (Fortran SCR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scramble {
    /// 'N': not scrambled.
    None,
    /// 'I': the input signal is bit-reversed.
    Input,
    /// 'O': the output transform is bit-reversed.
    Output,
}

/// Availability of the precomputed weight vector (Fortran WGHT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    /// 'A': `w` holds weights from a previous call with the same N.
    Available,
    /// 'N': weights are computed; set to `Available` on exit when N > 1.
    NotAvailable,
}

/// DG01OD: in-place Hartley transform of `a` (N = `a.len()`, a power of 2, or 0).
/// `w` holds the long weight vector, length at least N - log2(N) (not
/// referenced when N <= 1).
///
/// Purpose: Port of SLICOT DG01OD.
/// Rationale: Butterfly loops and weight generation follow the Fortran so the weight vector is interchangeable.
/// Reference: Req: SSS-DG01OD, plans/20261218_173616_complete-slicot-port.md
pub fn dg01od(scr: Scramble, wght: &mut Weights, a: &mut [f64], w: &mut [f64]) -> Result<()> {
    let n = a.len();
    if n >= 1 && !n.is_power_of_two() {
        return Err(Error::IllegalArgument("N"));
    }
    if n <= 1 {
        return Ok(());
    }
    let m = n.trailing_zeros() as usize;
    if w.len() < n - m {
        return Err(Error::IllegalArgument("W"));
    }
    let lfwd = scr != Scramble::Output;
    let lscr = scr != Scramble::None;
    // 1-based accessors keep the Fortran index arithmetic readable.
    macro_rules! a_ { ($i:expr) => { a[$i - 1] }; }
    macro_rules! w_ { ($i:expr) => { w[$i - 1] }; }

    if *wght == Weights::NotAvailable {
        let mut r1 = 1usize;
        let mut len = 1usize;
        let mut th = 4.0 * 1.0f64.atan() / n as f64;
        for _ in 1..=m.saturating_sub(2) {
            len *= 2;
            th *= 2.0;
            let (cf, sf) = (th.cos(), th.sin());
            w_!(r1) = cf;
            w_!(r1 + 1) = sf;
            r1 += 2;
            let mut i = 1;
            while i + 2 <= len {
                let (wi, wi1) = (w_!(i), w_!(i + 1));
                w_!(r1) = cf * wi - sf * wi1;
                w_!(r1 + 1) = sf * wi + cf * wi1;
                r1 += 2;
                i += 2;
            }
        }
        let mut p1 = 3usize;
        let mut q1 = r1 as isize - 2;
        for _ in (1..=m.saturating_sub(2)).rev() {
            let mut i = p1;
            while i as isize <= q1 {
                w_!(r1) = w_!(i);
                w_!(r1 + 1) = w_!(i + 1);
                r1 += 2;
                i += 4;
            }
            p1 = (q1 + 4) as usize;
            q1 = r1 as isize - 2;
        }
        *wght = Weights::Available;
    }

    if lfwd && !lscr {
        let mut j = 1usize;
        for i in 1..=n {
            if j > i {
                a.swap(i - 1, j - 1);
            }
            let mut l = n / 2;
            while j > l {
                j -= l;
                l /= 2;
                if l < 2 {
                    break;
                }
            }
            j += l;
        }
    }

    if lfwd {
        let mut j = 2;
        while j <= n {
            let t1 = a_!(j);
            a_!(j) = a_!(j - 1) - t1;
            a_!(j - 1) += t1;
            j += 2;
        }
        let mut len = 1usize;
        let mut wpos = n + 1 - 2 * m;
        for _ in 1..m {
            len *= 2;
            let (mut p2, mut q2, mut r2) = (1usize, len + 1, len / 2 + 1);
            let mut s2 = r2 + q2 - 1;
            for _ in 0..n / (2 * len) {
                let t1 = a_!(q2);
                a_!(q2) = a_!(p2) - t1;
                a_!(p2) += t1;
                let t1 = a_!(s2);
                a_!(s2) = a_!(r2) - t1;
                a_!(r2) += t1;
                butterfly::<true>(&mut a[p2 - 1..p2 - 1 + 2 * len], &w[wpos - 1..wpos - 1 + len - 2]);
                p2 += 2 * len;
                q2 += 2 * len;
                r2 += 2 * len;
                s2 += 2 * len;
            }
            wpos = (wpos + 2).saturating_sub(2 * len); // final value unused
        }
    } else {
        let mut wpos = 1usize;
        let mut len = n;
        for _ in (1..m).rev() {
            len /= 2;
            let (mut p2, mut q2, mut r2) = (1usize, len + 1, len / 2 + 1);
            let mut s2 = r2 + q2 - 1;
            for _ in 0..n / (2 * len) {
                let t1 = a_!(q2);
                a_!(q2) = a_!(p2) - t1;
                a_!(p2) += t1;
                let t1 = a_!(s2);
                a_!(s2) = a_!(r2) - t1;
                a_!(r2) += t1;
                butterfly::<false>(&mut a[p2 - 1..p2 - 1 + 2 * len], &w[wpos - 1..wpos - 1 + len - 2]);
                p2 += 2 * len;
                q2 += 2 * len;
                r2 += 2 * len;
                s2 += 2 * len;
            }
            wpos = wpos + len - 2;
        }
        let mut j = 2;
        while j <= n {
            let t1 = a_!(j);
            a_!(j) = a_!(j - 1) - t1;
            a_!(j - 1) += t1;
            j += 2;
        }
    }
    Ok(())
}

/// One block of `2*len` entries of a Hartley stage: the ascending streams
/// p (offset 1) and q (offset len + 1) are paired with the descending
/// streams r and s through the interleaved cos/sin weights `w`
/// (`len - 2` values). `FWD` selects the forward or the inverse butterfly.
/// Disjoint slices let LLVM vectorize it; each element is computed exactly
/// as in the scalar loop.
/// Reference: plans/20261219_184953_simd-vectorization.md
fn butterfly<const FWD: bool>(blk: &mut [f64], w: &[f64]) {
    let len = blk.len() / 2;
    let h = len / 2;
    let (lo, hi) = blk.split_at_mut(len);
    let (p, r) = lo[1..].split_at_mut(h);
    let (q, s) = hi[1..].split_at_mut(h);
    let cnt = h - 1;
    let (p, q) = (&mut p[..cnt], &mut q[..cnt]);
    for (k, ((pk, qk), wk)) in p.iter_mut().zip(q.iter_mut()).zip(w.chunks_exact(2)).enumerate() {
        let (cf, sf) = (wk[0], wk[1]);
        let (rk, sk) = (&mut r[cnt - 1 - k], &mut s[cnt - 1 - k]);
        if FWD {
            let t1 = cf * *qk + sf * *sk;
            let t2 = -cf * *sk + sf * *qk;
            *qk = *pk - t1;
            *pk += t1;
            *sk = *rk - t2;
            *rk += t2;
        } else {
            let t1 = *pk - *qk;
            let t2 = *rk - *sk;
            *pk += *qk;
            *rk += *sk;
            *qk = cf * t1 + sf * t2;
            *sk = -cf * t2 + sf * t1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        (0..n)
            .map(|k| {
                x.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let t = 2.0 * std::f64::consts::PI * (k * i) as f64 / n as f64;
                        v * (t.cos() + t.sin())
                    })
                    .sum()
            })
            .collect()
    }

    fn bitrev(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        let b = n.trailing_zeros();
        (0..n).map(|i| x[i.reverse_bits() >> (usize::BITS - b)]).collect()
    }

    #[test]
    fn all_modes_match_naive() {
        for n in [2usize, 4, 8, 32, 64] {
            let x: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).sin() + 0.2).collect();
            let h = naive(&x);
            let mut w = vec![0.0; n];
            let mut wg = Weights::NotAvailable;
            let mut a = x.clone();
            dg01od(Scramble::None, &mut wg, &mut a, &mut w).unwrap();
            assert_eq!(wg, Weights::Available);
            for k in 0..n {
                assert!((a[k] - h[k]).abs() < 1e-10, "N n={n} k={k}");
            }
            let mut a = bitrev(&x);
            dg01od(Scramble::Input, &mut wg, &mut a, &mut w).unwrap();
            for k in 0..n {
                assert!((a[k] - h[k]).abs() < 1e-10, "I n={n} k={k}");
            }
            let mut a = x.clone();
            dg01od(Scramble::Output, &mut wg, &mut a, &mut w).unwrap();
            let hb = bitrev(&h);
            for k in 0..n {
                assert!((a[k] - hb[k]).abs() < 1e-10, "O n={n} k={k}");
            }
        }
    }

    #[test]
    fn rejects_bad_n() {
        let mut a = [0.0; 6];
        let mut w = [0.0; 6];
        let mut wg = Weights::NotAvailable;
        assert_eq!(dg01od(Scramble::None, &mut wg, &mut a, &mut w), Err(Error::IllegalArgument("N")));
        assert!(dg01od(Scramble::None, &mut wg, &mut [], &mut []).is_ok());
    }
}
