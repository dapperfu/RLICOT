//! TP-SB01MD: reference test from slicot/examples (TSB01MD.f, SB01MD.dat/.res).
//! AB01MD is not ported yet; since B = e1 in the data, the canonical form is
//! produced here by a Givens Hessenberg reduction that keeps e1 fixed. The
//! single-input feedback G is unique, so it does not depend on that choice.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Mat, col, mat};
use rlicot::la::dlartg::dlartg;
use rlicot::s::sb01::sb01md;

#[test]
fn tp_sb01md() {
    let mut a = mat![
        [-1.0, 0.0, 2.0, -3.0],
        [1.0, -4.0, 3.0, -1.0],
        [0.0, 2.0, 4.0, -5.0],
        [0.0, 0.0, -1.0, -2.0],
    ];
    let mut b = col![1.0, 0.0, 0.0, 0.0];
    let wr = [-1.0, -1.0, -1.0, -1.0];
    let wi = [0.0; 4];
    let n = 4;
    let mut z = Mat::<f64>::identity(n, n);
    // Hessenberg reduction A <- Z' A Z with Givens rotations on rows/cols >= 1.
    for j in 0..n - 2 {
        for i in (j + 2..n).rev() {
            let (c, s, _) = dlartg(a[(i - 1, j)], a[(i, j)]);
            for k in 0..n {
                let (x, y) = (a[(i - 1, k)], a[(i, k)]);
                a[(i - 1, k)] = c * x + s * y;
                a[(i, k)] = c * y - s * x;
            }
            for k in 0..n {
                let (x, y) = (a[(k, i - 1)], a[(k, i)]);
                a[(k, i - 1)] = c * x + s * y;
                a[(k, i)] = c * y - s * x;
                let (x, y) = (z[(k, i - 1)], z[(k, i)]);
                z[(k, i - 1)] = c * x + s * y;
                z[(k, i)] = c * y - s * x;
            }
        }
    }
    let g = sb01md(a.as_mut(), b.as_mut(), &wr, &wi, z.as_mut()).unwrap();
    let expected = [1.0, 29.0, 93.0, -76.0];
    for i in 0..4 {
        assert!((g[i] - expected[i]).abs() < 5e-5, "G({i}) = {}", g[i]);
    }
}
