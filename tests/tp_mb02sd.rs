//! TP-MB02SD: reference test from slicot/examples (TMB02SD.f, MB02SD.dat/.res).
//! MB02RD is not yet ported, so the solve step uses the factors directly.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb02::{mb02sd, mb02td, CondNorm};

#[test]
fn tp_mb02sd() {
    let h0 = mat![
        [1.0, 2.0, 6.0, 3.0, 5.0],
        [-2.0, -1.0, -1.0, 0.0, -2.0],
        [0.0, 3.0, 1.0, 5.0, 1.0],
        [0.0, 0.0, 2.0, 0.0, -4.0],
        [0.0, 0.0, 0.0, 1.0, 4.0],
    ];
    let mut b = mat![
        [5.0, 5.0, 1.0, 5.0],
        [-2.0, 1.0, 3.0, 1.0],
        [0.0, 0.0, 4.0, 5.0],
        [2.0, 1.0, 1.0, 3.0],
        [-1.0, 3.0, 3.0, 1.0],
    ];
    let expected = mat![
        [0.0435, 1.2029, 1.6377, 1.1014],
        [1.0870, -4.4275, -5.5580, -2.9638],
        [0.9130, 0.7609, -0.1087, 0.6304],
        [-0.8261, 2.4783, 4.2174, 2.7391],
        [-0.0435, 0.1304, -0.3043, -0.4348],
    ];
    let n = 5;
    let mut h = h0.clone();
    let ipiv = mb02sd(h.as_mut()).unwrap();
    // TMB02SD applies DLANHS to the factored array, not to the original H.
    let hnorm = (0..n)
        .map(|j| (0..n.min(j + 2)).map(|i| f64::abs(h[(i, j)])).sum::<f64>())
        .fold(0.0, f64::max);
    let rcond = mb02td(CondNorm::One, hnorm, h.as_ref(), &ipiv).unwrap();
    assert!((rcond - 0.1554e-1).abs() < 5e-6, "rcond = {rcond}");
    for k in 0..4 {
        for j in 0..n - 1 {
            if ipiv[j] != j {
                let t = b[(j, k)];
                b[(j, k)] = b[(ipiv[j], k)];
                b[(ipiv[j], k)] = t;
            }
            let v = b[(j, k)];
            b[(j + 1, k)] -= h[(j + 1, j)] * v;
        }
        for i in (0..n).rev() {
            let mut s = b[(i, k)];
            for j in i + 1..n {
                s -= h[(i, j)] * b[(j, k)];
            }
            b[(i, k)] = s / h[(i, i)];
        }
    }
    for i in 0..n {
        for j in 0..4 {
            assert!((b[(i, j)] - expected[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
