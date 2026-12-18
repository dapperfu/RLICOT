//! TP-MB04ZD: reference test from slicot/examples (TMB04ZD.f, MB04ZD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::{mb04zd, Compu};

#[test]
fn tp_mb04zd() {
    let n = 3;
    let mut a = mat![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
    let mut qg = Mat::<f64>::zeros(n, n + 1);
    let g = [1.0, 1.0, 1.0, 2.0, 2.0, 3.0];
    let q = [7.0, 6.0, 5.0, 8.0, 4.0, 9.0];
    let (mut ig, mut iq) = (0, 0);
    for j in 0..n {
        for i in j..n {
            qg[(j, i + 1)] = g[ig];
            ig += 1;
        }
        for i in j..n {
            qg[(i, j)] = q[iq];
            iq += 1;
        }
    }
    let mut u = Mat::<f64>::zeros(0, 0);
    mb04zd(Compu::None, a.as_mut(), qg.as_mut(), u.as_mut()).unwrap();
    // H = [A G; Q -A^T] from the stored triangles.
    let h = Mat::from_fn(2 * n, 2 * n, |i, k| match (i < n, k < n) {
        (true, true) => a[(i, k)],
        (true, false) => qg[(i.min(k - n), i.max(k - n) + 1)],
        (false, true) => qg[((i - n).max(k), (i - n).min(k))],
        (false, false) => -a[(k - n, i - n)],
    });
    let eh = mat![
        [1.0000, 3.3485, 0.3436, 1.0000, 1.9126, -0.1072],
        [6.7566, 11.0750, -0.3014, 1.9126, 8.4479, -1.0790],
        [2.3478, 1.6899, -2.3868, -0.1072, -1.0790, -2.9871],
        [7.0000, 8.6275, -0.6352, -1.0000, -6.7566, -2.3478],
        [8.6275, 16.2238, -0.1403, -3.3485, -11.0750, -1.6899],
        [-0.6352, -0.1403, 1.2371, -0.3436, 0.3014, 2.3868],
    ];
    let eh2 = mat![
        [48.0000, 80.6858, -2.5217, 0.0000, 1.8590, -10.5824],
        [167.8362, 298.4815, -4.0310, -1.8590, 0.0000, -33.1160],
        [0.0000, 4.5325, 2.5185, 10.5824, 33.1160, 0.0000],
        [0.0000, 0.0000, 0.0000, 48.0000, 167.8362, 0.0000],
        [0.0000, 0.0000, 0.0000, 80.6858, 298.4815, 4.5325],
        [0.0000, 0.0000, 0.0000, -2.5217, -4.0310, 2.5185],
    ];
    let h2: Mat<f64> = &h * &h;
    for i in 0..2 * n {
        for k in 0..2 * n {
            assert!((h[(i, k)] - eh[(i, k)]).abs() < 5e-5, "H({i},{k})");
            assert!((h2[(i, k)] - eh2[(i, k)]).abs() < 5e-5, "H^2({i},{k})");
        }
    }
}
